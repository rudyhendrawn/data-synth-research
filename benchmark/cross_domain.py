import logging
import hashlib
import os
import random
import time
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Tuple,
    cast,
)

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

from loader.data_loader import UniversalDataLoader
from preprocessor.data_preprocessor import DatasetPreprocessor
from model.anomaly import add_anomaly_scores

from evaluation.calibration import TemperatureScaler
from evaluation.metrics import (
    bootstrap_pr_auc,
    lift_at_top_k,
    metrics_at_threshold,
    recall_at_precision_target,
    select_threshold_by_fpr,
    select_threshold_by_precision,
)
from evaluation.synth_eval import evaluate_synthetic_data, extract_synthetic_tail
from .ablation import AblationExperiment
from .factorial_split import PARTITIONS, SELECTION_PROTOCOL, split_factorial_data
from .temporal_cv import TemporalLeakageFreeCV, TimeGapConfig

logger = logging.getLogger(__name__)


class CrossDomainBenchmark:
    """
    Execute ablation experiments across multiple datasets with leakage-safe splits.
    """

    def __init__(
        self,
        datasets: Dict[str, str],
        output_dir: str = "results/cross_domain",
        random_seeds: Optional[List[int]] = None,
        data_root: Optional[str] = None,
        handle_unknown_categories: bool = True,
        use_anomaly_feature: bool = True,
        anomaly_contamination: float = 0.01,
        precision_target: float = 0.9,
        fpr_target: float = 0.05,
        threshold_strategy: str = "precision",
        bootstrap_samples: int = 2000,
        gap_configs: Optional[Dict[str, TimeGapConfig]] = None,
        gan_train_max_minority_ratio: float = 0.5,
        gan_hidden_dim: int = 64,
        gan_noise_dim: int = 50,
        gan_n_critic: int = 2,
        gan_epochs: int = 100,
        gan_batch_size: int = 128,
        gan_cache_path: Optional[str] = None,
        gan_early_stopping: bool = True,
        gan_early_stopping_patience: int = 10,
        gan_early_stopping_delta: float = 1e-3,
        sensitivity_targets: Optional[List[float]] = None,
        factorial_protocol: bool = False,
        factorial_phase: Optional[Literal["selection", "final"]] = None,
        expected_membership: Optional[Dict[str, str]] = None,
        anomaly_cache_path: Optional[str] = None,
    ) -> None:
        self.datasets = datasets
        self.output_dir = output_dir
        self.random_seeds = random_seeds or [42, 123]
        self.data_root = data_root
        self.factorial_protocol = factorial_protocol or factorial_phase is not None
        self.factorial_phase = factorial_phase
        self.expected_membership = expected_membership or {}
        self.anomaly_cache_path = anomaly_cache_path
        self.handle_unknown_categories = handle_unknown_categories
        self.use_anomaly_feature = use_anomaly_feature
        self.anomaly_contamination = anomaly_contamination
        self.precision_target = precision_target
        self.fpr_target = fpr_target
        self.threshold_strategy = threshold_strategy
        self.bootstrap_samples = bootstrap_samples
        self.gan_train_max_minority_ratio = gan_train_max_minority_ratio
        self.gan_hidden_dim = gan_hidden_dim
        self.gan_noise_dim = gan_noise_dim
        self.gan_n_critic = gan_n_critic
        self.gan_epochs = gan_epochs
        self.gan_batch_size = gan_batch_size
        self.gan_cache_path = gan_cache_path
        self.gan_early_stopping = gan_early_stopping
        self.gan_early_stopping_patience = gan_early_stopping_patience
        self.gan_early_stopping_delta = gan_early_stopping_delta
        self.sensitivity_targets = sensitivity_targets or []
        if any(not 0 < target <= 1 for target in self.sensitivity_targets):
            raise ValueError("Precision targets must be greater than 0 and at most 1")
        self.sensitivity_results: List[Dict[str, Any]] = []
        os.makedirs(output_dir, exist_ok=True)

        if gap_configs is None:
            defaults = {
                "01_creditcard.csv": TimeGapConfig(lookback_days=7, label_lag_days=14),
                "03_fraud_oracle.csv": TimeGapConfig(lookback_days=30, label_lag_days=45),
                "04_bank_account.csv": TimeGapConfig(lookback_days=30, label_lag_days=30),
                "05_online_payment.csv": TimeGapConfig(lookback_days=1, label_lag_days=1),
            }
            gap_configs = {}
            for filename in datasets.values():
                gap_configs[filename] = defaults.get(filename, TimeGapConfig())

        self.gap_configs = gap_configs

    def run_single_experiment(
        self,
        dataset_name: str,
        experiment: AblationExperiment,
        seed: int,
        data_loader: UniversalDataLoader,
        temporal_cv: Optional[TemporalLeakageFreeCV],
    ) -> Dict[str, Any]:
        """
        Execute single experiment on one dataset with one random seed.
        """
        random.seed(seed)
        np.random.seed(seed)
        import torch
        torch.manual_seed(seed)

        df = data_loader.load_raw()
        config = data_loader.config

        split_metadata: Dict[str, Any] = {}
        calibration_count = 0
        if self.factorial_protocol:
            parts = split_factorial_data(
                df, config['label_col'], config.get('temporal_col'),
                include_selection=self.factorial_phase is not None,
                validate_test_classes=self.factorial_phase != 'selection')
            train_df, calibration_df, threshold_df = parts[:3]
            test_df = parts[-2] if self.factorial_phase == 'selection' else parts[-1]
            partition_names = PARTITIONS if self.factorial_phase else ('train', 'calibration', 'threshold', 'test')
            calibration_count = len(calibration_df)
            for name, part in zip(partition_names, parts):
                membership = np.sort(part.index.to_numpy(dtype=np.int64)).astype('<i8').tobytes()
                split_metadata[f'{name}_membership_sha256'] = hashlib.sha256(membership).hexdigest()
                if name == 'test' and self.factorial_phase == 'selection':
                    continue
                split_metadata[f'{name}_partition_samples'] = len(part)
                split_metadata[f'{name}_positive_samples'] = int((part[config['label_col']] == 1).sum())
                if config.get('temporal_col'):
                    split_metadata[f'{name}_time_min'] = str(part[config['temporal_col']].min())
                    split_metadata[f'{name}_time_max'] = str(part[config['temporal_col']].max())
            if any(split_metadata.get(key) != value for key, value in self.expected_membership.items()):
                raise ValueError('Partition membership differs from the locked selection run')
            split_metadata.update(protocol=SELECTION_PROTOCOL if self.factorial_phase else 'timestamp_grouped_four_way_v1',
                                  calibration_samples=len(calibration_df), threshold_samples=len(threshold_df))
            if self.factorial_phase:
                split_metadata['evaluation_partition'] = 'selection' if self.factorial_phase == 'selection' else 'test'
            val_df = pd.concat([calibration_df, threshold_df])
        else:
            train_df, val_df, test_df = self._split_dataset(df, config, temporal_cv)

        if self.handle_unknown_categories and not self.factorial_protocol:
            train_df, val_df, test_df = self._prepare_unknown_categories(
                train_df,
                val_df,
                test_df,
                config=config,
            )

        preprocessor = DatasetPreprocessor(config, verbose=False)
        X_train, y_train = preprocessor.preprocess(train_df, fit=True)
        X_val, y_val = preprocessor.preprocess(val_df, fit=False)
        X_test, y_test = preprocessor.preprocess(test_df, fit=False)

        X_train = cast(pd.DataFrame, X_train)
        X_val = cast(pd.DataFrame, X_val)
        X_test = cast(pd.DataFrame, X_test)
        y_train = cast(pd.Series, y_train)
        y_val = cast(pd.Series, y_val)
        y_test = cast(pd.Series, y_test)

        anomaly_method = experiment.components.get("anomaly_signal", "None")
        anomaly_cache_metrics = {}
        if self.use_anomaly_feature and anomaly_method != "None":
            if anomaly_method == 'LOF' and self.anomaly_cache_path:
                from model.anomaly_cache import cached_lof_scores
                (X_train, X_val, X_test), anomaly_cache_metrics = cached_lof_scores(
                    X_train, X_val, X_test, cache_dir=self.anomaly_cache_path,
                    seed=seed, contamination=self.anomaly_contamination,
                    context={'dataset': dataset_name, 'phase': self.factorial_phase,
                             'protocol': split_metadata.get('protocol', 'legacy'),
                             'split': split_metadata})
            else:
                X_train, X_val, X_test = add_anomaly_scores(
                    X_train,
                    X_val,
                    X_test,
                    method=anomaly_method,
                    random_state=seed,
                    contamination=self.anomaly_contamination,
                )
            X_train = cast(pd.DataFrame, X_train)
            X_val = cast(pd.DataFrame, X_val)
            X_test = cast(pd.DataFrame, X_test)

        assert X_test is not None
        assert X_val is not None
        X_calibration = X_val.iloc[:calibration_count] if self.factorial_protocol else X_val
        y_calibration = y_val.iloc[:calibration_count] if self.factorial_protocol else y_val
        if self.factorial_protocol:
            X_val = X_val.iloc[calibration_count:]
            y_val = y_val.iloc[calibration_count:]
        X_train_resampled, y_train_resampled = self._apply_oversampling(
            X_train, y_train, method=experiment.components["oversampling"], seed=seed
        )
        syn_eval = {}
        syn_X, syn_y = (None, None) if self.factorial_phase else extract_synthetic_tail(
            X_train, X_train_resampled, y_train, y_train_resampled)
        if syn_X is not None:
            syn_eval = evaluate_synthetic_data(
                X_real=X_train,
                X_syn=syn_X,
                X_test=X_test,
                y_test=y_test,
                y_syn=syn_y,
                y_real=y_train,
                seed=seed,
            )

        model = self._get_model(
            experiment.components["model"],
            seed=seed,
            scale_pos_weight=self._compute_scale_pos_weight(y_train_resampled),
        )

        start_time = time.time()
        model.fit(X_train_resampled, y_train_resampled)
        train_time = time.time() - start_time

        calib_method = experiment.components["calibration"]
        if calib_method in {"Platt", "Isotonic"}:
            model = self._apply_calibration(model, X_calibration, y_calibration, calib_method)
            calib_probs = np.asarray(model.predict_proba(X_val))[:, 1]
            test_probs = np.asarray(model.predict_proba(X_test))[:, 1]
        elif calib_method == "Temperature":
            raw_calib_probs = np.asarray(model.predict_proba(X_val))[:, 1]
            temp_scaler = TemperatureScaler()
            temp_scaler.fit(np.asarray(model.predict_proba(X_calibration))[:, 1], y_calibration)
            calib_probs = temp_scaler.transform(raw_calib_probs)
            test_probs = temp_scaler.transform(np.asarray(model.predict_proba(X_test))[:, 1])
        else:
            calib_probs = np.asarray(model.predict_proba(X_val))[:, 1]
            test_probs = np.asarray(model.predict_proba(X_test))[:, 1]

        for target in self.sensitivity_targets:
            selected, _, _ = select_threshold_by_precision(y_val, calib_probs, target)
            validation_metrics = metrics_at_threshold(y_val, calib_probs, selected)
            evaluation_metrics = metrics_at_threshold(y_test, test_probs, selected)
            predictions = test_probs >= selected
            sensitivity_row = {
                "dataset": dataset_name, "exp_id": experiment.exp_id, "seed": seed,
                "target": target, "threshold": selected,
                "validation_precision": validation_metrics["precision"],
                "validation_recall": validation_metrics["recall"],
                "validation_target_met": validation_metrics["precision"] >= target,
                "test_precision": evaluation_metrics["precision"],
                "test_recall": evaluation_metrics["recall"],
                "test_f1": evaluation_metrics["f1"], "test_fpr": evaluation_metrics["fpr"],
                "test_target_met": evaluation_metrics["precision"] >= target,
                "test_alerts": int(predictions.sum()),
                "test_fraud_detected": int(np.sum(predictions & (np.asarray(y_test) == 1))),
                "test_fraud_total": int(np.sum(np.asarray(y_test) == 1)),
            }
            if self.factorial_phase == 'selection':
                sensitivity_row = {key.replace('test_', 'selection_', 1) if key.startswith('test_') else key: value
                                   for key, value in sensitivity_row.items()}
            self.sensitivity_results.append(sensitivity_row)

        if self.threshold_strategy == "fpr":
            threshold, calib_prec, calib_rec, calib_fpr = select_threshold_by_fpr(
                y_val, calib_probs, self.fpr_target
            )
        else:
            threshold, calib_prec, calib_rec = select_threshold_by_precision(
                y_val, calib_probs, self.precision_target
            )
            calib_fpr = metrics_at_threshold(y_val, calib_probs, threshold)["fpr"]

        test_metrics_at_th = metrics_at_threshold(y_test, test_probs, threshold)
        test_pred = (test_probs >= threshold).astype(int)

        metrics = {
            **split_metadata,
            **anomaly_cache_metrics,
            "dataset": dataset_name,
            "exp_id": experiment.exp_id,
            "seed": seed,
            "oversampling": experiment.components["oversampling"],
            "anomaly_signal": anomaly_method,
            "model": experiment.components["model"],
            "calibration": calib_method,
            "components": str(experiment.components),
            "threshold_strategy": self.threshold_strategy,
            "precision_target": self.precision_target,
            "fpr_target": self.fpr_target,
            "threshold": threshold,
            "calib_precision_at_threshold": calib_prec,
            "calib_recall_at_threshold": calib_rec,
            "calib_fpr_at_threshold": calib_fpr,
            "pr_auc": average_precision_score(y_test, test_probs),
            "precision": precision_score(y_test, test_pred, zero_division=0),
            "recall": recall_score(y_test, test_pred, zero_division=0),
            "f1": test_metrics_at_th["f1"],
            **({"recall_at_precision_target": recall_at_precision_target(
                y_test, test_probs, self.precision_target)} if not self.factorial_protocol else {}),
            "lift_top_1pct": lift_at_top_k(y_test, test_probs, 0.01),
            "train_time": train_time,
            "train_samples": len(X_train_resampled),
            "test_samples": len(X_test),
            "train_fraud_ratio": float(np.sum(y_train_resampled) / len(y_train_resampled)),
            "test_fraud_ratio": float(np.sum(y_test) / len(y_test)),
        }
        metrics.update(
            {
                "ks_mean": syn_eval.get("ks_mean"),
                "correlation_gap": syn_eval.get("correlation_gap"),
                "duplicate_rate": syn_eval.get("duplicate_rate"),
                "tstr_pr_auc": syn_eval.get("tstr_pr_auc"),
                "tstr_precision": syn_eval.get("tstr_precision"),
                "tstr_recall": syn_eval.get("tstr_recall"),
                "tstr_f1": syn_eval.get("tstr_f1"),
            }
        )

        if self.factorial_phase == 'selection':
            metrics['selection_fraud_ratio'] = metrics.pop('test_fraud_ratio')
            metrics.pop('test_samples')
            return metrics

        pr_auc_ci = bootstrap_pr_auc(
            y_test,
            test_probs,
            n_bootstrap=self.bootstrap_samples,
            seed=seed,
        )
        metrics.update(
            {
                "pr_auc_ci_lower": pr_auc_ci["lower"],
                "pr_auc_ci_upper": pr_auc_ci["upper"],
                "pr_auc_bootstrap_mean": pr_auc_ci["mean"],
                "pr_auc_bootstrap_n": pr_auc_ci["n"],
            }
        )

        return metrics

    def run_ablation_study(
        self,
        experiments: List[AblationExperiment],
        project_root: str,
        experiment_tag: Optional[str] = None,
        dataset_tag: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Run ablation study across datasets and seeds.
        """
        all_results: List[Dict[str, Any]] = []
        total_runs = len(self.datasets) * len(experiments) * len(self.random_seeds)
        current_run = 0

        for dataset_label, filename in self.datasets.items():
            logger.info("\n%s", "=" * 60)
            logger.info("Processing dataset: %s (%s)", dataset_label, filename)
            logger.info("%s", "=" * 60)

            loader = UniversalDataLoader(
                filename,
                project_root=project_root,
                data_root=self.data_root or os.path.join(project_root, "data"),
                verbose=False,
            )

            gap_config = self.gap_configs.get(filename, TimeGapConfig())
            temporal_cv = TemporalLeakageFreeCV(gap_config=gap_config)

            for experiment in experiments:
                for seed in self.random_seeds:
                    current_run += 1
                    logger.info(
                        "[%s/%s] Running %s on %s (seed=%s)",
                        current_run,
                        total_runs,
                        experiment.exp_id,
                        dataset_label,
                        seed,
                    )

                    try:
                        metrics = self.run_single_experiment(
                            dataset_label, experiment, seed, loader, temporal_cv
                        )
                        all_results.append(metrics)
                    except Exception as exc:
                        logger.exception("Failed: %s", exc)
                        continue

        results_df = pd.DataFrame(all_results)
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        dataset_tag = (dataset_tag or "all_datasets").replace(".csv", "")
        experiment_tag = experiment_tag or "ablation"
        results_path = os.path.join(
            self.output_dir, f"{dataset_tag}_{experiment_tag}_{timestamp}.csv"
        )
        results_df.to_csv(results_path, index=False)
        logger.info("\nResults saved to %s", results_path)

        return results_df

    def _split_dataset(
        self,
        df: pd.DataFrame,
        config: Dict[str, Any],
        temporal_cv: Optional[TemporalLeakageFreeCV],
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        label_col = config["label_col"]
        temporal_col = config.get("temporal_col")
        use_temporal = (
            temporal_cv is not None
            and temporal_col is not None
            and temporal_col in df.columns
            and not config.get("shuffle", True)
        )

        if use_temporal:
            assert temporal_cv is not None
            if temporal_col is None:
                raise ValueError("Temporal column is not set but temporal split was requested.")
            return temporal_cv.split_with_gap(df, temporal_col=temporal_col, label_col=label_col)

        test_size = config.get("test_size", 0.4)
        val_size = 0.5
        stratify_col = df[label_col] if config.get("stratify", True) else None

        train_df, temp_df = train_test_split(
            df, test_size=test_size, stratify=stratify_col, random_state=42
        )
        val_df, test_df = train_test_split(
            temp_df,
            test_size=val_size,
            stratify=temp_df[label_col] if stratify_col is not None else None,
            random_state=42,
        )

        return train_df, val_df, test_df

    def _prepare_unknown_categories(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        test_df: pd.DataFrame,
        config: Dict[str, Any],
        unknown_token: str = "__UNK__",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        cat_cols = [col for col in config.get("categorical_cols", []) if col in train_df.columns]
        if not cat_cols:
            return train_df, val_df, test_df

        train_df = train_df.copy()
        val_df = val_df.copy()
        test_df = test_df.copy()

        for col in cat_cols:
            train_df[col] = train_df[col].astype(str)
            val_df[col] = val_df[col].astype(str)
            test_df[col] = test_df[col].astype(str)

        known = {col: set(train_df[col].unique()) for col in cat_cols}

        for col in cat_cols:
            if unknown_token not in known[col]:
                known[col].add(unknown_token)

        for col in cat_cols:
            val_df[col] = val_df[col].where(val_df[col].isin(known[col]), other=unknown_token)
            test_df[col] = test_df[col].where(test_df[col].isin(known[col]), other=unknown_token)

        stacked = train_df[cat_cols].stack()
        if unknown_token not in set(pd.unique(stacked.to_numpy())):
            train_df = self._append_unknown_row(train_df, cat_cols, config.get("label_col"), unknown_token)

        return train_df, val_df, test_df

    def _append_unknown_row(
        self,
        train_df: pd.DataFrame,
        cat_cols: Iterable[str],
        label_col: Optional[str],
        unknown_token: str,
    ) -> pd.DataFrame:
        new_row: Dict[str, Any] = {}
        for col in train_df.columns:
            if col in cat_cols:
                new_row[col] = unknown_token
            elif col == label_col:
                if label_col and label_col in train_df.columns:
                    new_row[col] = train_df[label_col].mode().iloc[0]
                else:
                    new_row[col] = 0
            else:
                new_row[col] = 0

        return pd.concat([train_df, pd.DataFrame([new_row])], ignore_index=True)

    def _apply_oversampling(
        self, X: Any, y: Any, method: str, seed: int
    ) -> Tuple[Any, Any]:
        if method == "None":
            return X, y
        if method == "ROS":
            from imblearn.over_sampling import RandomOverSampler

            ros = RandomOverSampler(random_state=seed)
            return _normalize_resample_output(ros.fit_resample(X, y))
        if method == "SMOTE":
            from imblearn.over_sampling import SMOTE

            sm = SMOTE(random_state=seed)
            return _normalize_resample_output(sm.fit_resample(X, y))
        if method == "BorderlineSMOTE":
            from imblearn.over_sampling import BorderlineSMOTE

            bsm = BorderlineSMOTE(random_state=seed)
            return _normalize_resample_output(bsm.fit_resample(X, y))
        if method == "SMOTEENN":
            from imblearn.combine import SMOTEENN

            sme = SMOTEENN(random_state=seed)
            return _normalize_resample_output(sme.fit_resample(X, y))
        if method == "PytorchGAN":
            from model import oversample_with_pytorch_gan

            X_res, y_res, _, _ = oversample_with_pytorch_gan(
                X,
                y,
                target_class=1,
                oversample_ratio=1.0,
                epochs=self.gan_epochs,
                batch_size=self.gan_batch_size,
                noise_dim=self.gan_noise_dim,
                hidden_dim=self.gan_hidden_dim,
                train_max_minority_ratio=self.gan_train_max_minority_ratio,
                early_stopping=self.gan_early_stopping,
                early_stopping_patience=self.gan_early_stopping_patience,
                early_stopping_delta=self.gan_early_stopping_delta,
                cache_path=self.gan_cache_path,
                cache_tag=f"seed_{seed}",
                seed=seed,
            )
            return X_res, y_res
        if method == "CTGAN":
            from model import oversample_with_ctgan

            X_res, y_res, _, _ = oversample_with_ctgan(
                X,
                y,
                target_class=1,
                oversample_ratio=1.0,
                epochs=self.gan_epochs,
                batch_size=self.gan_batch_size,
                noise_dim=self.gan_noise_dim,
                hidden_dim=self.gan_hidden_dim,
                n_critic=self.gan_n_critic,
                train_max_minority_ratio=self.gan_train_max_minority_ratio,
                early_stopping=self.gan_early_stopping,
                early_stopping_patience=self.gan_early_stopping_patience,
                early_stopping_delta=self.gan_early_stopping_delta,
                cache_path=self.gan_cache_path,
                cache_tag=f"seed_{seed}",
                seed=seed,
            )
            return X_res, y_res
        if method == "ConditionalWGAN-GP":
            from model import oversample_with_cond_wgangp

            X_res, y_res, _, _ = oversample_with_cond_wgangp(
                X,
                y,
                target_class=1,
                target_ratio=1.0,
                epochs=self.gan_epochs,
                batch_size=self.gan_batch_size,
                noise_dim=self.gan_noise_dim,
                hidden_dim=self.gan_hidden_dim,
                n_critic=self.gan_n_critic,
                train_max_minority_ratio=self.gan_train_max_minority_ratio,
                early_stopping=self.gan_early_stopping,
                early_stopping_patience=self.gan_early_stopping_patience,
                early_stopping_delta=self.gan_early_stopping_delta,
                cache_path=self.gan_cache_path,
                cache_tag=f"seed_{seed}",
                seed=seed,
            )
            return X_res, y_res

        raise ValueError(f"Unknown oversampling method: {method}")

    def _get_model(self, model_name: str, seed: int, scale_pos_weight: float):
        if model_name == "XGBoost":
            from xgboost import XGBClassifier

            return XGBClassifier(
                n_estimators=300,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=seed,
                use_label_encoder=False,
                scale_pos_weight=scale_pos_weight,
            )
        if model_name == "LogisticRegression":
            from sklearn.linear_model import LogisticRegression

            return LogisticRegression(max_iter=200, random_state=seed)
        if model_name == "DecisionTree":
            from sklearn.tree import DecisionTreeClassifier

            return DecisionTreeClassifier(random_state=seed)
        if model_name == "RandomForest":
            from sklearn.ensemble import RandomForestClassifier

            return RandomForestClassifier(n_estimators=200, random_state=seed)
        if model_name == "MLP":
            from sklearn.neural_network import MLPClassifier

            return MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=300, random_state=seed)

        raise ValueError(f"Unknown model: {model_name}")

    def _apply_calibration(self, model, X_val, y_val, method: str):
        calibrated_method: Literal["sigmoid", "isotonic"]
        if method == "Platt":
            calibrated_method = "sigmoid"
        elif method == "Isotonic":
            calibrated_method = "isotonic"
        else:
            return model

        # sklearn new API: use FrozenEstimator for prefit calibration.
        try:
            from sklearn.frozen import FrozenEstimator  # type: ignore
        except ImportError:
            # sklearn old API: still supports cv="prefit".
            return CalibratedClassifierCV(model, method=calibrated_method, cv="prefit").fit(X_val, y_val)

        frozen = cast(Any, FrozenEstimator(model))
        return CalibratedClassifierCV(frozen, method=calibrated_method, cv=None).fit(X_val, y_val)

    @staticmethod
    def _compute_scale_pos_weight(y) -> float:
        y_array = np.asarray(y)
        positives = np.sum(y_array == 1)
        negatives = np.sum(y_array == 0)
        if positives == 0:
            return 1.0
        return float(negatives / positives)


def _normalize_resample_output(result: Any) -> Tuple[Any, Any]:
    if isinstance(result, tuple) and len(result) >= 2:
        return result[0], result[1]
    raise ValueError("Unexpected resample output format.")
