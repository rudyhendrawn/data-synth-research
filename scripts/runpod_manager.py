"""Explicit, SSH-based Runpod lifecycle commands; never creates or stops Pods."""

import argparse
import copy
import csv
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path


REPOSITORY = 'https://github.com/rudyhendrawn/data-synth-research.git'
SOURCE = Path('/workspace/research-code')
ENVIRONMENT = Path('/opt/research-venv')
RESULTS = Path('/workspace/managed-results')
MANAGER = '/workspace/runpod_manager.py'
PILOT_PROTOCOL = 'timestamp_grouped_five_way_v2'
PILOT_PROFILES = {
    'smoke': ('03_fraud_oracle.csv', 3),
    'smoke-gan': ('03_fraud_oracle.csv', 1),
    'online-baseline': ('05_online_payment.csv', 1),
    'online-lof': ('05_online_payment.csv', 1),
    'online-gan': ('05_online_payment.csv', 1),
}


def run(arguments, **kwargs):
    return subprocess.run([str(value) for value in arguments], check=True, **kwargs)


def check_idle():
    if not shutil.which('tmux'):
        return
    sessions = subprocess.run(['tmux', 'list-sessions', '-F', '#S'], capture_output=True, text=True)
    if any(name.startswith('research-') for name in sessions.stdout.splitlines()):
        raise RuntimeError('A managed tmux session is still active; inspect status before setup or another launch')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def workspace_path(value):
    path = Path(value).resolve()
    if Path('/workspace') not in path.parents:
        raise ValueError('Pod paths must be below /workspace')
    return path


def checkpoint_targets(config):
    if config.get('protocol') in ('timestamp_grouped_four_way_v1', PILOT_PROTOCOL):
        return config.get('precision_targets', [0.5, 0.7, 0.8, 0.9, 0.95])
    return None


def verify_pilot_inputs(data_root, filenames):
    hashes = {}
    for filename in filenames:
        path = data_root / Path(filename).with_suffix('.parquet').name
        report = json.loads(path.with_suffix('.parquet.report.json').read_text())
        digest = file_hash(path)
        if digest != report.get('parquet_sha256'):
            raise ValueError(f'Parquet checksum mismatch: {path}')
        hashes[filename] = digest
    return hashes


def remote_preflight(args):
    if args.data_format != 'parquet':
        raise ValueError('The factorial pilot requires verified Parquet files and conversion reports')
    config = json.loads(workspace_path(args.config).read_text())
    validate_launch('factorial-pilot', config)
    data_root = workspace_path(args.data_root)
    hashes = verify_pilot_inputs(data_root, config['datasets'])
    check_idle()
    for command in (['tmux', '-V'], ['flock', '--version'], ['/usr/bin/time', '--version'],
                    ['timeout', '--version'], ['rsync', '--version'], ['nvidia-smi']):
        run(command)
    run([ENVIRONMENT / 'bin/python', '-c',
         'import pyarrow, torch, xgboost; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda)'])
    print('Deployed commit:', (SOURCE / '.deployment-commit').read_text().strip())
    print('Verified input SHA-256:', json.dumps(hashes))
    run(['df', '-h', '/workspace'])
    run(['free', '-h'])


def successful_keys(paths, required_targets=None):
    completed = set()
    for path in paths:
        with Path(path).open(newline='') as handle:
            for row in csv.DictReader(handle):
                if row.get('status') != 'success':
                    continue
                key = (row['filename'], row['exp_id'], int(row['seed']))
                if required_targets is not None:
                    sensitivity = Path(path).parent / f'sensitivity_{Path(key[0]).stem}.csv'
                    if not sensitivity.is_file():
                        continue
                    with sensitivity.open(newline='') as sensitivity_handle:
                        targets = {float(item['target']) for item in csv.DictReader(sensitivity_handle)
                                   if item.get('exp_id') == key[1] and int(item['seed']) == key[2]}
                    if targets != set(required_targets):
                        continue
                completed.add(key)
    return completed


def pending_jobs(config, completed):
    jobs = []
    for filename, definitions in config['datasets'].items():
        for definition in definitions:
            for seed in config['seeds']:
                if (filename, definition['exp_id'], seed) in completed:
                    continue
                job = copy.deepcopy(config)
                job['seeds'] = [seed]
                job['datasets'] = {filename: [definition]}
                job['baseline_ids'] = {}
                jobs.append(job)
    return jobs


def validate_launch(command, config):
    if config.get('protocol') == PILOT_PROTOCOL or command == 'factorial-pilot':
        profile = PILOT_PROFILES.get(config.get('pilot_profile'))
        datasets = config.get('datasets', {})
        if (command not in ('factorial-pilot', 'continue') or config.get('protocol') != PILOT_PROTOCOL
                or not profile or set(datasets) != {profile[0]} or config.get('seeds') != [42]
                or not 1 <= len(datasets[profile[0]]) <= profile[1]
                or config.get('benchmark_options', {}).get('gan_epochs', 1) != 1):
            raise ValueError('Five-way factorial launch blocked; use a bounded pilot config and factorial-pilot or continue')
    if config.get('protocol') == 'timestamp_grouped_four_way_v1' and command not in ('pilot', 'pilot-gan'):
        raise ValueError('Factorial launch blocked: test-set model-selection protocol must be implemented and reviewed first')


def result_paths(directory):
    paths = []
    visited = set()
    while directory:
        directory = workspace_path(directory)
        if directory in visited:
            raise ValueError('Circular resume history')
        visited.add(directory)
        paths.extend(directory.glob('job_*/*/runs.csv'))
        marker = directory / 'previous.txt'
        directory = marker.read_text().strip() if marker.exists() else None
    return paths


def finalize(directory):
    import pandas as pd

    directory = workspace_path(directory)
    config = json.loads((directory / 'requested-config.json').read_text())
    required_targets = checkpoint_targets(config)
    paths = result_paths(directory)
    keys = ['filename', 'exp_id', 'seed']
    sources = []
    for path in paths:
        completed = successful_keys([path], required_targets)
        rows = pd.read_csv(path)
        keep = [key in completed and status == 'success'
                for key, status in zip(rows[keys].itertuples(index=False, name=None), rows.status)]
        sources.append((path, rows.loc[pd.Series(keep, index=rows.index, dtype=bool)]))
    if not sources:
        raise RuntimeError('No run checkpoints found')
    frame = pd.concat([rows for _, rows in sources], ignore_index=True).drop_duplicates(keys)
    frame.to_csv(directory / 'combined-runs.csv', index=False)
    summary = frame.groupby(['filename', 'exp_id']).pr_auc.agg(['count', 'mean', 'std', 'min', 'max'])
    summary.to_csv(directory / 'combined-summary.csv')
    sensitivity = []
    for path, successful in sources:
        for item in path.parent.glob('sensitivity_*.csv'):
            try:
                data = pd.read_csv(item)
            except pd.errors.EmptyDataError:
                continue
            data['filename'] = item.stem.removeprefix('sensitivity_') + '.csv'
            sensitivity.append(data.merge(successful[keys].drop_duplicates(), on=keys, how='inner'))
    if sensitivity:
        pd.concat(sensitivity).drop_duplicates(['filename', 'exp_id', 'seed', 'target']).to_csv(
            directory / 'combined-sensitivity.csv', index=False)
    deltas = []
    for filename, baseline in config.get('baseline_ids', {}).items():
        subset = frame[frame.filename == filename]
        reference = subset[subset.exp_id == baseline][['seed', 'pr_auc']]
        for exp_id, experiment in subset.groupby('exp_id'):
            if exp_id == baseline:
                continue
            paired = reference.merge(experiment[['seed', 'pr_auc']], on='seed', suffixes=('_base', '_exp'), validate='one_to_one')
            difference = paired.pr_auc_exp - paired.pr_auc_base
            deltas.append(dict(filename=filename, exp_id=exp_id, baseline=baseline,
                               n_pairs=len(paired), delta_mean=difference.mean(), delta_std=difference.std()))
    if deltas:
        pd.DataFrame(deltas).to_csv(directory / 'combined-paired-deltas.csv', index=False)
    expected = {(filename, item['exp_id'], seed)
                for filename, items in config['datasets'].items() for item in items for seed in config['seeds']}
    if set(frame[keys].itertuples(index=False, name=None)) != expected:
        raise RuntimeError(f'Incomplete or unexpected results: {len(frame)}/{len(expected)}')


def remote_setup(args):
    check_idle()
    if not args.commit:
        raise ValueError('setup requires --commit with the reviewed full commit SHA')
    if len(args.commit) != 40 or any(char not in '0123456789abcdef' for char in args.commit.lower()):
        raise ValueError('Use a full 40-character commit SHA')
    if any(not shutil.which(tool) for tool in ('tmux', 'rsync', 'git', 'flock')) or not Path('/usr/bin/time').exists():
        run(['apt-get', 'update'])
        run(['apt-get', 'install', '-y', 'tmux', 'rsync', 'git', 'util-linux', 'time'])
    if SOURCE.exists():
        marker = SOURCE / '.deployment-commit'
        if not marker.exists() or marker.read_text().strip() != args.commit:
            raise ValueError('Existing research-code differs; preserve it and choose the reviewed deployment before proceeding')
    else:
        with tempfile.TemporaryDirectory() as folder:
            checkout = Path(folder) / 'checkout'
            run(['git', 'clone', REPOSITORY, checkout], env={**os.environ, 'GIT_LFS_SKIP_SMUDGE': '1'})
            run(['git', '-C', checkout, 'checkout', '--detach', args.commit])
            SOURCE.mkdir()
            archive = subprocess.Popen(['git', '-C', str(checkout), 'archive', args.commit], stdout=subprocess.PIPE)
            try:
                run(['tar', '--no-same-owner', '--no-same-permissions', '--touch',
                     '--no-overwrite-dir', '-x', '-C', SOURCE], stdin=archive.stdout)
            finally:
                archive.stdout.close()
            if archive.wait() != 0:
                raise RuntimeError('Source archive failed; inspect research-code before retrying')
            (SOURCE / '.deployment-commit').write_text(args.commit + '\n')
    run(['python3', '-m', 'venv', '--system-site-packages', ENVIRONMENT])
    python = ENVIRONMENT / 'bin/python'
    torch_version = subprocess.check_output([str(python), '-c',
        'import torch; assert torch.cuda.is_available(); print(torch.__version__)'], text=True).strip()
    inherited = subprocess.run(['python3', '-m', 'pip', 'check'], capture_output=True, text=True)
    constraint = Path('/workspace/torch-constraint.txt')
    constraint.write_text('torch==' + torch_version + '\n')
    run([python, '-m', 'pip', 'install', '--no-cache-dir', '-c', constraint, '-r', SOURCE / 'requirements.txt'])
    run([python, '-c', 'import torch; assert torch.cuda.is_available(); print(torch.__version__)'])
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / 'pip-check.txt').open('w') as handle:
        check = subprocess.run([str(python), '-m', 'pip', 'check'], stdout=handle, stderr=subprocess.STDOUT)
    with (RESULTS / 'pip-freeze.txt').open('w') as handle:
        run([python, '-m', 'pip', 'freeze'], stdout=handle)
    if check.returncode:
        problems = set((RESULTS / 'pip-check.txt').read_text().splitlines())
        inherited_nixl = {line for line in inherited.stdout.splitlines()
                          if line.startswith('nixl ') and line.endswith(' requires nixl-cu12, which is not installed.')}
        if not problems or not problems <= inherited_nixl:
            raise RuntimeError('Dependency conflicts recorded in /workspace/managed-results/pip-check.txt; review before running')
        print('Warning: inherited NIXL/CUDA 12 conflict recorded; this benchmark does not use NIXL.', file=sys.stderr)
    if not args.skip_tests:
        run([python, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], cwd=SOURCE)
    print('Setup verified; no experiments started.')


def remote_launch(args):
    if not args.confirm:
        raise ValueError('Starting compute requires --confirm after reviewing the configuration')
    run(['tmux', '-V'])
    check_idle()
    run(['flock', '--version'], stdout=subprocess.DEVNULL)
    python = ENVIRONMENT / 'bin/python'
    if not python.exists():
        raise ValueError('Run setup first')
    data_root = workspace_path(args.data_root)
    config_path = workspace_path(args.config)
    config = json.loads(config_path.read_text())
    validate_launch(args.command, config)
    factorial_pilot = config.get('protocol') == PILOT_PROTOCOL
    if factorial_pilot:
        run(['/usr/bin/time', '--version'], stdout=subprocess.DEVNULL)
        run(['timeout', '--version'], stdout=subprocess.DEVNULL)
        if args.data_format != 'parquet':
            raise ValueError('The factorial pilot requires verified Parquet files and conversion reports')
    if args.command == 'partial' and args.config == '/workspace/research-code/configs/revision_experiments.json':
        raise ValueError('partial requires --config pointing to your selected subset')
    identity = {'data_root': str(data_root), 'data_format': args.data_format}
    if args.command in ('pilot', 'pilot-gan'):
        config['seeds'] = [42]
        definitions = config['datasets']['03_fraud_oracle.csv'][:1]
        if args.command == 'pilot-gan':
            definitions = [{'exp_id': 'gan_gpu_pilot', 'components': {'model': 'LogisticRegression', 'oversampling': 'PytorchGAN'}}]
        config['datasets'] = {'03_fraud_oracle.csv': definitions}
        config['baseline_ids'] = {}
        config.setdefault('benchmark_options', {})['bootstrap_samples'] = 10
        if args.command == 'pilot-gan':
            config['benchmark_options'].update(gan_epochs=1, gan_batch_size=128)
    identity['sha256'] = verify_pilot_inputs(data_root, config['datasets']) if factorial_pilot else {
        filename: file_hash(data_root / Path(filename).with_suffix('.' + args.data_format).name)
        for filename in config['datasets']
    }
    identity['environment'] = subprocess.check_output([str(python), '-m', 'pip', 'freeze'], text=True)
    if args.command == 'continue':
        previous = workspace_path(args.previous)
        old = json.loads((previous / 'requested-config.json').read_text())
        if old != config:
            raise ValueError('Resume config differs from the original; refusing to reuse completed runs')
        if json.loads((previous / 'data-identity.json').read_text()) != identity:
            raise ValueError('Resume requires matching dataset paths, format, SHA-256 hashes and package versions')
        if (previous / 'source-commit.txt').read_text() != (SOURCE / '.deployment-commit').read_text():
            raise ValueError('Resume requires the same source commit')
        completed = successful_keys(result_paths(previous), checkpoint_targets(config))
        jobs = pending_jobs(config, completed)
    else:
        jobs = pending_jobs(config, set()) if factorial_pilot else [config]
    if not jobs and not factorial_pilot:
        print('All requested runs already succeeded; nothing started.')
        return
    for filename in config['datasets']:
        name = Path(filename).with_suffix('.' + args.data_format).name
        if not (data_root / name).is_file():
            raise ValueError(f'Missing dataset: {data_root / name}')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_%f')
    destination = RESULTS / stamp
    destination.mkdir(parents=True)
    (destination / 'requested-config.json').write_text(json.dumps(config, indent=2))
    (destination / 'data-identity.json').write_text(json.dumps(identity))
    (destination / 'source-commit.txt').write_text((SOURCE / '.deployment-commit').read_text())
    if args.command == 'continue':
        (destination / 'previous.txt').write_text(str(previous))
    commands = ['#!/bin/bash', 'set -euo pipefail', 'cd ' + shlex.quote(str(SOURCE)),
                'finish() { code=$?; printf "exit_code=%s\\n" "$code" > ' + shlex.quote(str(destination / 'completion.txt')) + '; }',
                'trap finish EXIT', 'exec 9>/workspace/research-experiment.lock', 'flock -n 9 || exit 75']
    for index, job in enumerate(jobs):
        path = destination / f'job_{index}.json'
        path.write_text(json.dumps(job, indent=2))
        command = [str(python), 'scripts/revision_experiments.py', str(path),
            '--data-root', str(data_root), '--data-format', args.data_format,
            '--output-dir', str(destination / f'job_{index}')]
        if factorial_pilot:
            command = ['/usr/bin/time', '-v', '-o', str(destination / f'job_{index}_resources.txt'),
                       'timeout', '--kill-after=30s', '30m', *command]
        commands.append(shlex.join(command))
    manager_snapshot = destination / 'manager.py'
    manager_snapshot.write_text(Path(__file__).read_text())
    commands.append(shlex.join([str(python), str(manager_snapshot), 'status', '--remote', '--finalize', str(destination)]))
    script = destination / 'start.sh'
    script.write_text('\n'.join(commands) + '\n')
    session = 'research-' + stamp
    command = 'bash ' + shlex.quote(str(script)) + ' > ' + shlex.quote(str(destination / 'run.log')) + ' 2>&1'
    run(['tmux', 'new-session', '-d', '-s', session, command])
    print(f'Started session {session}\nResults: {destination}\nAttach: tmux attach -t {session}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['setup', 'preflight', 'pilot', 'pilot-gan', 'factorial-pilot', 'full', 'partial', 'continue', 'status', 'download'])
    parser.add_argument('--host', default='runpod-research', help='Local SSH alias')
    parser.add_argument('--commit')
    parser.add_argument('--skip-tests', action='store_true', help='Skip setup tests, including tests that train small models')
    parser.add_argument('--config', default='/workspace/research-code/configs/revision_experiments.json', help='Pod JSON path; partial requires a separately prepared config')
    parser.add_argument('--data-root', default='/workspace/data/parquet')
    parser.add_argument('--data-format', choices=['csv', 'parquet'], default='parquet')
    parser.add_argument('--previous', help='Prior managed run directory for continue')
    parser.add_argument('--destination', type=Path, help='Local download directory')
    parser.add_argument('--confirm', action='store_true')
    parser.add_argument('--remote', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--finalize', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote:
        if args.finalize:
            finalize(args.finalize)
            return
        if args.command == 'setup':
            remote_setup(args)
        elif args.command == 'preflight':
            remote_preflight(args)
        elif args.command == 'status':
            subprocess.run(['tmux', 'ls'])
            for path in sorted(RESULTS.glob('*/completion.txt')):
                print(path, path.read_text().strip())
        else:
            if args.command == 'continue' and not args.previous:
                parser.error('continue requires --previous')
            remote_launch(args)
        return
    if args.host.startswith('-') or ':' in args.host or '/' in args.host:
        parser.error('--host must be an SSH alias or hostname, not an option or path')
    if args.command == 'download':
        if not args.destination:
            parser.error('download requires --destination')
        args.destination.mkdir(parents=True, exist_ok=True)
        source = f'{args.host}:{RESULTS}/'
        run(['rsync', '-a', '--checksum', source, str(args.destination) + '/'])
        verification = subprocess.check_output(['rsync', '-acn', '--itemize-changes', source, str(args.destination) + '/'], text=True)
        if verification.strip():
            raise RuntimeError('Remote results changed during transfer; retry when runs are stopped: ' + verification)
        print('Transfer verified by checksum (including synthetic_cache).')
        return
    remote_command = 'mkdir -p /workspace && cat > ' + MANAGER
    with Path(__file__).open('rb') as handle:
        run(['ssh', '-o', 'BatchMode=yes', args.host, remote_command], stdin=handle)
    arguments = [value for value in sys.argv[1:]] + ['--remote']
    run(['ssh', '-o', 'BatchMode=yes', args.host, shlex.join(['python3', MANAGER, *arguments])])


if __name__ == '__main__':
    main()
