"""Read-only progress and process monitor for the manual factorial queues."""

import argparse
import csv
import json
import subprocess
import time
from pathlib import Path


DATASETS = [
    ('Vehicle Claim', '03_fraud_oracle.csv', 'latest-vehicle-claim.txt', ''),
    ('Credit Card', '01_creditcard.csv', 'latest-overnight.txt', '01_creditcard'),
    ('Bank Account', '04_bank_account.csv', 'latest-overnight.txt', '04_bank_account'),
    ('Online Payment', '05_online_payment.csv', 'latest-online-payment.txt', ''),
]


def collect_status(root):
    output = []
    for name, filename, marker, suffix in DATASETS:
        row = dict(dataset=name, success=0, failed=0, expected=1800,
                   state='Not started', checkpoint='')
        try:
            path = root / marker
            if not path.exists():
                output.append(row)
                continue
            directory = Path(path.read_text().strip()) / suffix
            config_path = directory / 'config.json'
            if not config_path.exists() and filename == '03_fraud_oracle.csv':
                config_path = root / 'vehicle-claim-config.json'
            if config_path.exists():
                config = json.loads(config_path.read_text())
                row['expected'] = len(config['datasets'][filename]) * len(config['seeds'])
            files = sorted((directory / 'results').glob('*/runs.csv'))
            if len(files) > 1:
                row['state'] = 'Multiple checkpoints; inspect'
            elif files:
                row['checkpoint'] = str(files[0])
                with files[0].open(newline='') as handle:
                    records = list(csv.DictReader(handle))
                selected = [item for item in records if item.get('filename') == filename]
                keys = [(item['exp_id'], item['seed']) for item in selected]
                row['success'] = sum(item.get('status') == 'success' for item in selected)
                row['failed'] = sum(item.get('status') == 'failed' for item in selected)
                row['state'] = 'Checkpoint available'
                if len(keys) != len(set(keys)):
                    row['state'] = 'Duplicate keys; inspect'
                elif row['success'] == row['expected'] and not row['failed']:
                    row['state'] = 'All rows successful'
                if (directory / 'completion.txt').exists():
                    row['state'] += '; ' + (directory / 'completion.txt').read_text().strip()
            elif (directory / 'run.log').exists():
                row['state'] = 'Log exists; no checkpoint'
        except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
            row['state'] = f'Read error: {error}'
        output.append(row)
    return output


def show_processes():
    output = subprocess.check_output(
        ['ps', '-eo', 'pid=,etime=,pcpu=,rss=,comm=,args='], text=True)
    print('\nActive experiment processes (CPU is lifetime average; RAM is RSS)')
    print(f'{"PID":>7} {"Elapsed":>13} {"CPU":>9} {"RAM GiB":>10}')
    for line in output.splitlines():
        fields = line.split(None, 5)
        if len(fields) == 6 and fields[4].startswith('python') and 'scripts/revision_experiments.py' in fields[5]:
            print(f'{fields[0]:>7} {fields[1]:>13} {float(fields[2]):>8.1f}% {int(fields[3])/1024**2:>10.2f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/workspace/full-factorial'))
    parser.add_argument('--processes', action='store_true')
    parser.add_argument('--watch', type=float, default=0, metavar='SECONDS')
    args = parser.parse_args()
    if args.watch < 0:
        parser.error('--watch must not be negative')
    try:
        while True:
            print(time.strftime('\n%Y-%m-%d %H:%M:%S %Z'))
            print(f'{"Dataset":<17} {"Successful":>12} {"Progress":>9} {"Failed":>7}  Checkpoint state')
            for row in collect_status(args.root):
                total = row['expected']
                progress = row['success'] / total if total else 0
                print(f'{row["dataset"]:<17} {row["success"]:>7}/{total:<4} {progress:>8.1%} {row["failed"]:>7}  {row["state"]}')
            if args.processes:
                show_processes()
            if not args.watch:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        print('\nMonitoring stopped; experiments were not stopped.')


if __name__ == '__main__':
    main()
