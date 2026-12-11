"""Offline check of the frozen submission. Needs no data and no third-party packages.

  python3 verify.py

Checks that every frozen file (code, Qwen vectors, asset texts, model) has the SHA-256 recorded in
outputs/final_config.json before the official run, and that outputs/predictions.csv is the scored file.
"""
import csv, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def main():
    cfg = json.loads((ROOT / 'outputs/final_config.json').read_text())
    run = json.loads((ROOT / 'outputs/avito/run_final.json').read_text())
    bad = 0
    for p, h in cfg['sha256'].items():
        ok = sha(p) == h
        bad += not ok
        print('OK  ' if ok else 'DIFF', p)
    for p in ('outputs/predictions.csv', 'outputs/avito/predictions.csv'):
        ok = sha(p) == run['predictions_sha256']
        bad += not ok
        print('OK  ' if ok else 'DIFF', p, '(official predictions)')
    rows = list(csv.DictReader((ROOT / 'outputs/predictions.csv').open()))
    users = {r['user_id'] for r in rows}
    shape = (len(rows) == 10000 and len(users) == 1000 and {r['method'] for r in rows} == {cfg['method']}
             and all(sorted(int(r['rank']) for r in rows if r['user_id'] == u) == list(range(1, 11)) for u in list(users)[:50]))
    bad += not shape
    print('OK  ' if shape else 'DIFF', 'predictions.csv: 10,000 rows, 1,000 users, one method, ranks 1-10')
    print('STATUS:', 'VERIFIED' if not bad else f'{bad} PROBLEM(S)')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
