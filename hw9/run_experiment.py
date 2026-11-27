#!/usr/bin/env python3
"""Sequential local HW9 experiment, retaining exact subprocess receipts."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / 'hw9'
PY = ROOT / '.venv/bin/python'
MODEL = ROOT / '.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1'


def execute(label, arguments):
    logs = HW / 'logs'
    logs.mkdir(exist_ok=True)
    receipt = logs / (label + '.json')
    if receipt.exists():
        old = json.loads(receipt.read_text())
        if old['exit_code'] != 0:
            raise RuntimeError(f'Previous failure {label}: preserve it and use a new label')
        print(f'SKIP completed {label}', flush=True)
        return
    cmd = [str(PY)] + [str(a) for a in arguments]
    env = dict(os.environ, PYTHONHASHSEED='0', HF_HUB_OFFLINE='1',
               TRANSFORMERS_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1',
               HF_HOME=str(ROOT / '.cache/huggingface'), TOKENIZERS_PARALLELISM='false')
    started_at = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    print(f'START {label}', flush=True)
    with (logs / (label + '.stdout.txt')).open('w') as stdout, (logs / (label + '.stderr.txt')).open('w') as stderr:
        result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
    data = {'label': label, 'command': cmd, 'started_at_utc': started_at,
            'ended_at_utc': datetime.now(timezone.utc).isoformat(),
            'whole_process_seconds': time.perf_counter() - start, 'exit_code': result.returncode,
            'stdout': str(logs / (label + '.stdout.txt')), 'stderr': str(logs / (label + '.stderr.txt'))}
    receipt.write_text(json.dumps(data, indent=2) + '\n')
    print(f'END {label} exit={result.returncode} seconds={data["whole_process_seconds"]:.2f}', flush=True)
    if result.returncode:
        raise RuntimeError(f'{label} failed; inspect saved stderr')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true', help='Classical runs and prompt preparation only; never load the model')
    args = parser.parse_args()
    settings = HW / 'protocol_frozen.json'
    if not settings.exists():
        files = ['source/starter.py', 'src/history_encoder.py',
                 'hw9/src/weight_experiment.py', 'hw9/src/instructor_comparison.py',
                 'instructor_repo/project/far-trans-llm/encoder.py', 'hw9/run_experiment.py']
        declaration = {'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
            'max_users': 500, 'selection': 'unchanged starter warm deterministic sha256(42:uid) order; first 500',
            'cutoff': '2021-06-01', 'horizon_days': 30, 'repeat_allowed': True,
            'candidate_count': 50, 'primary_metric': 'all-user mean nDCG@10 including empty truth as zero',
            'history_intervention': '4+ distinct retained historical Buy assets; count identity elsewhere',
            'main': 'unchanged HW8 five-attribute masked history relative-weight prompt',
            'ablation': 'only attribute values hidden as unknown in same prompt; scoring retains attributes',
            'decoding': 'pinned Qwen2.5-3B-Instruct, MPS float16, seed42 greedy512; instructor160',
            'student_check_selection': 'first nonempty-truth 4+ user in frozen cohort order; descriptive check only',
            'limitations': ['Original hw9_working_package.zip, HW9 report_draft.md and pilot_weight_diagnostics.csv unavailable after search; protocol reconstructed, not claimed identical to missing agreed plan.',
                            'Development cohort includes prior teaching100; not a new holdout or official final evaluation.',
                            'No student personal HW9 verification yet; all execution/checks are agent work.'],
            'source_sha256': {f: hashlib.sha256((ROOT / f).read_bytes()).hexdigest() for f in files}}
        settings.write_text(json.dumps(declaration, indent=2) + '\n')
    common = ['--data-dir', 'data/FAR-Trans', '--cutoff', '2021-06-01', '--horizon-days', '30',
              '--max-users', '500', '--cohort', 'warm', '--candidate-count', '50']
    execute('dev500_baselines', ['source/starter.py', 'run', *common, '--output-dir', 'hw9/outputs/baseline'])
    for condition in (() if args.prepare_only else ('attributes', 'no_attributes')):
        execute(condition + '_inference', ['hw9/src/weight_experiment.py', '--baseline-dir', 'hw9/outputs/baseline',
            '--output-dir', f'hw9/outputs/{condition}_inference', '--model-path', MODEL, '--condition', condition])
        execute(condition + '_evaluation', ['source/starter.py', 'run', *common,
            '--output-dir', f'hw9/outputs/{condition}', '--stage', 'encoder',
            '--responses', f'hw9/outputs/{condition}_inference/responses.jsonl', '--on-invalid', 'fallback'])
    for name in ('uniform', 'sqrt'):
        execute(name + '_evaluation', ['source/starter.py', 'run', *common,
            '--output-dir', f'hw9/outputs/{name}', '--plugin', f'src/{name}_encoder.py', '--on-invalid', 'error'])
    execute('instructor_preparation' if args.prepare_only else 'instructor_encoder',
        ['hw9/src/instructor_comparison.py', '--baseline-dir', 'hw9/outputs/baseline',
        '--data-dir', 'data/FAR-Trans', '--output-dir', 'hw9/outputs/instructor', '--model-path', MODEL] +
        (['--prepare-only'] if args.prepare_only else []))
    print('PREPARATION COMPLETED; NO MODEL CALLED' if args.prepare_only else 'ALL EXPERIMENTS COMPLETED', flush=True)


if __name__ == '__main__':
    main()
