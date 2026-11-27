#!/usr/bin/env python3
"""Resource-only continuation of the frozen HW9 protocol; preserve every attempt."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import time

from run_experiment import ROOT, HW, PY, MODEL, execute


def chunked(condition, target, arguments, manifest):
    attempt = 1
    while not manifest.exists() or not json.loads(manifest.read_text()).get('completed'):
        while (HW / 'logs' / f'{condition}_chunk_{attempt:03d}.json').exists():
            attempt += 1
        label = f'{condition}_chunk_{attempt:03d}'
        cmd = [str(PY), 'hw9/src/resource_chunk_sdpa.py', '--max-new-calls', '16', target, *map(str, arguments)]
        import os
        env = dict(os.environ, PYTHONHASHSEED='0', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                   HF_HUB_DISABLE_TELEMETRY='1', HF_HOME=str(ROOT/'.cache/huggingface'),
                   TOKENIZERS_PARALLELISM='false')
        start = time.perf_counter()
        begin = datetime.now(timezone.utc).isoformat()
        print('START '+label, flush=True)
        with (HW/'logs'/f'{label}.stdout.txt').open('w') as out, (HW/'logs'/f'{label}.stderr.txt').open('w') as err:
            result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=out, stderr=err)
        receipt = {'label':label, 'command':cmd, 'started_at_utc':begin,
                   'ended_at_utc':datetime.now(timezone.utc).isoformat(),
                   'whole_process_seconds':time.perf_counter()-start, 'exit_code':result.returncode,
                   'controlled_chunk_boundary':result.returncode==75,
                   'stdout':str(HW/'logs'/f'{label}.stdout.txt'),
                   'stderr':str(HW/'logs'/f'{label}.stderr.txt')}
        (HW/'logs'/f'{label}.json').write_text(json.dumps(receipt,indent=2)+'\n')
        print(f'END {label} exit={result.returncode} seconds={receipt["whole_process_seconds"]:.2f}', flush=True)
        if result.returncode not in (0,75):
            raise RuntimeError(f'{label} failed; retained its receipt and all prior cache records')
        if result.returncode==0 and not manifest.exists():
            raise RuntimeError('Script returned without its completed manifest')
        attempt += 1


def main():
    amendment = HW/'audit/resource_continuation_sdpa.json'
    if not amendment.exists():
        declaration = {'declared_at_utc':datetime.now(timezone.utc).isoformat(),
            'reason':'First inference process exited -9 after46 cached calls; stderr reported out-of-space while writing an MPS graph; exact root cause not established.',
            'change':'Common128-query-row SDPA; fresh process after at most16 new model calls; clear unused cache before generation; fresh policy-bound caches.',
            'unchanged':['all six frozen source files','model revision/files','model.generate arguments','prompts','cohort','dtype','seed','greedy decoding','output budget','scoring','invalid-output policy'],
            'preservation':'Prior responses reused only on exact cache match; invalid outputs are reused too; no generation is interrupted for a planned chunk boundary.',
            'timing':'Generation timings now include the cleanup hook. Report total nonoverlapping attempt/chunk walltime and deduplicated source-generation cost, not only the last manifest new-call count.',
            'source_sha256':{f:hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in ['hw9/src/resource_chunk_sdpa.py','hw9/resume_sdpa_experiment.py']}}
        amendment.write_text(json.dumps(declaration,indent=2)+'\n')
    common = ['--data-dir','data/FAR-Trans','--cutoff','2021-06-01','--horizon-days','30',
              '--max-users','500','--cohort','warm','--candidate-count','50']
    for condition in ('attributes','no_attributes'):
        folder=HW/'outputs'/f'{condition}_inference'
        chunked(condition, 'hw9/src/weight_experiment.py',
            ['--baseline-dir','hw9/outputs/baseline','--output-dir',folder,
             '--model-path',MODEL,'--condition',condition], folder/'manifest.json')
        execute(condition+'_evaluation', ['source/starter.py','run',*common,
            '--output-dir',f'hw9/outputs/{condition}','--stage','encoder',
            '--responses',folder/'responses.jsonl','--on-invalid','fallback'])
    folder=HW/'outputs/instructor'
    chunked('instructor_encoder','hw9/src/instructor_comparison.py',
        ['--baseline-dir','hw9/outputs/baseline','--data-dir','data/FAR-Trans',
         '--output-dir',folder,'--model-path',MODEL],folder/'run_manifest.json')
    print('ALL FROZEN EXPERIMENTS COMPLETED',flush=True)


if __name__=='__main__':
    main()
