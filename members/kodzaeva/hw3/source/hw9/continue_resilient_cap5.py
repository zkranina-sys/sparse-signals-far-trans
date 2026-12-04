#!/usr/bin/env python3
"""Complete frozen model/scoring comparisons with logged infrastructure fallback."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import time
from run_experiment import ROOT, HW, PY, MODEL, execute


def run_chunks(condition, target, arguments, folder, manifest):
    count=1
    journal=HW/'audit/infrastructure_failures.jsonl'
    while not manifest.exists() or not json.loads(manifest.read_text()).get('completed'):
        while (HW/'logs'/f'resilient_{condition}_{count:03d}.json').exists():
            count+=1
        label=f'resilient_{condition}_{count:03d}'
        cmd=[str(PY),'hw9/src/resource_chunk.py','--max-new-calls','16',target,*map(str,arguments)]
        env=dict(os.environ,PYTHONHASHSEED='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                 HF_HUB_DISABLE_TELEMETRY='1',HF_HOME=str(ROOT/'.cache/huggingface'),TOKENIZERS_PARALLELISM='false')
        begin=datetime.now(timezone.utc).isoformat()
        start=time.perf_counter()
        stdout=HW/'logs'/f'{label}.stdout.txt'
        stderr=HW/'logs'/f'{label}.stderr.txt'
        print('START '+label,flush=True)
        with stdout.open('w') as out,stderr.open('w') as err:
            p=subprocess.run(cmd,cwd=ROOT,env=env,stdout=out,stderr=err)
        receipt={'label':label,'command':cmd,'started_at_utc':begin,
                 'ended_at_utc':datetime.now(timezone.utc).isoformat(),
                 'whole_process_seconds':time.perf_counter()-start,'exit_code':p.returncode,
                 'controlled_chunk_boundary':p.returncode==75,'stdout':str(stdout),'stderr':str(stderr)}
        receipt_path=HW/'logs'/f'{label}.json'
        receipt_path.write_text(json.dumps(receipt,indent=2)+'\n')
        print(f'END {label} exit={p.returncode} seconds={receipt["whole_process_seconds"]:.2f}',flush=True)
        if p.returncode in (0,75):
            count+=1
            continue
        if target!='hw9/src/weight_resilient.py' or p.returncode not in (-9,137):
            raise RuntimeError('Unresolved process failure; exact receipt retained: '+str(receipt_path))
        markers=[line[len('GENERATION_BEGIN '):] for line in stdout.read_text().splitlines()
                 if line.startswith('GENERATION_BEGIN ')]
        if not markers:
            raise RuntimeError('Failure before an identifiable generation; no fallback invented')
        pending=json.loads(markers[-1])
        if (folder/'cache'/f'{pending["cache_key"]}.json').exists():
            print('Completed cache survives process failure; reuse exact cache',flush=True)
            count+=1
            continue
        rows=[json.loads(line) for line in journal.read_text().splitlines() if line.strip()] if journal.exists() else []
        if any(r['condition']==condition and r['user_id']==pending['user_id'] for r in rows):
            raise RuntimeError('Duplicate infrastructure failure; stop rather than loop')
        if sum(r['condition']==condition for r in rows)>=5:
            raise RuntimeError('Infrastructure cap reached; keep remaining comparison incomplete')
        entry={**pending,'failure_kind':'infrastructure_process_killed','raw_output':None,
               'process_receipts':[str(receipt_path.relative_to(ROOT))],
               'observed_exit_codes':[p.returncode],'request_identification':'Direct GENERATION_BEGIN marker before the genuine request',
               'fallback':'original_buy_count_weights','recorded_at_utc':datetime.now(timezone.utc).isoformat()}
        with journal.open('a') as stream:
            stream.write(json.dumps(entry,sort_keys=True)+'\n')
        print('Recorded actual infrastructure count fallback for '+pending['user_id'],flush=True)
        count+=1


def main():
    common=['--data-dir','data/FAR-Trans','--cutoff','2021-06-01','--horizon-days','30',
            '--max-users','500','--cohort','warm','--candidate-count','50']
    for condition in ('attributes','no_attributes'):
        folder=HW/'outputs'/f'{condition}_inference'
        run_chunks(condition,'hw9/src/weight_resilient.py',
            ['--baseline-dir','hw9/outputs/baseline','--output-dir',folder,'--model-path',MODEL,
             '--condition',condition,'--infrastructure-journal','hw9/audit/infrastructure_failures.jsonl'],
            folder,folder/'manifest.json')
        execute(condition+'_evaluation',['source/starter.py','run',*common,
            '--output-dir',f'hw9/outputs/{condition}','--stage','encoder',
            '--responses',folder/'responses.jsonl','--on-invalid','fallback'])
    folder=HW/'outputs/instructor'
    run_chunks('instructor_encoder','hw9/src/instructor_comparison.py',
        ['--baseline-dir','hw9/outputs/baseline','--data-dir','data/FAR-Trans',
         '--output-dir',folder,'--model-path',MODEL],folder,folder/'run_manifest.json')
    print('ALL COMPARISONS EXECUTED WITH DECLARED FAILURE POLICY',flush=True)


if __name__=='__main__':
    main()
