"""Repeat three actual local model calls with frozen settings, not new tuning."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('replayed_encoder', ROOT/'src/history_encoder.py')
enc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(enc)

def read(name): return json.loads((ROOT/name).read_text())
contexts = enc.read_jsonl(ROOT/'outputs/baseline/contexts.jsonl')
by_user = {x['user_id']:x for x in contexts}
group = [x for x in contexts if len(x['history'])>=4]
u1 = read('evidence/student_check_pending.json')['internal_customer_id']
longest = max(group,key=lambda x:len(x['history']))
chosen = [group[0],by_user[u1],longest]
assert len({x['user_id'] for x in chosen}) == 3
original = {x['user_id']:x for x in enc.read_jsonl(ROOT/'outputs/llm_full/generations.jsonl')}
responses = {x['user_id']:x for x in enc.read_jsonl(ROOT/'outputs/llm_full/responses.jsonl')}
folder = ROOT/'verification/model_replay'
if folder.exists(): raise SystemExit('Refusing to overwrite replay evidence')
folder.mkdir(parents=True)
specification = {'kind':'post-hoc reproducibility check, not another benchmark or tuning',
 'selection':['first historical4+ user','U1 chosen for the reported example','longest historical4+ history'],
 'selected_user_ids':[x['user_id'] for x in chosen],
 'source_sha256':enc.sha256_file(ROOT/'src/history_encoder.py'),
 'original_generation_sha256':enc.sha256_file(ROOT/'outputs/llm_full/generations.jsonl'),
 'generation_settings_unchanged':True,'future_truth_used_as_model_input':False}
enc.write_json(folder/'specification.json',specification)
snapshot = Path(read('evidence/model_download.json')['snapshot_path'])
torch,transformers,tokenizer,model,snapshot,revision=enc.load_local_model(snapshot)
cases=[]
for number,context in enumerate(chosen,1):
    uid=context['user_id']
    prompt,labels=enc.build_prompt(context)
    assert prompt==original[uid]['prompt']
    raw,nin,nout,seconds=enc.generate(torch,tokenizer,model,prompt)
    parsed=enc.validate_model_weights(raw,labels)
    weights=enc.response_weights(labels,parsed)
    case={'case_number':number,'user_id':uid,'historical_asset_count':len(context['history']),
      'prompt':prompt,'raw_output':raw,'input_tokens':nin,'output_tokens':nout,'generation_seconds':seconds,
      'prompt_matches_original':True,'raw_output_matches_original':raw==original[uid]['raw_output'],
      'weights_match_original':weights==responses[uid]['history_weights'],
      'token_counts_match_original':nin==original[uid]['input_tokens'] and nout==original[uid]['output_tokens']}
    enc.append_jsonl(folder/'actual_replays.jsonl',case)
    cases.append({k:v for k,v in case.items() if k not in ['prompt','raw_output']})
    print(f'replay {number}/3 weights_match={case["weights_match_original"]} raw_match={case["raw_output_matches_original"]}',flush=True)
passed=all(x['weights_match_original'] and x['raw_output_matches_original'] and x['token_counts_match_original'] for x in cases)
report={'status':'passed' if passed else 'failed','verification_kind':'actual local model replay of3 selected cases',
 'not_three_benchmark_repeats':True,'not_student_personal_verification':True,
 'model':enc.MODEL_ID,'revision':revision,'device':'mps','dtype':'float16',
 'settings':read('outputs/llm_full/run_manifest.json')['settings'],
 'dependencies':{'torch':torch.__version__,'transformers':transformers.__version__},'cases':cases,
 'total_generation_seconds':sum(x['generation_seconds'] for x in cases),
 'original_primary_metrics_unchanged':True,'specification':'verification/model_replay/specification.json'}
enc.write_json(ROOT/'evidence/model_replay_verification.json',report)
print(json.dumps({'status':report['status'],'cases':len(cases),'generation_seconds':report['total_generation_seconds']}))
raise SystemExit(0 if passed else 1)
