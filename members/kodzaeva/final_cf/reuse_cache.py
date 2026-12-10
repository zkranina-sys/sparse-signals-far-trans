"""Explicit, receipt-backed cache migration across cohorts; never invokes a model."""
import argparse,importlib.metadata,json,platform
from pathlib import Path
import user_encoder as u
h=u.h

def validate_inputs(old,new):
    for field in ['rules','data_sha256','source_sha256']:
        if old[field]!=new[field]:raise ValueError('Changed '+field)
    for field in ['cutoff','horizon_days','data_dir']:
        if old['config'][field]!=new['config'][field]:raise ValueError('Changed '+field)

def migrate(old_input,new_input,source,target,model):
    old=json.loads(old_input.read_text());new=json.loads(new_input.read_text());validate_inputs(old,new)
    binding=json.loads((source/'binding.json').read_text())
    if binding['input_sha256']!=h.sha256_file(old_input):raise ValueError('Source input mismatch')
    if binding['rules']!=u.RULES or binding['runner_sha256']!=h.sha256_file(Path(u.__file__)) or binding['hw9_sha256']!=h.sha256_file(Path(h.__file__)):raise ValueError('Runner/rules mismatch')
    settings=dict(seed=42,do_sample=False,max_new_tokens=512,device='mps',dtype='float16',local_files_only=True,trust_remote_code=False,python=platform.python_version(),torch=importlib.metadata.version('torch'),transformers=importlib.metadata.version('transformers'))
    if binding['settings']!=settings:raise ValueError('Runtime/settings mismatch')
    if binding['model']!=dict(id=h.MODEL_ID,revision=h.MODEL_REVISION,files=h.model_file_hashes(model.resolve())) or model.resolve().name!=h.MODEL_REVISION:raise ValueError('Model files mismatch')
    newbinding=dict(binding,input_sha256=h.sha256_file(new_input));before={r['user_id']:r for r in old['rows']}
    verified=[]
    for row in new['rows']:
        prev=before.get(row['user_id'])
        if prev is None or len(row['history'])<4:continue
        if prev!=row:raise ValueError('History/mapping/numeric inputs changed')
        desc=dict(binding=binding,prompt=u.prompt_for(prev),labels=prev['labels'],history=prev['history'])
        key=h.sha256_text(h.canonical_json(desc));p=source/'cache'/(key+'.json')
        if not p.exists():continue # Infrastructure failures are retried, never adopted.
        record=u.compatible_record(json.loads(p.read_text()),desc)
        _,status,_=u.resolve(row,record['raw_output'])
        newdesc=dict(desc,binding=newbinding);newkey=h.sha256_text(h.canonical_json(newdesc))
        verified.append((newkey,dict(record,descriptor=newdesc),dict(user_id=row['user_id'],source_key=key,source_sha256=h.sha256_file(p),target_key=newkey,status=status,generation_seconds=record['generation_seconds'])))
    target.mkdir(parents=True,exist_ok=False);(target/'cache').mkdir()
    for key,record,_ in verified:h.atomic_json(target/'cache'/(key+'.json'),record)
    h.atomic_json(target/'binding.json',newbinding)
    h.atomic_json(target/'cache_migration.json',dict(source=str(source.resolve()),source_input_sha256=h.sha256_file(old_input),target_input_sha256=h.sha256_file(new_input),checks='same data, scoring sources, rules, cutoff/window, exact per-user history/mapping/numeric weights/prompt, model files, decoding/runtime and raw response hashes; cohort binding deliberately changed with provenance',imported=len(verified),entries=[r for _,_,r in verified]))
    print(json.dumps({'imported':len(verified),'new_intervention_requests':sum(len(r['history'])>=4 for r in new['rows'])-len(verified)}))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['old-input','new-input','source','target','model-path']:p.add_argument('--'+n,type=Path,required=True)
    a=p.parse_args();migrate(a.old_input,a.new_input,a.source,a.target,a.model_path)
