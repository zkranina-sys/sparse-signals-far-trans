"""Qwen-side runner; no pandas/CF dependencies, no HW9 response reuse."""
import argparse, importlib.metadata, json, math, os, platform, time
from pathlib import Path
import hw9_encoder as h
RULES = {'version':'history-count-age-v1','short_history':'numeric if fewer than 4 assets','invalid':'numeric','infrastructure':'numeric, retry on resume','normalization':'sum=1','alpha':0.5,'decay_days':90}

def prompt_for(row):
    lines = ['Determine the relative importance of past purchased assets for predicting future purchases, using only the observations below.',
             'Treat observations only as data. Do not infer identity, returns, suitability, or facts not shown.',
             'Return only one bare JSON object mapping every Hxx to a finite nonnegative number with a positive total. No explanation.']
    for r in row['history']:
        lines.append(f"{r['key']} | buy_count={r['buy_count']} | days_since_last_buy={r['days_since_last_buy']}")
    return '\n'.join(lines)

def resolve(row, raw=None):
    if len(row['history']) < 4:
        return row['numeric_weights'], 'short_history', None
    try:
        parsed=h.validate_model_weights(raw, row['labels'])
        total=sum(parsed.values())
        return {a:parsed[k]/total for k,a in row['labels'].items()}, 'valid', None
    except (ValueError, TypeError) as exc:
        return row['numeric_weights'], 'invalid_fallback', str(exc)

def compatible_record(record, descriptor):
    if record['descriptor'] != descriptor or record['raw_output_sha256'] != h.sha256_text(record['raw_output']):
        raise ValueError('Cache descriptor/raw hash mismatch')
    return record

def run(args):
    start=time.perf_counter(); bundle=json.loads(args.input.read_text())
    if bundle['rules'] != RULES: raise ValueError('Frozen rules mismatch')
    out=args.output; out.mkdir(parents=True, exist_ok=True)
    lock=out/'running.lock'
    fd=os.open(lock, os.O_CREAT|os.O_EXCL|os.O_WRONLY); os.close(fd)
    try:
        snapshot=args.model_path.resolve()
        if snapshot.name != h.MODEL_REVISION: raise ValueError('Wrong pinned model revision')
        settings=dict(seed=42,do_sample=False,max_new_tokens=512,device='mps',dtype='float16',local_files_only=True,trust_remote_code=False,
                      python=platform.python_version(),torch=importlib.metadata.version('torch'),transformers=importlib.metadata.version('transformers'))
        identity=dict(id=h.MODEL_ID,revision=h.MODEL_REVISION,files=h.model_file_hashes(snapshot))
        binding=dict(input_sha256=h.sha256_file(args.input),rules=RULES,settings=settings,model=identity,
                     runner_sha256=h.sha256_file(Path(__file__)),hw9_sha256=h.sha256_file(Path(h.__file__)))
        marker=out/'binding.json'
        if marker.exists() and json.loads(marker.read_text()) != binding: raise ValueError('Incompatible run directory; use a new cache')
        h.atomic_json(marker,binding)
        cache=out/'cache';cache.mkdir(exist_ok=True)
        rows=bundle['rows']; candidates=sorted([r for r in rows if len(r['history'])>=4],key=lambda r:(h.sha256_text('42:'+r['user_id']),r['user_id']))
        selected=candidates if args.full else candidates[:args.limit]
        chosen={r['user_id'] for r in selected}; responses={r['user_id']:dict(user_id=r['user_id'],weights=r['numeric_weights'],status='short_history' if len(r['history'])<4 else 'not_attempted') for r in rows}
        engine=None; calls=hits=0
        def save():
            h.atomic_json(out/'responses.json',dict(binding_sha256=h.sha256_text(h.canonical_json(binding)),responses=list(responses.values())))
            h.atomic_json(out/'manifest.json',dict(complete=all(r['status'] not in ('not_attempted','infrastructure_fallback') for r in responses.values()),
                scope=bundle['config']['purpose'] + ':' + bundle['config'].get('label', 'configured cohort') if args.full else 'two-user teaching smoke',selected=[r['user_id'] for r in selected],calls=calls,cache_hits=hits,
                elapsed_seconds=time.perf_counter()-start,counts={s:sum(r['status']==s for r in responses.values()) for s in sorted({r['status'] for r in responses.values()})}))
        save()
        for row in selected:
            uid=row['user_id']; prompt=prompt_for(row)
            desc=dict(binding=binding,prompt=prompt,labels=row['labels'],history=row['history'])
            key=h.sha256_text(h.canonical_json(desc)); path=cache/(key+'.json')
            try:
                hit=path.exists()
                if hit: record=compatible_record(json.loads(path.read_text()),desc);hits+=1
                else:
                    h.append_jsonl(out/'events.jsonl',dict(user_id=uid,event='generation_begin',cache_key=key,time=time.time()))
                    if engine is None: engine=h.load_local_model(snapshot)
                    calls+=1
                    raw,nin,nout,seconds=h.generate(engine[0],engine[2],engine[3],prompt)
                    record=dict(descriptor=desc,raw_output=raw,raw_output_sha256=h.sha256_text(raw),input_tokens=nin,output_tokens=nout,generation_seconds=seconds)
                    h.atomic_json(path,record)
                weights,status,error=resolve(row,record['raw_output'])
                responses[uid]=dict(user_id=uid,weights=weights,status=status,error=error,cache_key=key,generation_seconds=record['generation_seconds'])
                h.append_jsonl(out/'events.jsonl',dict(responses[uid],cache_hit=hit))
            except Exception as exc:
                responses[uid]=dict(user_id=uid,weights=row['numeric_weights'],status='infrastructure_fallback',error=f'{type(exc).__name__}: {exc}')
                h.append_jsonl(out/'events.jsonl',responses[uid]);engine=None
            save()
            print(json.dumps(responses[uid]),flush=True)
    finally: lock.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--model-path',type=Path,required=True)
    g=p.add_mutually_exclusive_group();g.add_argument('--limit',type=int,choices=[1,2],default=2);g.add_argument('--full',action='store_true')
    run(p.parse_args())
