#!/usr/bin/env python3
"""One genuine max-history resource preflight, cached for the same full protocol."""
from pathlib import Path
import gc
import hashlib
import json
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
import history_encoder as h
from resource_chunk_sdpa import bind_runtime_policy
from sdpa_query_chunk import install_query_chunking


def main():
    start=time.perf_counter()
    out=ROOT/'hw9/outputs/attributes_inference'
    policy,_=bind_runtime_policy(out)
    protocol=json.loads((ROOT/'hw9/outputs/baseline/protocol.json').read_text())
    contexts=h.read_jsonl(ROOT/'hw9/outputs/baseline/contexts.jsonl')
    context=max(contexts,key=lambda c:len(c['history']))
    prompt,labels=h.build_prompt(context)
    path=ROOT/'.cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/snapshots'/h.MODEL_REVISION
    print('Loading pinned model for max-history preflight',flush=True)
    torch,transformers,tokenizer,model,snapshot,revision=h.load_local_model(path)
    counters=install_query_chunking(torch,chunk_size=128)
    original_generate=model.generate
    def generate(*args,**kwargs):
        gc.collect()
        torch.mps.empty_cache()
        return original_generate(*args,**kwargs)
    model.generate=generate
    identity={'model':h.MODEL_ID,'revision':revision,'files':h.model_file_hashes(snapshot)}
    settings={'seed':42,'do_sample':False,'max_new_tokens':512,'device':'mps','dtype':'float16',
              'trust_remote_code':False,'local_files_only':True,'condition':'attributes'}
    descriptor={'prompt':prompt,'labels':labels,'settings':settings,'model':identity,
                'protocol_hash':protocol['protocol_hash']}
    key=h.sha256_text(h.canonical_json(descriptor))
    target=out/'cache'/f'{key}.json'
    if target.exists():
        raise ValueError('Preflight cache already exists; no duplicate generation allowed')
    print(f'Generating full {len(labels)}-asset history, query_chunk_size=128',flush=True)
    raw,n_in,n_out,seconds=h.generate(torch,tokenizer,model,prompt)
    try:
        parsed=h.validate_model_weights(raw,labels)
        status,error='valid',None
    except ValueError as exc:
        parsed,status,error=None,'fallback',str(exc)
    record={'descriptor':descriptor,'raw_output':raw,'raw_output_sha256':h.sha256_text(raw),
            'parsed_weights':parsed,'status':status,'error':error,'input_tokens':n_in,
            'output_tokens':n_out,'generation_seconds':seconds}
    h.atomic_json(target,record)
    h.append_jsonl(out/'generations.jsonl',dict(record,cache_hit=False,user_id=context['user_id'],
        cache_key=key,protocol_hash=protocol['protocol_hash']))
    proof={'model_called':True,'status':status,'history_assets':len(labels),'input_tokens':n_in,
           'output_tokens':n_out,'generation_seconds':seconds,'whole_process_body_seconds':time.perf_counter()-start,
           'runtime_policy':policy,'attention_execution':counters,'cache_key':key,
           'actual_attn_implementation':getattr(model.config,'_attn_implementation',None)}
    h.write_json(ROOT/'hw9/audit/long_history_preflight.json',proof)
    print(json.dumps(proof),flush=True)


if __name__=='__main__':
    main()
