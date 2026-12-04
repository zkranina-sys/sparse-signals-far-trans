#!/usr/bin/env python3
"""HW9 genuine local history weights, with a single prompt-information ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import history_encoder as h


def prompt_for(context, condition):
    if condition == 'attributes':
        return h.build_prompt(context)
    if condition != 'no_attributes':
        raise ValueError('Unknown prompt condition')
    # The intervention removes supplied attribute values only. Labels, ordering,
    # counts, instructions and the downstream categorical scorer are identical.
    hidden = dict(context, history=[dict(item, attributes=[]) for item in context['history']])
    return h.build_prompt(hidden)


def run(args):
    started = time.perf_counter()
    out = args.output_dir
    if (out / 'manifest.json').exists():
        raise ValueError('Completed inference directory is immutable')
    out.mkdir(parents=True, exist_ok=True)
    cache = out / 'cache'
    cache.mkdir(exist_ok=True)
    protocol = json.loads((args.baseline_dir / 'protocol.json').read_text())
    unsigned = {k: v for k, v in protocol.items() if k != 'protocol_hash'}
    if hashlib.sha256(json.dumps(unsigned, sort_keys=True).encode()).hexdigest() != protocol['protocol_hash']:
        raise ValueError('Frozen protocol hash is invalid')
    users = protocol['users']
    rows = h.read_jsonl(args.baseline_dir / 'contexts.jsonl')
    contexts = {c['user_id']: c for c in rows}
    if len(users) != len(set(users)) or len(contexts) != len(rows) or set(contexts) != set(users):
        raise ValueError('Contexts must cover each frozen user exactly once')
    context_hash = h.sha256_text(h.canonical_json([contexts[uid] for uid in users]))
    load_started = time.perf_counter()
    torch, transformers, tokenizer, model, snapshot, revision = h.load_local_model(args.model_path)
    model_load_seconds = time.perf_counter() - load_started
    identity = {'model': h.MODEL_ID, 'revision': revision, 'files': h.model_file_hashes(snapshot)}
    settings = {'seed': 42, 'do_sample': False, 'max_new_tokens': 512,
                'device': 'mps', 'dtype': 'float16', 'trust_remote_code': False,
                'local_files_only': True, 'condition': args.condition}
    calls = hits = failures = 0
    generation_seconds = reused_seconds = 0.0
    responses = []
    for index, uid in enumerate(protocol['users'], 1):
        context = contexts[uid]
        weights = h.original_weights(context)
        status = 'identity_outside_4plus'
        if len(context['history']) >= 4:
            prompt, labels = prompt_for(context, args.condition)
            descriptor = {'prompt': prompt, 'labels': labels, 'settings': settings, 'model': identity,
                          'protocol_hash': protocol['protocol_hash']}
            key = h.sha256_text(h.canonical_json(descriptor))
            target = cache / (key + '.json')
            hit = target.exists()
            if hit:
                record = json.loads(target.read_text())
                if record['descriptor'] != descriptor:
                    raise ValueError('Cache request mismatch')
                if record.get('status') not in ('valid', 'fallback'):
                    raise ValueError('Cache must record a completed valid output or explicit fallback')
                if record.get('raw_output_sha256') != h.sha256_text(record['raw_output']):
                    raise ValueError('Cached raw output hash mismatch')
                if record['status'] == 'fallback' and not record.get('error'):
                    raise ValueError('Cached fallback must preserve its validation error')
                hits += 1
                reused_seconds += record['generation_seconds']
            else:
                raw, n_in, n_out, seconds = h.generate(torch, tokenizer, model, prompt)
                try:
                    parsed = h.validate_model_weights(raw, labels)
                    result, error = 'valid', None
                except ValueError as exc:
                    parsed, result, error = None, 'fallback', str(exc)
                record = {'descriptor': descriptor, 'raw_output': raw,
                          'raw_output_sha256': h.sha256_text(raw), 'parsed_weights': parsed,
                          'status': result, 'error': error, 'input_tokens': n_in,
                          'output_tokens': n_out, 'generation_seconds': seconds}
                h.atomic_json(target, record)
                calls += 1
                generation_seconds += seconds
            status = record['status']
            if status == 'valid':
                # Revalidate genuine raw output even on cache hits.
                weights = h.response_weights(labels, h.validate_model_weights(record['raw_output'], labels))
            else:
                failures += 1
            h.append_jsonl(out / 'generations.jsonl', dict(record, cache_hit=hit,
                user_id=uid, cache_key=key, protocol_hash=protocol['protocol_hash']))
        responses.append({'user_id': uid, 'stage': 'encoder',
                          'protocol_hash': protocol['protocol_hash'], 'history_weights': weights})
        print(f'{args.condition} done {index}/{len(contexts)} {status}; new_calls={calls}', flush=True)
    with (out / 'responses.jsonl').open('w') as stream:
        for row in responses:
            stream.write(h.canonical_json(row) + '\n')
    h.write_json(out / 'manifest.json', {'completed': True, 'condition': args.condition,
        'protocol_hash': protocol['protocol_hash'], 'context_hash': context_hash,
        'model': identity, 'settings': settings,
        'python': platform.python_version(), 'torch': torch.__version__,
        'transformers': transformers.__version__, 'platform': platform.platform(),
        'model_generation_config': model.generation_config.to_dict(),
        'calls': calls, 'cache_hits': hits, 'invalid_output_fallbacks': failures,
        'outside_4plus_identity': sum(len(c['history']) < 4 for c in contexts.values()),
        'model_load_seconds': model_load_seconds,
        'new_generation_seconds': generation_seconds, 'reused_generation_seconds': reused_seconds,
        'whole_inference_process_seconds': time.perf_counter() - started})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline-dir', type=Path, required=True)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--model-path', type=Path, required=True)
    p.add_argument('--condition', choices=['attributes', 'no_attributes'], required=True)
    run(p.parse_args())
