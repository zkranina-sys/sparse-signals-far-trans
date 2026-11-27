#!/usr/bin/env python3
"""Run frozen inference with query-chunked SDPA and bound runtime provenance."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import runpy
import sys
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'hw9/src'))
import history_encoder as h
from sdpa_query_chunk import install_query_chunking

QUERY_CHUNK_SIZE = 128


class ChunkBoundary(BaseException):
    pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind_runtime_policy(output_dir, chunk_size=128, *,
                        target='hw9/src/weight_experiment.py', max_new_calls=16):
    """Reject unbound legacy generations rather than relabeling their kernel."""
    target = (ROOT / target).resolve()
    relative = target.relative_to(ROOT).as_posix()
    if relative not in ('hw9/src/weight_experiment.py', 'hw9/src/instructor_comparison.py'):
        raise ValueError('This wrapper supports only the two frozen inference entrypoints')
    output = Path(output_dir).resolve()
    if chunk_size != QUERY_CHUNK_SIZE:
        raise ValueError('This recorded runtime fixes query_chunk_size=128')
    cache = output / ('cache' if target.name == 'weight_experiment.py' else 'generation_cache')
    policy = {'format': 'hw9-query-chunk-sdpa-runtime-v1',
              'target': relative, 'query_chunk_size': QUERY_CHUNK_SIZE,
              'max_new_calls_per_process': max_new_calls,
              'lifecycle': 'Main wrapper uses gc.collect/torch.mps.empty_cache before generation and a process cap; one-call preflight records its own bounded lifecycle.',
              'attention': 'Slice query rows only; preserve keys/values, mask rows, global causal offsets and scale. Bypass nonzero dropout or unsupported mask combinations.',
              'model_generate_arguments_changed': False,
              'legacy_cache_adoption': 'forbidden; use fresh policy-bound directories',
              'source_sha256': {name: digest(ROOT / name) for name in (
                  'hw9/src/resource_chunk_sdpa.py', 'hw9/src/sdpa_query_chunk.py',
                  'src/history_encoder.py', relative)}}
    paths = (output / 'runtime_policy.json', cache / 'runtime_policy.json')
    known = []
    for path in paths:
        if path.exists():
            if json.loads(path.read_text()) != policy:
                raise ValueError(f'Runtime policy/source mismatch: {path}; use a fresh directory')
            known.append(path)
    old_events = any((output / name).exists() for name in
                     ('generations.jsonl', 'responses.jsonl', 'manifest.json', 'run_manifest.json'))
    old_cache = cache.exists() and any(path.name != 'runtime_policy.json' for path in cache.iterdir())
    if len(known) != len(paths) and (old_events or old_cache):
        raise ValueError('Unbound legacy generation/cache files exist; preserve them and use fresh policy-bound output/cache folders')
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(exist_ok=True)
    for path in paths:
        if path.exists():
            continue
        temporary = path.with_name('.runtime_policy.' + uuid.uuid4().hex + '.tmp')
        temporary.write_text(json.dumps(policy, indent=2, sort_keys=True) + '\n')
        temporary.replace(path)
    return policy, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-new-calls', type=int, default=16)
    parser.add_argument('target')
    parser.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.max_new_calls < 1:
        parser.error('Require a positive chunk size')
    output = None
    for index, value in enumerate(args.arguments):
        if value == '--output-dir':
            output = args.arguments[index + 1]
        elif value.startswith('--output-dir='):
            output = value.split('=', 1)[1]
    if output is None:
        raise ValueError('Frozen entrypoint requires an explicit --output-dir')
    policy, output_dir = bind_runtime_policy(output, target=args.target, max_new_calls=args.max_new_calls)
    print('RUNTIME_POLICY_BOUND ' + json.dumps({'output': str(output_dir), 'policy': policy}), flush=True)
    original_load = h.load_local_model
    state = {'completed_new_model_calls': 0, 'maximum_new_calls': args.max_new_calls,
             'query_chunk_size': QUERY_CHUNK_SIZE, 'generation_arguments_changed': False}

    def load(*load_args, **load_kwargs):
        result = original_load(*load_args, **load_kwargs)
        torch, _, _, model, _, _ = result
        state['attention_policy'] = install_query_chunking(torch, chunk_size=QUERY_CHUNK_SIZE)
        state['actual_attn_implementation'] = getattr(model.config, '_attn_implementation', None)
        generate = model.generate

        def bounded_generate(*gargs, **gkwargs):
            if state['completed_new_model_calls'] >= args.max_new_calls:
                raise ChunkBoundary()
            gc.collect()
            torch.mps.empty_cache()
            result = generate(*gargs, **gkwargs)
            state['completed_new_model_calls'] += 1
            return result

        model.generate = bounded_generate
        return result

    h.load_local_model = load
    sys.argv = [args.target, *args.arguments]
    try:
        runpy.run_path(str(ROOT / args.target), run_name='__main__')
    except ChunkBoundary:
        print('CONTROLLED_CHUNK_BOUNDARY ' + json.dumps(state), flush=True)
        return 75
    print('SCRIPT_COMPLETED ' + json.dumps(state), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
