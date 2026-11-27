#!/usr/bin/env python3
"""Run an unchanged inference script with bounded process-local MPS graph state.

Only lifecycle/allocator cleanup changes. The original model.generate receives
the same arguments. A chunk boundary is raised BEFORE starting an extra call.
"""
import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import history_encoder as h


class ChunkBoundary(BaseException):
    pass


class DeliveryDeadline(BaseException):
    pass


def check_delivery_deadline():
    path = ROOT / 'hw9/audit/execution_deadline.json'
    if path.exists():
        limit = datetime.fromisoformat(json.loads(path.read_text())['stop_starting_new_model_calls_at_utc'])
        if datetime.now(timezone.utc) >= limit:
            raise DeliveryDeadline()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--max-new-calls', type=int, default=16)
    p.add_argument('target')
    p.add_argument('arguments', nargs=argparse.REMAINDER)
    a = p.parse_args()
    if a.max_new_calls < 1:
        p.error('Require a positive chunk size')
    original_load = h.load_local_model
    state = {'completed_new_model_calls': 0, 'maximum_new_calls': a.max_new_calls,
             'cleanup': 'gc.collect and torch.mps.empty_cache immediately before each genuine generation',
             'generation_arguments_changed': False}

    def load(*args, **kwargs):
        check_delivery_deadline()
        result = original_load(*args, **kwargs)
        torch, _, _, model, _, _ = result
        generate = model.generate

        def bounded_generate(*gargs, **gkwargs):
            check_delivery_deadline()
            if state['completed_new_model_calls'] >= a.max_new_calls:
                raise ChunkBoundary()
            gc.collect()
            torch.mps.empty_cache()
            output = generate(*gargs, **gkwargs)
            state['completed_new_model_calls'] += 1
            return output

        model.generate = bounded_generate
        return result

    h.load_local_model = load
    sys.argv = [a.target, *a.arguments]
    try:
        runpy.run_path(str(ROOT / a.target), run_name='__main__')
    except ChunkBoundary:
        print('CONTROLLED_CHUNK_BOUNDARY ' + json.dumps(state), flush=True)
        return 75
    except DeliveryDeadline:
        print('DELIVERY_DEADLINE_REACHED ' + json.dumps(state), flush=True)
        return 76
    print('SCRIPT_COMPLETED ' + json.dumps(state), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
