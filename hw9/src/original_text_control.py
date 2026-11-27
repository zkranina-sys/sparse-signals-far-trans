#!/usr/bin/env python3
"""Execute only the instructor's masked original-text TF-IDF CBF control.

No model is loaded or called, and no generated-view/LLM prediction is created.
The instructor's unchanged TF-IDF and history scoring functions are imported.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import platform
import time

from instructor_comparison import (ROOT, INSTRUCTOR, load_frozen, masked_source_text,
                                   provided_encoder, save_results, sha_file, write_json)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline-dir', type=Path, default=ROOT / 'hw9/outputs/baseline')
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data/FAR-Trans')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'hw9/outputs/original_text_control')
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a fresh output directory; existing control evidence is immutable')
    out.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    protocol, contexts, assets, history, truth, baseline, pop, excluded = load_frozen(args.baseline_dir, args.data_dir)
    loading_seconds = time.perf_counter() - started
    eligible = sorted({item for context in contexts.values() for item in context['eligible_asset_ids']})
    phase = time.perf_counter()
    documents = {isin: masked_source_text(assets[isin]) for isin in eligible}
    vectors = provided_encoder.tfidf(documents)
    feature_seconds = time.perf_counter() - phase
    phase = time.perf_counter()
    predictions = {}
    for uid, context in contexts.items():
        scores = provided_encoder.history_scores(history.get(uid, {}), vectors)
        if not any(scores.values()):
            scores = pop
        ranking = sorted(context['eligible_asset_ids'], key=lambda isin: (-scores.get(isin, 0.0), isin))[:10]
        predictions[uid] = {'original_text_cbf': ranking}
    scoring_seconds = time.perf_counter() - phase
    phase = time.perf_counter()
    metrics = save_results(out, protocol, contexts, truth, baseline, predictions, [])
    write_json(out / 'protocol.json', protocol)
    write_json(out / 'source_documents.json', documents)
    saving_seconds = time.perf_counter() - phase
    manifest = {'completed': True, 'method': 'original_text_cbf', 'model_called': False,
                'generated_view_created': False, 'llm_predictions_created': False,
                'started_at_utc': started_at, 'ended_at_utc': datetime.now(timezone.utc).isoformat(),
                'protocol_hash': protocol['protocol_hash'], 'users': len(protocol['users']),
                'asset_count': len(documents), 'unique_document_count': len(set(documents.values())),
                'document_policy': 'Five supplied as-of categorical attributes; name/ISIN/ticker omitted from both planned comparison views',
                'control': 'Unchanged imported instructor raw-count smoothed-IDF TF-IDF and count-weighted cosine history_scores; full eligible universe; no generated view',
                'instructor_encoder_sha256': sha_file(INSTRUCTOR / 'encoder.py'),
                'shared_adapter_sha256': sha_file(ROOT / 'hw9/src/instructor_comparison.py'),
                'execution_source_sha256': sha_file(Path(__file__)),
                'python': platform.python_version(), 'platform': platform.platform(),
                'data_loading_verification_seconds': loading_seconds, 'feature_seconds': feature_seconds,
                'scoring_seconds': scoring_seconds, 'saving_seconds': saving_seconds,
                'whole_run_seconds': time.perf_counter() - started,
                'timing_scope': 'Whole original-text control process body including frozen data verification/load, feature building, scoring, and saving; four classical rankings copied unchanged from baseline',
                'blocked_comparison': 'LLM-generated view not executed; outside-restricted-process GPU request declined by user. No inference retry or replacement.',
                'excluded_rows': excluded}
    write_json(out / 'run_manifest.json', manifest)
    for method, result in metrics['methods'].items():
        print(f'{method}: all={result["ndcg_at_10"]:.4f}; nonempty={result["ndcg_at_10_nonempty"]:.4f}; users={result["users"]}', flush=True)
    print(f'No model called. Whole control body seconds={manifest["whole_run_seconds"]:.6f}', flush=True)


if __name__ == '__main__':
    main()
