"""Independent stdlib-only integrity and nDCG audit of completed HW9 files.

Does not import experiment/starter code, load a model, or change predictions.
Run only after all frozen pipeline subprocesses and the full analyzer finish.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "hw9"
CLASSICAL = {"popularity", "cbf", "latest_buy", "latest_buy_or_sell"}
RUNS = {"baseline": set(), "attributes": {"custom"}, "no_attributes": {"custom"},
        "uniform": {"custom"}, "sqrt": {"custom"},
        "instructor": {"original_text_cbf", "llmrec_encoder"},
        "original_text_control": {"original_text_cbf"}}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def evidence_path(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    try:
        path.relative_to(ROOT)
    except ValueError:
        metadata = read(HW / 'release_metadata.json')
        origin = Path(metadata.get('origin_workspace', '/Users/laptop/Documents/ChatGPT/ml new 2'))
        path = ROOT / path.relative_to(origin)
    path.resolve().relative_to(ROOT.resolve())
    return path


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HW / "audit/completed_integrity.json")
    parser.add_argument("--outputs-dir", type=Path, default=HW / "outputs")
    parser.add_argument("--analysis-dir", type=Path, default=HW / "analysis")
    parser.add_argument("--allow-partial", action="store_true",
                        help="Audit completed main/ablation; leave an unfinished instructor Encoder explicitly incomplete")
    args = parser.parse_args()
    outputs_dir, analysis_dir = args.outputs_dir.resolve(), args.analysis_dir.resolve()
    require(not args.output.exists(), "Preserve previous receipt; use a fresh --output")
    declaration = read(HW / "protocol_frozen.json")
    frozen_source = {name: sha(ROOT / name) == expected
                     for name, expected in declaration["source_sha256"].items()}
    require(all(frozen_source.values()), "Frozen experiment source changed")
    resource = read(HW / "audit/resource_continuation.json")
    resource_source = {}
    for name, expected in resource["source_sha256"].items():
        match = sha(ROOT / name) == expected
        if not match and name == 'hw9/src/resource_chunk.py':
            old = HW / 'source_versions/resource_chunk_before_deadline.py'
            match = old.is_file() and sha(old) == expected
        resource_source[name] = match
    require(all(resource_source.values()), "Declared resource continuation source changed")
    active = read(HW / 'audit/resilient_runtime_amendment.json')
    active_source = {name: sha(ROOT / name) == expected for name, expected in active['source_sha256'].items()}
    require(all(active_source.values()), 'Active resilient/deadline source amendment differs from current files')
    protocol = read(outputs_dir / "baseline/protocol.json")
    unsigned = {k: v for k, v in protocol.items() if k != "protocol_hash"}
    require(hashlib.sha256(json.dumps(unsigned, sort_keys=True).encode()).hexdigest()
            == protocol["protocol_hash"], "Invalid protocol hash")
    for filename, expected in protocol["source_sha256"].items():
        require(sha(ROOT / "data/FAR-Trans" / filename) == expected, "Raw data changed")
    users, eligible = protocol["users"], set(protocol["eligible_assets"])
    require(len(users) == len(set(users)) == 500, "Unexpected cohort")
    initial = read(HW / "audit/dev500_independent.json")
    for filename, expected in initial["runs"]["baseline"]["hashes"].items():
        require(sha(outputs_dir / "baseline" / filename) == expected,
                "Original dev500 baseline changed after model execution")

    truth, seen = defaultdict(set), set()
    for row in csv_rows(ROOT / "data/FAR-Trans/transactions.csv"):
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        if (int(row["transactionID"]) >= 0 and row["transactionType"] == "Buy"
                and row["ISIN"] in eligible and protocol["cutoff"] <= row["timestamp"][:10]
                < protocol["end_exclusive"]):
            truth[row["customerID"]].add(row["ISIN"])
    require(sum(bool(truth[u]) for u in users) == 62, "Unexpected raw truth coverage")
    all_rankings, audit, classical_reference = {}, {}, None
    missing_runs = []
    for run, extra in RUNS.items():
        folder = outputs_dir / run
        if run == 'instructor':
            manifest_path = folder / 'run_manifest.json'
            teacher_complete = manifest_path.is_file() and read(manifest_path).get('completed') is True
            if not teacher_complete and args.allow_partial:
                missing_runs.append('instructor')
                continue
        require(read(folder / "protocol.json") == protocol, f"Protocol mismatch: {run}")
        rankings = defaultdict(list)
        for row in csv_rows(folder / "predictions.csv"):
            key = row["method"], row["user_id"]
            require(key[1] in users and int(row["rank"]) == len(rankings[key]) + 1,
                    f"Invalid prediction coverage/order: {run}")
            rankings[key].append(row["ISIN"])
        require(set(rankings) == {(method, u) for method in CLASSICAL | extra for u in users},
                f"Method/user coverage mismatch: {run}")
        for ranking in rankings.values():
            require(len(ranking) == len(set(ranking)) == 10 and set(ranking) <= eligible,
                    f"Invalid top10: {run}")
        classical = {key: val for key, val in rankings.items() if key[0] in CLASSICAL}
        if classical_reference is None:
            classical_reference = classical
        require(classical == classical_reference, f"Classical output changed: {run}")
        values = {}
        for (method, uid), ranking in rankings.items():
            dcg = math.fsum(1 / math.log2(rank + 1) for rank, isin in enumerate(ranking, 1)
                            if isin in truth[uid])
            idcg = math.fsum(1 / math.log2(rank + 1)
                             for rank in range(1, min(10, len(truth[uid])) + 1))
            values[(method, uid)] = dcg / idcg if idcg else 0.0
        per_user = list(csv_rows(folder / "per_user.csv"))
        require(len(per_user) == len(values), f"Per-user row coverage mismatch: {run}")
        errors, keys = [], set()
        for row in per_user:
            key = row["method"], row["user_id"]
            require(key not in keys and key in values, f"Duplicate/unexpected per-user row: {run}")
            keys.add(key)
            require(int(row["relevant_count"]) == len(truth[key[1]]), f"Wrong raw truth count: {run}")
            errors.append(abs(float(row["ndcg_at_10"]) - values[key]))
        require(max(errors) < 1e-12, f"Independent per-user nDCG mismatch: {run}")
        metrics = read(folder / "metrics.json")
        for method in CLASSICAL | extra:
            row = metrics["methods"][method]
            require(row["users"] == 500 and row["nonempty_truth_users"] == 62,
                    f"Wrong aggregate denominator: {run}")
            means = {"ndcg_at_10": math.fsum(values[(method, u)] for u in users) / 500,
                     "ndcg_at_10_nonempty": math.fsum(values[(method, u)] for u in users if truth[u]) / 62}
            require(all(abs(row[k] - value) < 1e-12 for k, value in means.items()),
                    f"Independent aggregate nDCG mismatch: {run}")
        if run in ("attributes", "no_attributes", "uniform", "sqrt"):
            require(sha(folder / "contexts.jsonl") == sha(outputs_dir / "baseline/contexts.jsonl"),
                    f"Historical contexts changed: {run}")
        audit[run] = {"prediction_rows": len(rankings) * 10, "per_user_rows": len(per_user),
                      "max_independent_ndcg_error": max(errors), "classical_rankings_identical": True,
                      "hashes": {f: sha(folder / f) for f in
                                 ("protocol.json", "predictions.csv", "per_user.csv", "metrics.json")}}
        all_rankings[run] = rankings
    if 'instructor' in all_rankings:
        require(all(all_rankings["instructor"][("original_text_cbf", u)] ==
                    all_rankings["original_text_control"][("original_text_cbf", u)] for u in users),
                "Instructor original-text control differs from the separately executed matched control")

    generation_checks = {}
    for condition in ("attributes", "no_attributes"):
        folder = outputs_dir / f"{condition}_inference"
        manifest = read(folder / "manifest.json")
        require(manifest["completed"] is True and manifest["protocol_hash"] == protocol["protocol_hash"],
                f"Inference incomplete: {condition}")
        require(manifest["calls"] + manifest["cache_hits"] + manifest.get("infrastructure_fallbacks", 0) == 160 and
                manifest["outside_4plus_identity"] == 340, f"Inference coverage mismatch: {condition}")
        responses = jsonl(folder / "responses.jsonl")
        require(len(responses) == len({r["user_id"] for r in responses}) == 500 and
                {r["user_id"] for r in responses} == set(users), f"Response coverage mismatch: {condition}")
        rows = jsonl(folder / "generations.jsonl")
        for row in rows:
            require(row["protocol_hash"] == protocol["protocol_hash"], "Generation protocol mismatch")
            if row['status'] == 'infrastructure_fallback':
                require(all(row.get(field) is None for field in ('raw_output', 'raw_output_sha256',
                    'parsed_weights', 'input_tokens', 'output_tokens', 'generation_seconds')),
                    'Infrastructure fallback must not fabricate model output or per-call measurements')
                require(row.get('cache_hit') is None and row.get('generation_invoked_in_this_process') is False,
                    'Infrastructure fallback cannot be a genuine/cache-hit model response')
                source = row['descriptor']
                prompt_hash = hashlib.sha256(source['prompt'].encode()).hexdigest()
                for evidence in row['infrastructure_evidence']:
                    require(evidence['prompt_sha256'] == prompt_hash and evidence['user_id'] == row['user_id']
                            and evidence['condition'] == condition and evidence['protocol_hash'] == protocol['protocol_hash'],
                            'Infrastructure evidence differs from actual request')
                    for receipt in evidence['verified_process_receipts']:
                        path = evidence_path(receipt['path'])
                        require(sha(path) == receipt['sha256'] and read(path)['exit_code'] == receipt['exit_code']
                                and receipt['exit_code'] not in (0, 75, 76), 'Infrastructure receipt invalid/changed')
                weights = next(r['history_weights'] for r in responses if r['user_id'] == row['user_id'])
                contexts = {r['user_id']: r for r in jsonl(outputs_dir / 'baseline/contexts.jsonl')}
                require(weights == {item['id']: item['buy_count'] for item in contexts[row['user_id']]['history']},
                        'Infrastructure fallback changed count identity')
                require(not (folder / 'cache' / (row['cache_key'] + '.json')).exists(),
                        'Infrastructure fallback must not create a model-response cache')
            else:
                require(hashlib.sha256(row["raw_output"].encode()).hexdigest() == row["raw_output_sha256"],
                        "Raw model text changed after generation")
        generation_checks[condition] = {"completed": True, "new_calls": manifest["calls"],
                                        "cache_hits": manifest["cache_hits"],
                                        "generation_event_rows": len(rows),
                                        "invalid_output_fallbacks": manifest["invalid_output_fallbacks"],
                                        "infrastructure_fallbacks": manifest.get("infrastructure_fallbacks", 0),
                                        "responses_sha256": sha(folder / "responses.jsonl")}
    teacher = read(outputs_dir / "instructor/run_manifest.json") if 'instructor' in all_rankings else None
    if teacher is not None:
        require(teacher["completed"] is True and teacher["asset_count"] == 767 and
                teacher["new_calls"] + teacher["cache_hits"] == 767, "Instructor inference coverage mismatch")
    summary = read(analysis_dir / "summary.json")
    require(summary["complete_comparison"] is (not missing_runs) and set(summary["missing_runs"]) == set(missing_runs),
            "Independent analysis completion/missing-method status differs from actual manifests")
    require(summary["protocol_hash"] == protocol["protocol_hash"], "Analysis protocol mismatch")
    confirmation = read(HW / "audit/student_confirmation.json")
    require(confirmation["status"] == "COMPLETED_FOR_U30_ORIGINAL_TEXT_CBF_ONLY",
            "Scoped student-check evidence is missing")
    infra_total = sum(value['infrastructure_fallbacks'] for value in generation_checks.values())
    status = ('passed_main_ablation_integrity_instructor_incomplete' if missing_runs else
              'passed_full_user_evaluation_and_real_failure_integrity' if infra_total else 'passed_completed_experiment_integrity')
    receipt = {"status": status,
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "verification_kind": "Independent AI-agent stdlib-only raw-label/DCG and file-integrity audit",
               "source_script_sha256": sha(Path(__file__)), "model_rerun_performed": False,
               "frozen_source_checks": frozen_source, "resource_amendment_source_checks": resource_source,
               "active_resilient_source_checks": active_source,
               "protocol_hash": protocol["protocol_hash"],
               "users": 500, "nonempty_truth_users": 62, "runs": audit,
               "full_user_evaluation_complete": True,
               "full_new_model_comparison_complete": not missing_runs,
               "missing_runs": missing_runs,
               "delivery_status": 'PARTIAL_RELEVANT_LLM_ENCODER_INCOMPLETE' if missing_runs else 'FULL_USER_EVALUATION_WITH_DISCLOSED_INFRASTRUCTURE_FALLBACKS',
               "all_history_model_responses_captured": infra_total == 0,
               "infrastructure_fallback_users_across_conditions": infra_total,
               "original_text_matched_control_exact_rankings": True if teacher is not None else None,
               "generation_checks": generation_checks,
               "instructor_calls_in_final_process": teacher["new_calls"] if teacher else None,
               "instructor_cache_hits_in_final_process": teacher["cache_hits"] if teacher else None,
               "incomplete_instructor_metric": None,
               "full_analyzer_source_sha256": sha(HW / "src/analyze_results.py"),
               "full_analyzer_summary_sha256": sha(analysis_dir / "summary.json"),
               "student_personal_verification": "User supplied original_text_cbf U30 ID/DCG/IDCG/nDCG calculation only",
               "student_confirmation_sha256": sha(HW / "audit/student_confirmation.json"),
               "missing_original_package": "Unchanged disclosed provenance limitation"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "receipt": str(args.output)}))


if __name__ == "__main__":
    main()
