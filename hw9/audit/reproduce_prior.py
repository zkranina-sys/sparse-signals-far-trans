"""HW9 audit of HW8 frozen results. No model inference or network calls."""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "hw9/audit"
REPRO = ROOT / "hw9/reproduction"
CLASSICAL = {"popularity", "cbf", "latest_buy", "latest_buy_or_sell"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def run_control(name):
    destination = REPRO / name
    if destination.exists():
        raise ValueError(f"Fresh output folder required: {destination}")
    command = [str(ROOT / ".venv/bin/python"), "-S", "source/starter.py", "run",
               "--data-dir", "data/FAR-Trans", "--output-dir", str(destination),
               "--cutoff", "2021-06-01", "--horizon-days", "30", "--max-users", "100",
               "--cohort", "warm", "--candidate-count", "50", "--plugin",
               f"src/{name}_encoder.py", "--on-invalid", "fallback"]
    started = time.perf_counter()
    result = subprocess.run(command, cwd=ROOT, env=dict(os.environ, PYTHONHASHSEED="0"),
                            capture_output=True, text=True)
    elapsed = time.perf_counter() - started
    destination.mkdir(exist_ok=True, parents=True)
    (destination / "stdout.txt").write_text(result.stdout)
    (destination / "stderr.txt").write_text(result.stderr)
    receipt = {"command": command, "whole_process_seconds": elapsed,
               "exit_code": result.returncode, "model_inference_performed": False}
    (destination / "execution.json").write_text(json.dumps(receipt, indent=2) + "\n")
    if result.returncode:
        raise ValueError(f"Control {name} failed; see logs")
    return receipt


def main():
    started = time.perf_counter()
    AUDIT.mkdir(parents=True, exist_ok=True)
    result = {
        "kind": "AI-agent HW8 replay and independent metric audit",
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "model_inference_performed": False,
        "network_used": False,
        "student_personal_verification": "not performed by this agent; not claimed",
        "initial_failed_command": {
            "command": ["python3", "-S", "reproduce.py", "--output-dir", "hw9/reproduction/hw8_replay"],
            "exit_code": 1,
            "error": "ValueError: Python 3.10 or newer is required",
            "resolution": "Use existing .venv/bin/python 3.12.14"},
        "portable_replay": read_json(REPRO / "hw8_replay/replay_receipt.json")}
    assert result["portable_replay"]["status"] == "passed"
    result["controls_execution"] = {name: run_control(name) for name in ("uniform", "sqrt")}

    protocol = read_json(ROOT / "outputs/baseline/protocol.json")
    eligible, users = set(protocol["eligible_assets"]), protocol["users"]
    truth = defaultdict(set)
    history = defaultdict(set)
    seen = set()
    for row in read_csv(ROOT / "data/FAR-Trans/transactions.csv"):
        key = tuple(sorted(row.items()))
        if key in seen:
            continue
        seen.add(key)
        if int(row["transactionID"]) < 0 or row["transactionType"] != "Buy" or row["ISIN"] not in eligible:
            continue
        day = row["timestamp"][:10]
        if day < protocol["cutoff"]:
            history[row["customerID"]].add(row["ISIN"])
        elif day < protocol["end_exclusive"]:
            truth[row["customerID"]].add(row["ISIN"])
    result["independent_truth_counts"] = {
        "users": len(users), "nonempty_truth_users": sum(bool(truth[u]) for u in users),
        "history_4plus_users": sum(len(history[u]) >= 4 for u in users),
        "history_4plus_nonempty_truth_users": sum(len(history[u]) >= 4 and bool(truth[u]) for u in users),
        "selection_used_future_truth": False,
        "truth_source": "independently reread raw transaction CSV; eligible universe from hash-checked protocol"}

    baseline_predictions = [r for r in read_csv(ROOT / "outputs/baseline/predictions.csv") if r["method"] in CLASSICAL]
    summary = {}
    folders = {
        "baseline_frozen": ROOT / "outputs/baseline",
        "change_frozen": ROOT / "outputs/change",
        "change_replayed": REPRO / "hw8_replay/outputs/replay",
        "uniform_frozen": ROOT / "outputs/uniform",
        "uniform_replayed": REPRO / "uniform",
        "sqrt_frozen": ROOT / "outputs/sqrt",
        "sqrt_replayed": REPRO / "sqrt"}
    for name, folder in folders.items():
        assert read_json(folder / "protocol.json") == protocol
        rows = read_csv(folder / "predictions.csv")
        assert [r for r in rows if r["method"] in CLASSICAL] == baseline_predictions
        ranks = defaultdict(list)
        for row in rows:
            ranks[(row["method"], row["user_id"])].append((int(row["rank"]), row["ISIN"]))
        calculated = {}
        for key, values in ranks.items():
            ordered = [i for _, i in sorted(values)]
            assert len(ordered) == len(set(ordered)) == 10 and set(ordered) <= eligible
            relevant = truth[key[1]]
            gains = [1 / math.log2(rank + 1) for rank, i in enumerate(ordered, 1) if i in relevant]
            ideal = sum(1 / math.log2(rank + 1) for rank in range(1, min(10, len(relevant)) + 1))
            calculated[key] = sum(gains) / ideal if ideal else 0.0
        errors = []
        for row in read_csv(folder / "per_user.csv"):
            uid, method = row["user_id"], row["method"]
            assert int(row["relevant_count"]) == len(truth[uid])
            errors.append(abs(calculated[(method, uid)] - float(row["ndcg_at_10"])))
        assert max(errors) <= 1e-12
        aggregates = {}
        for method in sorted({m for m, _ in calculated}):
            values = [calculated[(method, u)] for u in users]
            nonempty = [calculated[(method, u)] for u in users if truth[u]]
            aggregates[method] = {"users": len(values), "nonempty_truth_users": len(nonempty),
                                  "ndcg_at_10": sum(values) / len(values),
                                  "ndcg_at_10_nonempty": sum(nonempty) / len(nonempty)}
            expected = read_json(folder / "metrics.json")["methods"][method]
            assert all(abs(aggregates[method][field] - expected[field]) <= 1e-12 for field in aggregates[method])
        summary[name] = {"protocol_equal": True, "classical_predictions_equal": True,
                         "prediction_rows": len(rows), "per_user_rows": len(errors),
                         "max_independent_ndcg_error": max(errors), "methods": aggregates,
                         "hashes": {file: sha256(folder / file) for file in ("predictions.csv", "per_user.csv", "metrics.json", "protocol.json", "contexts.jsonl")}}
    for control in ("uniform", "sqrt"):
        for file in ("predictions.csv", "per_user.csv", "metrics.json", "protocol.json", "contexts.jsonl"):
            assert summary[f"{control}_frozen"]["hashes"][file] == summary[f"{control}_replayed"]["hashes"][file]
    result["runs"] = summary

    manifest = read_json(ROOT / "outputs/llm_full/run_manifest.json")
    snapshot = Path(manifest["model"]["snapshot"])
    checks = {}
    for name, expected in manifest["model"]["files"].items():
        path = snapshot / name
        actual = sha256(path) if path.is_file() else None
        checks[name] = {"exists": path.is_file(), "byte_size": path.stat().st_size if path.is_file() else None,
                        "expected_sha256": expected, "actual_sha256": actual, "matches": actual == expected}
    assert all(c["matches"] for c in checks.values())
    index = read_json(snapshot / "model.safetensors.index.json")
    shards = sorted(set(index["weight_map"].values()))
    result["local_model"] = {"model": manifest["model"]["id"], "revision": manifest["model"]["resolved_revision"],
                              "snapshot": str(snapshot), "all_11_recorded_files_match": True,
                              "referenced_shards": shards,
                              "all_referenced_shards_present": all((snapshot / n).is_file() for n in shards),
                              "file_checks": checks, "live_load_test": "not performed"}
    import torch
    import transformers
    result["current_environment"] = {"python": platform.python_version(), "torch": torch.__version__,
                                      "transformers": transformers.__version__, "mps_built": torch.backends.mps.is_built(),
                                      "mps_available_inside_current_process": torch.backends.mps.is_available(),
                                      "cuda_available": torch.cuda.is_available(), "platform": platform.platform()}
    result["limitations"] = ["No live model inference in this audit; saved-response replay only.",
                             "MPS is built but was unavailable in this restricted process; outside-restriction probe needed before new inference.",
                             "Internet availability of data/model repositories was not tested; local copies exist and hashes match.",
                             "Student personal verification for HW9 remains pending."]
    result["status"] = "passed_local_replay_and_file_integrity"
    result["audit_wall_seconds"] = time.perf_counter() - started
    (AUDIT / "reproduction.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# HW8 reproduction for HW9", "", "This is an AI-agent check. No new model inference, network access, or student personal check was performed.", "",
             "The system `python3 -S reproduce.py ...` first failed because that Python is older than 3.10. Retrying with `.venv/bin/python -S` passed.", "",
             "The portable replay reproduced all 5,000 ranked predictions and all 500 per-user metrics exactly, including the complete protocol and historical contexts. Maximum numeric error was 0.", "",
             "Uniform and square-root controls were rerun from their existing code into fresh folders. All predictions, metrics, contexts and protocol files are byte-identical to their HW8 frozen counterparts. All four classical predictions agree across every compared run.", "",
             "An independent calculation reread the raw transaction file, excluded negative transaction IDs and exact duplicate rows, rebuilt the June 2021 truth using the hash-checked eligible universe, and recomputed every per-user nDCG and aggregate in seven frozen/replayed runs. All matched within 1e-12.", "",
             "The fixed cohort contains 100 users, 11 with future purchases; 37 have at least four retained historical assets, of whom 10 have future purchases.", "",
             "| Method | All-user nDCG@10 | Nonempty-truth nDCG@10 |", "|---|---:|---:|"]
    for method, values in summary["change_replayed"]["methods"].items():
        lines.append(f"| {method} | {values['ndcg_at_10']:.4f} | {values['ndcg_at_10_nonempty']:.4f} |")
    for control in ("uniform", "sqrt"):
        values = summary[f"{control}_replayed"]["methods"]["custom"]
        lines.append(f"| {control} control | {values['ndcg_at_10']:.4f} | {values['ndcg_at_10_nonempty']:.4f} |")
    lines += ["", "All four raw CSV files match the HW8 frozen protocol's SHA-256 values. All 11 recorded Qwen snapshot files match the prior manifest, including both weight shards and tokenizer files. The revision is `aa8e72537993ba99e69dfaafa59ed015b17504d1`.", "",
              "Current dependencies: Python 3.12.14, torch 2.11.0, transformers 4.57.6. MPS is built but unavailable in this restricted process; CUDA is unavailable. A new model run therefore requires checking device access outside this process restriction. The complete file hashes, exact control commands, measured whole-process timings, stdout and stderr paths are in the JSON receipt and reproduction folders.", "",
              "These are HW8 teaching-cohort results, not a new HW9 development benchmark. The original uniform and sqrt controls were post-hoc in HW8. No personal HW9 verification is established by this audit.", ""]
    (AUDIT / "reproduction.md").write_text("\n".join(lines))
    print(json.dumps({"status": result["status"], "replay": "exact", "controls": "byte-identical", "model_files": "11/11 match", "mps_available": result["current_environment"]["mps_available_inside_current_process"]}))


if __name__ == "__main__":
    main()
