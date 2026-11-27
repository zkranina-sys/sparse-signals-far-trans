#!/usr/bin/env python3
"""Masked teaching Encoder and its matched original-text control on a frozen run.

The instructor's TF-IDF, view combination, scoring and paraphrase validation are
imported unchanged. Adaptations: five attributes only and a pinned local MPS
float16 backend. This is the teaching adapter, not a trained LLM-Rec reproduction.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
INSTRUCTOR = ROOT / "instructor_repo/project/far-trans-llm"
sys.path.insert(0, str(INSTRUCTOR))
sys.path.insert(0, str(ROOT / "src"))
import encoder as provided_encoder
import history_encoder as history_backend

_spec = importlib.util.spec_from_file_location("hw9_frozen_starter", ROOT / "source/starter.py")
starter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(starter)

FIELDS = {"category": "assetCategory", "subcategory": "assetSubCategory",
          "sector": "sector", "industry": "industry", "market": "marketID"}
CLASSICAL = ("popularity", "cbf", "latest_buy", "latest_buy_or_sell")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sha_file(path):
    return history_backend.sha256_file(path)


def write_json(path, value):
    history_backend.atomic_json(path, value)


def masked_source_text(asset):
    """Instructor field aliases and unknown policy, with name removed in both views."""
    facts = {key: asset.get(source, "").strip() for key, source in FIELDS.items()}
    facts = {key: "unknown" if val in ("", "Not_Available", "nan") else val
             for key, val in facts.items()}
    return json.dumps(facts, sort_keys=True, ensure_ascii=False)


def load_frozen(baseline_dir, data_dir):
    protocol = json.loads((baseline_dir / "protocol.json").read_text())
    unsigned = {key: val for key, val in protocol.items() if key != "protocol_hash"}
    expected = hashlib.sha256(json.dumps(unsigned, sort_keys=True).encode()).hexdigest()
    if expected != protocol["protocol_hash"]:
        raise ValueError("Frozen protocol hash is invalid")
    for filename, expected_hash in protocol["source_sha256"].items():
        if sha_file(data_dir / filename) != expected_hash:
            raise ValueError(f"Frozen data hash mismatch: {filename}")
    users = protocol["users"]
    if len(users) != len(set(users)):
        raise ValueError("Duplicate frozen users")
    all_contexts = history_backend.read_jsonl(baseline_dir / "contexts.jsonl")
    contexts = {row["user_id"]: row for row in all_contexts}
    if len(contexts) != len(all_contexts) or set(contexts) != set(users):
        raise ValueError("Frozen contexts do not match users")
    contexts = {uid: contexts[uid] for uid in users}
    horizon = (date.fromisoformat(protocol["end_exclusive"]) -
               date.fromisoformat(protocol["cutoff"])).days
    assets, profiles, history, truth, end, excluded = starter.load_data(
        data_dir, protocol["cutoff"], horizon)
    if sorted(assets) != protocol["eligible_assets"] or end != protocol["end_exclusive"]:
        raise ValueError("Data-derived universe/window differs from frozen protocol")
    if any(uid not in profiles for uid in users):
        raise ValueError("Unknown frozen user")
    for uid, context in contexts.items():
        eligible = sorted(set(assets) - (set(history.get(uid, {}))
                          if protocol["exclude_seen"] else set()))
        if context["eligible_asset_ids"] != eligible or context["cutoff"] != protocol["cutoff"]:
            raise ValueError("Context universe/cutoff differs from frozen data")
        saved_history = {row["id"]: row["buy_count"] for row in context["history"]}
        if saved_history != dict(history.get(uid, {})):
            raise ValueError("Frozen history differs from data-derived past Buy history")
    baseline = {uid: {method: [] for method in CLASSICAL} for uid in users}
    with (baseline_dir / "predictions.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["method"] in CLASSICAL:
                target = baseline[row["user_id"]][row["method"]]
                if int(row["rank"]) != len(target) + 1:
                    raise ValueError("Nonconsecutive baseline ranking")
                target.append(row["ISIN"])
    for uid in users:
        for ranking in baseline[uid].values():
            starter.validate_ranking(ranking, contexts[uid]["eligible_asset_ids"])
            if len(ranking) != 10:
                raise ValueError("Baseline does not have ten recommendations")
    pop = starter.popularity_scores(history, assets)
    return protocol, contexts, assets, history, truth, baseline, pop, excluded


class PinnedMPSGenerator:
    """Cache each exact prompt; all new text is genuine local model inference."""
    def __init__(self, model_path, output_dir, protocol_hash):
        self.output_dir = output_dir
        self.cache_dir = output_dir / "generation_cache"
        self.cache_dir.mkdir(exist_ok=True)
        (self.torch, self.transformers, self.tokenizer, self.model,
         snapshot, revision) = history_backend.load_local_model(model_path)
        self.identity = {"model": history_backend.MODEL_ID, "revision": revision,
                         "files": history_backend.model_file_hashes(snapshot)}
        self.settings = {"device": "mps", "dtype": "float16", "seed": 42,
                         "do_sample": False, "local_files_only": True,
                         "trust_remote_code": False, "context_limit": 8192,
                         "max_new_tokens": 160, "thinking": False}
        self.protocol_hash = protocol_hash
        self.hits = self.calls = 0
        self.measured_generation_seconds = 0.0
        self.reused_generation_seconds = 0.0

    def generate(self, prompt, max_new_tokens=160):
        if max_new_tokens != 160:
            raise ValueError("Instructor comparison fixes max_new_tokens=160")
        descriptor = {"prompt": prompt, "settings": self.settings, "model": self.identity}
        key = digest(descriptor)
        target = self.cache_dir / f"{key}.json"
        hit = target.exists()
        if hit:
            cached = json.loads(target.read_text())
            if cached["descriptor"] != descriptor:
                raise ValueError("Generation cache descriptor mismatch")
            result = cached["response"]
            self.hits += 1
            self.reused_generation_seconds += result["seconds"]
        else:
            chat = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            inputs = self.tokenizer(chat, return_tensors="pt")
            n = int(inputs["input_ids"].shape[-1])
            if n + max_new_tokens > 8192:
                raise ValueError("Prompt exceeds instructor's fixed context budget")
            inputs = {key: val.to("mps") for key, val in inputs.items()}
            self.torch.mps.synchronize()
            started = time.perf_counter()
            with self.torch.inference_mode():
                outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                    do_sample=False, pad_token_id=self.tokenizer.eos_token_id)
            self.torch.mps.synchronize()
            elapsed = time.perf_counter() - started
            tokens = outputs[0, n:]
            result = {"text": self.tokenizer.decode(tokens, skip_special_tokens=True),
                      "input_tokens": n, "output_tokens": int(tokens.shape[-1]),
                      "seconds": elapsed}
            write_json(target, {"descriptor": descriptor, "response": result})
            self.calls += 1
            self.measured_generation_seconds += elapsed
        history_backend.append_jsonl(self.output_dir / "generations.jsonl", {
            "cache_key": key, "cache_hit": hit, "protocol_hash": self.protocol_hash,
            "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "settings": self.settings, "response": result})
        processed = self.hits + self.calls
        if processed == 1 or processed % 25 == 0:
            print(f"encoder assets processed={processed}; new calls={self.calls}; exact cache hits={self.hits}", flush=True)
        return result

    @property
    def metadata(self):
        return {"model": self.identity, "settings": self.settings,
                "python": platform.python_version(), "torch": self.torch.__version__,
                "transformers": self.transformers.__version__, "platform": platform.platform(),
                "new_calls": self.calls, "cache_hits": self.hits,
                "measured_new_generation_seconds": self.measured_generation_seconds,
                "reused_generation_seconds_counted_per_asset": self.reused_generation_seconds,
                "model_generation_config": self.model.generation_config.to_dict()}


def save_results(output_dir, protocol, contexts, truth, baseline, predictions, failures):
    records = []
    with (output_dir / "predictions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "user_id", "rank", "ISIN"])
        for uid in protocol["users"]:
            relevant = truth.get(uid, set()) & set(contexts[uid]["eligible_asset_ids"])
            combined = dict(baseline[uid], **predictions[uid])
            for method, ranking in combined.items():
                starter.validate_ranking(ranking, contexts[uid]["eligible_asset_ids"])
                records.append({"user_id": uid, "method": method,
                                "relevant_count": len(relevant),
                                "ndcg_at_10": starter.ndcg10(ranking, relevant)})
                writer.writerows((method, uid, rank, asset)
                                 for rank, asset in enumerate(ranking, 1))
    with (output_dir / "per_user.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    methods = sorted({row["method"] for row in records})
    metrics = {"protocol_hash": protocol["protocol_hash"],
               "methods": {method: starter.aggregate([row for row in records if row["method"] == method])
                           for method in methods},
               "encoder_failures": failures,
               "note": "Development purchase prediction; not suitability or profitability."}
    write_json(output_dir / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only and args.model_path is None:
        parser.error("--model-path is required unless --prepare-only")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "run_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()).get("completed"):
        raise ValueError("Completed comparison directory is immutable")
    if any((output_dir / name).exists() for name in ("metrics.json", "predictions.csv", "per_user.csv")):
        raise ValueError("Results already exist; choose a fresh output directory")
    started = time.perf_counter()
    protocol, contexts, assets, history, truth, baseline, pop, excluded = load_frozen(
        args.baseline_dir, args.data_dir)
    eligible = sorted({asset for context in contexts.values()
                       for asset in context["eligible_asset_ids"]})
    documents = {asset: masked_source_text(assets[asset]) for asset in eligible}
    provenance = {"instructor_encoder_sha256": sha_file(INSTRUCTOR / "encoder.py"),
                  "starter_sha256": sha_file(ROOT / "source/starter.py"),
                  "adapter_sha256": sha_file(Path(__file__)),
                  "asset_count": len(documents), "unique_document_count": len(set(documents.values())),
                  "protocol_hash": protocol["protocol_hash"], "users": len(protocol["users"]),
                  "document_policy": "Only five supplied categorical attributes; direct identifiers removed in both views",
                  "invalid_policy": "Instructor empty/>40-word validation; original document fallback; no repair/retry",
                  "generated_facts_validated": False,
                  "adaptations": ["masked shared attributes-only text", "MPS float16 pinned Qwen2.5-3B-Instruct"],
                  "adaptation_limits": "Provided teaching TF-IDF adapter; no trained MLP or paper encoder reproduction",
                  "timing_scope": "Whole adapter includes data verification/load, generation preparation, model load, inference, features, scoring and saving"}
    with (output_dir / "encoder_prompts.jsonl").open("w") as stream:
        for asset, text in documents.items():
            prompt = provided_encoder.paraphrase_prompt(text)
            stream.write(canonical({"asset_id": asset, "source_text": text,
                                    "prompt": prompt, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}) + "\n")
    write_json(output_dir / "protocol.json", protocol)
    preparation_seconds = time.perf_counter() - started
    write_json(output_dir / "encoder_preparation.json", dict(provenance,
        preparation_seconds=preparation_seconds, model_called=False))
    if args.prepare_only:
        print(canonical({"prepared": True, "model_called": False,
                         "asset_count": len(documents), "unique_document_count": len(set(documents.values())),
                         "users": len(protocol["users"]), "preparation_seconds": preparation_seconds}))
        return
    manifest = dict(provenance, completed=False, preparation_seconds=preparation_seconds)
    write_json(manifest_path, manifest)
    try:
        phase = time.perf_counter()
        generator = PinnedMPSGenerator(args.model_path, output_dir, protocol["protocol_hash"])
        manifest["backend_load_seconds"] = time.perf_counter() - phase
        phase = time.perf_counter()
        generated, failures = provided_encoder.generate_views(documents, generator, on_invalid="fallback")
        manifest["inference_loop_seconds"] = time.perf_counter() - phase
        write_json(output_dir / "generated_views.json", generated)
        phase = time.perf_counter()
        original = provided_encoder.tfidf(documents)
        combined = provided_encoder.combine_views(original, provided_encoder.tfidf(generated))
        manifest["feature_seconds"] = time.perf_counter() - phase
        phase = time.perf_counter()
        predictions = provided_encoder.predict(contexts, history, original, combined, pop)
        manifest["scoring_seconds"] = time.perf_counter() - phase
        phase = time.perf_counter()
        metrics = save_results(output_dir, protocol, contexts, truth, baseline, predictions, failures)
        manifest["saving_seconds"] = time.perf_counter() - phase
        manifest.update(generator.metadata)
        failed_assets = {item["asset_id"] for item in failures}
        manifest["invalid_unique_prompt_count"] = len({documents[item] for item in failed_assets})
        manifest["users_with_fallback_asset_in_history"] = sum(
            bool(set(history.get(uid, {})) & failed_assets) for uid in protocol["users"])
        manifest.update(completed=True, invalid_asset_count=len(failures), failures=failures,
                        whole_run_seconds=time.perf_counter() - started)
        write_json(manifest_path, manifest)
        for method, values in metrics["methods"].items():
            print(f"{method}: nDCG@10={values['ndcg_at_10']:.4f}; users={values['users']}", flush=True)
    except Exception as error:
        manifest.update(completed=False, error=f"{type(error).__name__}: {error}",
                        traceback=traceback.format_exc(), elapsed_seconds=time.perf_counter() - started)
        write_json(manifest_path, manifest)
        raise


if __name__ == "__main__":
    main()
