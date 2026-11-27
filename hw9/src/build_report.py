#!/usr/bin/env python3
"""Render an evidence-driven HW9 paper from independently audited actual outputs.

The default final report requires every comparison to be complete. An explicitly
requested partial report can be rendered with --allow-partial and is labelled
accordingly. Existing draft PDFs are never selected as the default destination.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from pypdf import PdfReader
import pypdfium2 as pdfium

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / "hw9"
FINAL = ROOT / "output/pdf/Maria_Kodzaeva_homework9_report_final.pdf"
NAVY, TEAL = colors.HexColor("#17364B"), colors.HexColor("#087F8C")
GRAY, PALE = colors.HexColor("#52616B"), colors.HexColor("#EDF4F6")
WIDTH = A4[0] - 96
LABELS = {
    "popularity": "Popularity", "cbf": "Categorical CBF (count weights)",
    "latest_buy": "Latest buy", "latest_buy_or_sell": "Latest buy or sell",
    "uniform_weights": "Uniform history weights", "sqrt_weights": "Square-root count weights",
    "history_attributes": "LLM history: attributes", "history_no_attributes": "LLM history: attributes hidden",
    "original_text_cbf": "Original-text TF-IDF CBF", "llmrec_encoder": "Provided LLM Encoder (adapted)",
}
REQUIRED = tuple(LABELS)
styles = getSampleStyleSheet()
for name, font, size, leading, color, after in [
    ("Body9", "Helvetica", 9.7, 13.1, NAVY, 7),
    ("Small9", "Helvetica", 8.2, 10.5, GRAY, 5),
    ("Cell9", "Helvetica", 8.15, 10.4, NAVY, 0),
    ("Head9", "Helvetica-Bold", 12.5, 16, TEAL, 7),
    ("Title9", "Helvetica-Bold", 21, 24, NAVY, 10),
]:
    styles.add(ParagraphStyle(name=name, fontName=font, fontSize=size, leading=leading,
                              textColor=color, spaceAfter=after,
                              spaceBefore=6 if name == "Head9" else 0))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def e(value):
    return escape(str(value))


def para(text, style="Body9"):
    return Paragraph(text, styles[style])


def table(rows, widths):
    obj = Table([[para(e(cell), "Cell9") for cell in row] for row in rows],
                colWidths=widths, hAlign="LEFT", repeatRows=1)
    obj.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("BACKGROUND", (0, 0), (-1, 0), PALE),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, TEAL),
        ("LINEBELOW", (0, -1), (-1, -1), 0.5, colors.HexColor("#B8C9D1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F9FA")]),
    ]))
    return obj


def fmt(value, decimals=4):
    return "not measured" if value is None else f"{float(value):.{decimals}f}"


def signed(value):
    return "not measured" if value is None else f"{float(value):+.4f}"


def seconds(value):
    return "n/a" if value is None else f"{float(value):.1f}"


def actual_hardware():
    if platform.system() == "Darwin":
        try:
            chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True, stderr=subprocess.DEVNULL).strip()
            memory = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True, stderr=subprocess.DEVNULL)) / (1024 ** 3)
            return f"{chip}, {memory:g} GiB unified memory"
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return platform.platform()


def generation_records(path, instructor=False):
    if not path.is_file():
        return {}
    unique = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                key = row.get("cache_key") if instructor else row.get("user_id")
                if key:
                    unique[key] = row
    return unique


def token_totals(records, instructor=False):
    values = [row.get("response", {}) if instructor else row for row in records.values()
              if row.get("status") != "infrastructure_fallback"]
    if not values or any(not isinstance(row.get("input_tokens"), int) or
                         not isinstance(row.get("output_tokens"), int) for row in values):
        return None, None
    return sum(row["input_tokens"] for row in values), sum(row["output_tokens"] for row in values)


def confirmed_control(args, errors):
    """Match the authentic student's limited answer to the actual saved control."""
    if not args.student_confirmation.is_file():
        return False
    proof = read_json(args.student_confirmation)
    if proof.get("status") != "COMPLETED_FOR_U30_ORIGINAL_TEXT_CBF_ONLY":
        return False
    case = errors.get("first_nonempty_4plus_in_frozen_order") or {}
    scope = proof.get("verified_scope", {})
    if (case.get("user_alias") != "U30" or scope.get("method") != "original_text_cbf"
            or not proof.get("exact_user_answer")):
        raise ValueError("Student evidence does not match the fixed U30 control calculation")
    truth, ranking = set(case["relevant_ids"]), case["top10"]["original_text_cbf"]
    hits = [r for r, item in enumerate(ranking, 1) if item in truth]
    dcg = math.fsum(1/math.log2(r+1) for r in hits)
    idcg = math.fsum(1/math.log2(r+1) for r in range(1, min(10, len(truth))+1))
    if (set(scope["future_truth_unique_assets"]) != truth or scope["relevant_recommendation_ranks"] != hits
            or abs(scope["dcg_at_10"] - dcg) > 1e-10
            or abs(scope["idcg_at_10_rounded"] - round(idcg, 4)) > 1e-10
            or abs(scope["ndcg_at_10_rounded"] - round(dcg/idcg, 4)) > 1e-10):
        raise ValueError("Student evidence differs from the saved ranking/labels")
    return True


def phase_attempts(summary, condition):
    """Sum distinct nonoverlapping process receipts, without adding nested gen time."""
    found, seen = [], set()
    for key, receipt in summary.get("runtime_receipts", {}).items():
        selected = ((key == "instructor_encoder" or key.startswith("resilient_instructor_encoder_"))
                    if condition == "instructor" else
                    (key == condition + "_inference" or key.startswith(condition + "_chunk_")
                     or key.startswith("resilient_" + condition + "_")))
        if not selected:
            continue
        start, end = receipt.get("started_at_utc"), receipt.get("ended_at_utc")
        duration = receipt.get("whole_process_seconds")
        if not start or not end or not isinstance(duration, (int, float)):
            raise ValueError("Model receipt lacks measured timing: " + key)
        identity = (start, end, json.dumps(receipt.get("command"), sort_keys=True))
        if identity in seen:
            continue
        seen.add(identity)
        found.append((datetime.fromisoformat(start), datetime.fromisoformat(end), key, receipt))
    found.sort(key=lambda value: value[0])
    for previous, current in zip(found, found[1:]):
        if (previous[1] - current[0]).total_seconds() > 0.05:
            raise ValueError("Overlapping subprocess scopes: " + previous[2] + ", " + current[2])
    return {"receipts": [value[3] for value in found], "count": len(found),
            "seconds": math.fsum(value[3]["whole_process_seconds"] for value in found) if found else None,
            "failed": [value[3] for value in found if value[3].get("exit_code") not in (0, 75, 76)],
            "deadline_stops": [value[3] for value in found if value[3].get("exit_code") == 76]}


def saved_generation_cost(summary, condition):
    audit = ((summary.get("instructor_audit") or {}) if condition == "instructor" else
             summary.get("weight_diagnostics", {}).get(condition, {}))
    totals = audit.get("token_totals_across_unique_saved_requests") or summary.get("partial_execution", {}).get(condition, {}).get("token_totals_across_unique_saved_requests", {})
    calls = (audit.get("unique_prompts") or totals.get("unique_saved_requests")) if condition == "instructor" else totals.get("unique_saved_requests")
    return calls, totals.get("sum_recorded_generation_seconds"), totals.get("input_tokens"), totals.get("output_tokens")


def load_state(args):
    summary = read_json(args.analysis_dir / "summary.json")
    errors = read_json(args.analysis_dir / "error_analysis.json")
    metrics, groups = summary["metrics"], summary["groups"]
    missing = [method for method in REQUIRED if method not in metrics]
    complete = bool(summary.get("complete_comparison")) and not missing and not summary.get("missing_runs")
    if not complete and not args.allow_partial:
        raise ValueError("Final report requires complete audited comparisons; pending: " +
                         ", ".join(summary.get("missing_runs", []) + missing))
    manifests = {}
    for condition in ("attributes", "no_attributes"):
        manifest = summary.get("weight_diagnostics", {}).get(condition, {}).get("manifest")
        if manifest is None:
            path = args.outputs_dir / f"{condition}_inference/manifest.json"
            manifest = read_json(path) if path.is_file() else None
        if manifest is not None:
            if not manifest.get("completed") or manifest.get("protocol_hash") != summary["protocol_hash"]:
                raise ValueError(f"Incomplete or mismatched {condition} inference manifest")
            manifests[condition] = manifest
    teacher = summary.get("instructor_manifest")
    if teacher is not None and (not teacher.get("completed") or teacher.get("protocol_hash") != summary["protocol_hash"]):
        raise ValueError("Incomplete or mismatched instructor manifest")
    if complete and (len(manifests) != 2 or teacher is None):
        raise ValueError("Complete report requires both history manifests and instructor manifest")
    for method, by_group in metrics.items():
        for group in ("all", "nonempty", "history_4plus", "history_4plus_nonempty"):
            if by_group[group]["users"] != groups[group]:
                raise ValueError(f"Metric denominator mismatch: {method}:{group}")
    return summary, errors, manifests, teacher, complete


def metric(summary, method, group="all"):
    return summary["metrics"].get(method, {}).get(group, {}).get("ndcg_at_10")


def paired(summary, left, right, group="all"):
    return summary.get("paired", {}).get(f"{left}_minus_{right}", {}).get(group)


def outcome_paragraph(summary):
    available = summary["metrics"]
    best = max(available, key=lambda method: metric(summary, method))
    text = f"The highest observed fallback-inclusive all-user mean is {fmt(metric(summary, best))} for {e(LABELS.get(best, best))}. "
    if "history_attributes" in available:
        main = paired(summary, "history_attributes", "cbf")
        sub = paired(summary, "history_attributes", "cbf", "history_4plus")
        text += (f"History reweighting with attributes differs from count-CBF by {signed(main['mean_delta'])} "
                 f"overall and {signed(sub['mean_delta'])} in the historical 4+ subgroup. ")
    if "history_attributes" in available and "history_no_attributes" in available:
        ablation = paired(summary, "history_attributes", "history_no_attributes")
        text += f"Showing attribute values rather than hiding them changes the all-user mean by {signed(ablation['mean_delta'])}. "
    if "llmrec_encoder" in available:
        teacher = paired(summary, "llmrec_encoder", "original_text_cbf")
        text += f"The provided Encoder adaptation differs from its matched original-text control by {signed(teacher['mean_delta'])}."
    return text


def case_paragraph(case, title, generation_by_user):
    uid, name = case["user_id"], case["user_alias"]
    score = case["ndcg"]
    text = (f"<b>{e(title)}: {e(name)}.</b> This user has {case['history_assets']} historical assets "
            f"and {len(case['relevant_ids'])} distinct future labels. "
            f"History-LLM with declared fallback has nDCG {fmt(score.get('history_attributes'))}; count-CBF is {fmt(score.get('cbf'))}. ")
    diagnostic = case.get("weight_diagnostics", {}).get("attributes", {})
    row = generation_by_user.get(uid)
    if row:
        raw = row.get("raw_output")
        if row.get("status") == "infrastructure_fallback":
            text += ("The request was attempted but its process was killed before a response was captured. "
                     "The evidenced infrastructure fallback restores count weights and the exact CBF ranking. "
                     "Raw text, tokens and request generation time are unavailable, not zero. ")
        elif row.get("status") == "fallback":
            text += (f"The raw output failed validation ({e(str(row.get('error', 'invalid output'))[:180])}); "
                     "the saved recommendation therefore uses count weights. ")
            try:
                returned = json.loads(raw)
            except (TypeError, ValueError):
                returned = None
            if isinstance(returned, dict):
                expected = set(row["descriptor"]["labels"])
                missing = expected - set(returned)
                if missing:
                    text += (f"It returned {len(set(returned) & expected)} of {len(expected)} required keys, "
                             f"omitting {len(missing)}; recorded output length was {row.get('output_tokens')} "
                             "tokens against the 512-token budget. ")
        else:
            counts = {item["id"]: item["buy_count"] for item in case["past_only_history"]}
            labels = row["descriptor"]["labels"]
            raw_weights = row.get("parsed_weights") or {}
            differences = [(key, counts[asset], raw_weights.get(key)) for key, asset in labels.items()
                           if raw_weights.get(key) != counts[asset]]
            shown = differences[:3] or [(key, counts[asset], raw_weights.get(key))
                                       for key, asset in list(labels.items())[:3]]
            text += "Saved count-to-output examples are " + "; ".join(
                f"{e(key)}: {e(count)} to {e(weight)}" for key, count, weight in shown) + ". "
            if diagnostic.get("proportional_to_counts"):
                text += "Normalized weights are proportional to counts, so the normalized profile carries no new direction. "
            elif diagnostic.get("top10_changed_vs_cbf") is False:
                text += "Relative weights changed, but this did not change the saved Top-10. "
            else:
                text += "Relative weights and the saved Top-10 changed; the observed score records their net effect on these labels. "
        if isinstance(raw, str):
            text += f"Raw response excerpt: {e(raw[:105])}{'...' if len(raw) > 105 else ''}. "
    relevant = case["relevant_ids"]
    if relevant:
        ranking = case["top10"].get("history_attributes", [])
        found = [(item, ranking.index(item) + 1 if item in ranking else None) for item in relevant]
        text += "Selected future-label ranks: " + "; ".join(
            f"{e(item)} at {rank}" if rank else f"{e(item)} absent from Top-10" for item, rank in found[:3]) + "."
    return text


def build_story(args, summary, errors, manifests, teacher, complete):
    g, metrics = summary["groups"], summary["metrics"]
    n, ne, sub, subne = g["all"], g["nonempty"], g["history_4plus"], g["history_4plus_nonempty"]
    source = read_json(args.release_metadata) if args.release_metadata.is_file() else {}
    commit = source.get("commit", "unavailable - source metadata must be supplied")
    date = datetime.now(ZoneInfo("Europe/Moscow")).strftime("%d %B %Y")
    student_done = confirmed_control(args, errors)
    student_scope = ("U30 control calculation confirmed; LLM checks are agent-performed" if student_done
                     else "Student personal verification PENDING")
    status = ("Completed development comparisons" if complete else "Partial development comparisons") + "; " + student_scope
    s = [para("Do Asset Attributes Help<br/>LLM History Reweighting?", "Title9"),
         para(f"Maria Kodzaeva | Sparse Signals | Homework 3, Session 3<br/>{e(date)}", "Small9"),
         para('Repository: <link href="https://github.com/zkranina-sys/sparse-signals-far-trans" color="#087F8C">github.com/zkranina-sys/sparse-signals-far-trans</link><br/>'
              f"Local source commit: {e(commit)}<br/>{e(status)}. The local source snapshot is not a new public repository upload.", "Small9"),
         para("Abstract", "Head9")]
    if complete:
        abstract = ("This study tests whether a frozen local LLM adds useful asset information when it reweights an investor's past purchases for content-based recommendation. "
                    f"On a fixed {n}-user FAR-Trans development cohort, we compare two history prompts with recorded count fallbacks, four classical baselines, simple controls, and the provided Encoder with its matched text control. "
                    f"History reweighting with attributes reaches all-user nDCG@10 of {fmt(metric(summary, 'history_attributes'))}, versus {fmt(metric(summary, 'cbf'))} for count-CBF and {fmt(metric(summary, 'history_no_attributes'))} when attribute values are hidden. "
                    "The evidence describes this development setting and its recorded failures, without establishing profitability or general superiority.")
    else:
        abstract = (f"This deadline report presents completed components of a fixed {n}-user FAR-Trans development study of LLM history reweighting. "
                    f"It retains four classical baselines, simple controls and {len(metrics)} actual completed method results. ")
        if "history_attributes" in metrics:
            abstract += (f"History reweighting with declared fallbacks reaches all-user nDCG@10 of "
                         f"{fmt(metric(summary, 'history_attributes'))}, versus {fmt(metric(summary, 'cbf'))} for count-CBF")
            if "history_no_attributes" in metrics:
                abstract += f" and {fmt(metric(summary, 'history_no_attributes'))} when attribute values are hidden"
            abstract += ". "
        absent = {"attributes": "main history condition", "no_attributes": "attribute-hidden ablation",
                  "instructor": "provided Encoder comparison"}
        missing_text = ", ".join(absent.get(key, key) for key in summary.get("missing_runs", []))
        verb = "are" if len(summary.get("missing_runs", [])) > 1 else "is"
        abstract += f"The {e(missing_text or 'remaining required comparison')} {verb} incomplete; no missing performance is estimated. "
        abstract += "The evidence is descriptive, with student verification limited to one control calculation."
    s += [para(abstract), para("1. Introduction", "Head9"),
          para("Purchase counts summarize observed trading frequency, but do not establish which past assets matter most for the next purchase. We ask whether replacing only the relative weights in an unchanged categorical CBF profile adds useful signal, and whether supplied asset characteristics contribute to that change. The LLM serves as an <b>Encoder</b>: it changes profile weights before cosine scoring, without reranking candidates or training model parameters."),
          para("For example, a history may contain several stock purchases from different sectors. The control weights each historical asset by its recorded Buy count. The LLM receives those same counts and categorical facts, returns nonnegative weights, and the same scorer builds the Top-10. Hiding only the attribute values tests their contribution to this generator. Uniform and square-root count weights test whether a simple non-LLM change is sufficient."),
          para("Repeat purchases are allowed in this teaching adaptation. Recency is therefore an essential comparator, and its purchase-prediction scores cannot be transferred to the original FAR-Trans paper's different task [1]. The contribution is a controlled information ablation with saved genuine model responses, matched controls and descriptive failure analysis, rather than a claim that an LLM understands financial preferences."),
          para("2. Related Work", "Head9"),
          para("LLM-Rec [2] uses prompted item-description enrichment; the provided teaching adaptation combines original and generated TF-IDF views for history-based CBF [5]. KAR [3] augments preference and item knowledge with learned adaptation, while Recformer [4] learns sequential language representations. Our weight-only method trains none of these components. We retain the relevant provided Encoder comparison and its own original-text control rather than importing published scores or describing this study as a full paper reproduction."),
          PageBreak()]

    first = manifests.get("attributes") or manifests.get("no_attributes") or {}
    hardware = args.hardware or actual_hardware()
    dep = ", ".join(f"{name} {first[key]}" for name, key in [("Python", "python"), ("PyTorch", "torch"), ("Transformers", "transformers")] if key in first)
    if not dep:
        dep = "dependency versions retained in the run manifests"
    s += [para("3. Method and Frozen Development Protocol", "Head9"),
          para(f"The unchanged starter selects the first {n} warm users after ordering customer IDs by SHA-256 of '42:' plus ID. Selection uses past records and as-of-known profiles, without filtering on future purchases or scores. The cutoff is {e(summary['cutoff'])}; future labels end on {e(summary['end_exclusive'])}, exclusive. The eligible universe contains {summary['eligible_assets']} assets with pre-cutoff metadata and positive historical close-price availability. Reconstructed initial positions (negative transaction IDs) and exact duplicate rows are excluded; repetitions of distinct Buy records still count."),
          para(f"Every method uses the same users, eligibility, labels, repeat policy and binary nDCG@10. The primary macro mean includes {n-ne} empty-truth users as zero; the separate nonempty mean uses {ne}. The predeclared intervention subgroup has {sub} users with at least four distinct historical assets, {subne} with future labels. Outside this subgroup the history-weight methods restore counts. The prior teaching100 are included, so these are development results, not an untouched holdout or official final benchmark."),
          para("<b>History-weight main condition and ablation.</b> Complete Buy histories use temporary H01... keys and the five CBF fields: asset category, subcategory, sector, industry and market. Names, tickers, ISINs, customer IDs, profiles, candidates and future events are absent from model prompts. The main condition supplies counts and attributes. The ablation replaces attribute values with 'unknown' while preserving instructions, keys, order, counts and downstream attributes. It changes information and input length; it does not isolate semantics from token length."),
          para("<b>Scoring.</b> Each asset is a unit-normalized binary vector of categorical tokens. The user profile is the normalized sum of historical vectors multiplied by their weights; cosine similarity ranks the full eligible universe, with deterministic ISIN ties. Common positive scaling of all weights leaves the normalized profile unchanged. Candidate-count50 remains a starter setting and does not truncate either Encoder's scoring universe."),
          para("<b>Validation.</b> The model must return every history key exactly once, with finite nonnegative numeric weights and positive total. Invalid outputs restore counts, retain the user and are logged. Semantic-invalid outputs and infrastructure failures are counted separately. After actual killed processes, a documented post-hoc amendment permits journal-backed count fallback only for the failed pending request; the rule is applied independently in each prompt condition. Complete genuine cache entries are reused, all users remain, and absent raw output/tokens/timing stay unavailable. Valid JSON, changed weights and improved ranking remain separate outcomes."),
          para("<b>Post-hoc runtime policy.</b> After genuine process kills, the amendment declared on 27 November at 13:44 UTC, before any aggregate LLM scores were observed, retained original MPS generation and introduced evidenced per-request count fallback. Process chunks cap new calls and preserve exact caches; the original model, prompts, decoding, users and scorer remain fixed. This evaluates the LLM with explicit fallback, not successful LLM output for every user. The failed query-chunk diagnostic is not the primary backend.", "Small9"),
          para("<b>Provided Encoder and matched control.</b> The supplied TF-IDF, separate-view normalization and history scoring functions are imported unchanged [5]. Original-text CBF and the generated-view method use the same five-attribute documents with names removed from both. The LLM paraphrases supplied facts; normalized original/generated TF-IDF vectors are concatenated for count-weighted history CBF. Empty or over-40-word outputs fall back to original text. Length validation does not establish factual accuracy. Asset-level text fallback does not guarantee an affected user's whole ranking equals original-text CBF, because generated-corpus IDF and other assets may differ. The backend and name masking are disclosed adaptations."),
          para("Execution and reproducibility", "Head9"),
          para(f"Model: Qwen/Qwen2.5-3B-Instruct [6], revision aa8e72537993ba99e69dfaafa59ed015b17504d1; local files only, trust_remote_code=False, seed42, greedy decoding, MPS float16. Weight generation has a 512-token output budget and 32,768-token context limit; paraphrases use 160 and 8,192. No training or external service is used. Device: {e(hardware)}. Measured-run software: {e(dep)}.", "Small9"),
          para(f"Raw CSV/model snapshot hashes, prompts, settings, responses, predictions and per-user scores are retained. An independent agent audit rebuilds labels and DCG from raw CSVs, checks raw-response mappings/fallbacks and verifies that classical outputs agree across runs. Protocol hash prefix: {e(summary['protocol_hash'][:16])}; full hashes remain in files. The old100-user saved-response replay exactly matched 5,000 rankings and 500 per-user metrics, a reproduction check kept separate from new inference.", "Small9"),
          PageBreak()]

    s += [para("4. Experiments and Paired Development Results", "Head9"),
          para(f"Table 1. Binary nDCG@10, to four decimals. All methods retain {n} users. NE means nonempty future truth ({ne} users); 4+ uses {sub} historical users and NE4+ uses {subne}. LLM rows include declared fallbacks; infrastructure failures are not counted as successful model outputs. Missing comparisons, if any, are labelled rather than scored as zero.", "Small9")]
    rows = [["Method", f"All {n}", f"NE {ne}", f"4+ {sub}", f"NE4+ {subne}"]]
    for method, label in LABELS.items():
        rows.append([label if method in metrics else label + " (not completed)",
                     *[fmt(metric(summary, method, group)) if method in metrics else "-"
                       for group in ("all", "nonempty", "history_4plus", "history_4plus_nonempty")]])
    s += [table(rows, [WIDTH-260, 65, 65, 65, 65]), Spacer(1, 7), para(outcome_paragraph(summary)),
          para("Table 2. Paired mean differences (left minus right); all denominators and empty-truth zeros are retained. These are descriptive contrasts, without a significance or causal claim.", "Small9")]
    pairs = [("history_attributes", "cbf", "History attrs - count-CBF"),
             ("history_attributes", "history_no_attributes", "History attrs - attrs hidden"),
             ("history_no_attributes", "cbf", "History hidden - count-CBF"),
             ("llmrec_encoder", "original_text_cbf", "Provided Encoder - text control")]
    rows = [["Paired contrast", "All", "NE", "4+", "NE4+"]]
    for left, right, label in pairs:
        rows.append([label, *[signed(paired(summary, left, right, group)["mean_delta"]) if paired(summary, left, right, group) else "-"
                              for group in ("all", "nonempty", "history_4plus", "history_4plus_nonempty")]])
    s += [table(rows, [WIDTH-260, 65, 65, 65, 65]), Spacer(1, 7)]
    main_pair = paired(summary, "history_attributes", "cbf", "history_4plus")
    ablation_pair = paired(summary, "history_attributes", "history_no_attributes", "history_4plus")
    if main_pair:
        s.append(para(f"Within 4+, attributes-history versus count-CBF has {main_pair['wins']} wins, {main_pair['ties']} ties and {main_pair['losses']} losses in nDCG, with {main_pair['top10_order_changes']} changed Top-10 lists and {main_pair['top10_membership_changes']} changed memberships. " +
                      (f"Against attributes hidden, it has {ablation_pair['wins']}/{ablation_pair['ties']}/{ablation_pair['losses']} wins/ties/losses. " if ablation_pair else "") +
                      "Full paired contrasts against all four classical baselines and simple weight controls are saved in the analysis."))
    valid_group = "both_weight_conditions_valid_4plus"
    diagnostic = paired(summary, "history_attributes", "history_no_attributes", valid_group)
    if diagnostic:
        diagnostic_ne = paired(summary, "history_attributes", "history_no_attributes", valid_group + "_nonempty") or {}
        s.append(para(f"Conditional diagnostic only: among {diagnostic['users']} 4+ users with valid captured outputs in both conditions, the attributes-minus-hidden mean is {signed(diagnostic['mean_delta'])}; among their {diagnostic_ne.get('users',0)} nonempty users it is {signed(diagnostic_ne.get('mean_delta'))}. Output-validity selection can change composition, so this does not replace the all-user estimate.", "Small9"))
    s += [para("A larger score for a particular representation does not identify why it changed. The attribute ablation tests values supplied to the weight generator, while the provided Encoder contrast tests an additional paraphrase view against its own text representation. Those two contrasts should not be treated as the same intervention.", "Small9"), PageBreak()]

    s += [para("5. Failure Analysis and Personal Hand Check", "Head9")]
    raw = generation_records(args.outputs_dir / "attributes_inference/generations.jsonl")
    if "history_attributes" in metrics:
        chosen = errors.get("largest_observed_loss")
        chosen_title = "Observed lowest paired difference"
        if chosen and chosen["ndcg"]["history_attributes"] - chosen["ndcg"]["cbf"] >= -1e-12:
            chosen = errors.get("first_invalid_fallback") or errors.get("largest_observed_gain")
            chosen_title = "Malformed-output case" if errors.get("first_invalid_fallback") else "Observed gain case"
        if chosen:
            s.append(para(case_paragraph(chosen, chosen_title, raw)))
        other = (errors.get("first_infrastructure_fallback") or errors.get("first_invalid_fallback") or errors.get("first_nonempty_valid_count_proportional") or
                 errors.get("first_nonproportional_but_unchanged_top10"))
        if other and (not chosen or other["user_id"] != chosen["user_id"]):
            s.append(para(case_paragraph(other, "Diagnostic failure or unchanged-output case", raw)))
        unchanged = errors.get("first_nonproportional_but_unchanged_top10")
        if unchanged and unchanged["user_id"] in raw:
            record = raw[unchanged["user_id"]]
            labels = record["descriptor"]["labels"]
            counts = {item["id"]: item["buy_count"] for item in unchanged["past_only_history"]}
            keys = sorted(labels)
            before = [counts[labels[key]] for key in keys]
            after = [record["parsed_weights"][key] for key in keys]
            count = summary["weight_diagnostics"]["attributes"]["counts"]["valid_nonproportional_counts_but_unchanged_top10"]
            s.append(para(f"<b>Valid no-change example: {e(unchanged['user_alias'])}.</b> Saved count weights {e(before[:6])} become {e(after[:6])}{' (first six shown)' if len(keys)>6 else ''}, yet the exact Top-10 is unchanged. This is one of {count} valid nonproportional outputs without a Top-10 change. " +
                          ("The user has empty future truth, so this illustrates ranking behavior rather than an accuracy gain. " if not unchanged["relevant_ids"] else "") +
                          "Changing relative weights need not move Top-10; this does not imply identical asset vectors.", "Small9"))
        s.append(para("Cases are selected descriptively from completed outputs, not used to choose the cohort or tune the frozen method. The recorded weights, normalization and label ranks support the stated mechanism; model intent or a general causal explanation is not inferred from a score difference.", "Small9"))
    else:
        case = errors.get("first_nonempty_4plus_cbf_miss_latest_buy_hit")
        if case:
            s.append(para(f"Descriptive non-LLM failure: {e(case['user_alias'])} has count-CBF nDCG {fmt(case['ndcg']['cbf'])} and Latest buy {fmt(case['ndcg']['latest_buy'])}. This records a miss, without attributing a cause to an unexecuted LLM."))
    teacher_case_path = args.analysis_dir / 'instructor_error_case.json'
    if teacher_case_path.exists():
        case = read_json(teacher_case_path)
        s.append(para(f"<b>Provided Encoder loss: {e(case['user_alias'])}.</b> The single relevant asset {e(case['truth'][0])} moves from rank 1 in original-text CBF to rank 2 after adding the generated view: nDCG falls from 1.0000 to 0.6309. This is the largest observed paired loss, chosen descriptively. It documents an ordering error; it does not identify the linguistic cause of the change.", 'Small9'))
    manual = errors.get("first_nonempty_4plus_in_frozen_order")
    s += [para("Personal control calculation: completed" if student_done and args.manual_method == "original_text_cbf" else "Personal calculation: PENDING", "Head9")]
    if manual:
        method = args.manual_method
        if method not in manual["top10"]:
            raise ValueError("Requested manual-check method has no actual completed ranking")
        ranking, truth = manual["top10"][method], set(manual["relevant_ids"])
        hits = [rank for rank, item in enumerate(ranking, 1) if item in truth]
        dcg = math.fsum(1/math.log2(rank+1) for rank in hits)
        idcg = math.fsum(1/math.log2(rank+1) for rank in range(1, min(10,len(truth))+1))
        score = dcg/idcg if idcg else 0.0
        s.append(para(f"{e(manual['user_alias'])} is the first nonempty 4+ user in frozen order, selected only for this descriptive check. Truth: {e(', '.join(sorted(truth)))}. Actual method: {e(LABELS.get(method,method))}. Repeated future Buy rows count once per asset in binary relevance.", "Small9"))
        rows = [["Rank", "Actual ISIN", "Hit", "Rank", "Actual ISIN", "Hit"]]
        for i in range(5):
            rows.append([i+1, ranking[i], int(ranking[i] in truth), i+6, ranking[i+5], int(ranking[i+5] in truth)])
        s += [table(rows, [33, WIDTH/2-61, 28, 33, WIDTH/2-61, 28]), Spacer(1, 6),
              para(f"Relevant ranks: {e(', '.join(map(str,hits)) or 'none')}. DCG = sum of 1/log2(r+1) at those ranks = {dcg:.12f}. IDCG uses the first min(10, {len(truth)}) ideal ranks = {idcg:.12f}. nDCG = DCG/IDCG = <b>{score:.12f}</b> ({score:.4f}).", "Small9"),
              para(("Maria personally matched the U30 control IDs, identified only rank 1 as relevant, and supplied DCG 1.0000, IDCG 1.6309 and nDCG 0.6131. She explained that two unique future-truth assets determine the ideal ranks, even though only one appears in Top-10. Her authentic reply is preserved in student_confirmation.json. This confirms only the displayed original-text CBF arithmetic and ID matching; LLM outputs, prompts and all-user metrics remain agent checks."
                    if student_done and method == "original_text_cbf" else
                    "Maria must match these IDs to the distinct truth set, recompute discounts and the ratio, and record her own explanation. This displayed method has no student confirmation; LLM-output checks remain PENDING. AI calculations do not establish student verification."))]
    else:
        s.append(para("No eligible manual case is available in this analysis. A student-performed calculation is still pending; no completion is inferred."))
    s += [PageBreak(), para("6. Execution Cost, Coverage and Discussion", "Head9")]
    runtime = summary.get("runtime_receipts", {})
    rows = [["Condition", "Saved requests", "Saved gen. (s)", "Attempt wall (s)", "Last new / hits"]]
    attempts = {}
    for condition, label in [("attributes", "History attributes"), ("no_attributes", "Attributes hidden"),
                             ("instructor", "Provided Encoder")]:
        attempts[condition] = phase_attempts(summary, condition)
        count, elapsed, _, _ = saved_generation_cost(summary, condition)
        man = (teacher or {}) if condition == "instructor" else manifests.get(condition, {})
        new_key = "new_calls" if condition == "instructor" else "calls"
        rows.append([label, count if count is not None else "n/a", seconds(elapsed),
                     seconds(attempts[condition]["seconds"]),
                     f"{man.get(new_key,'n/a')} / {man.get('cache_hits','n/a')}"])
    s += [table(rows, [WIDTH-303, 63, 79, 83, 78]), Spacer(1, 5)]
    phase = lambda key: seconds(runtime.get(key, {}).get("whole_process_seconds"))
    s.append(para("Saved generation sums count each completed exact request once, including its original cost when reused from earlier chunks or the initial 46 cached calls. Attempt wall sums distinct nonoverlapping subprocess receipts, including failed attempts and repeated load/cache work. These are nested scopes: <b>do not add them</b>. Last new/hits describes only the final successful process, not total model calls. Missing failed-request tokens/generation times remain unavailable.", "Small9"))
    failed = [(condition, row) for condition, inventory in attempts.items() for row in inventory["failed"]]
    if failed:
        details = "; ".join(f"{condition} exit {row['exit_code']}: {seconds(row['whole_process_seconds'])} s"
                            for condition, row in failed[:5])
        s.append(para(f"Measured failed subprocesses (included in attempt wall): {e(details)}. " +
                      (f"There are {len(failed)} failures in total; full receipts retain the rest. " if len(failed)>5 else "") +
                      "One controlled deadline stop (exit 76) is counted in wall time, not as an infrastructure failure. A separate query-chunk preflight exited 137 without a captured response; its elapsed cost was not recorded and no query-chunk response is used.", "Small9"))
    teacher = teacher or {}
    s.append(para(f"Separate recommendation evaluations: attributes {phase('attributes_evaluation')} s, hidden {phase('no_attributes_evaluation')} s. Four-classical whole process: {phase('dev500_baselines')} s; uniform/square-root {phase('uniform_evaluation')} / {phase('sqrt_evaluation')} s; original-text control {phase('original_text_control')} s. Teacher final-process preparation/load/features/scoring are {seconds(teacher.get('preparation_seconds'))}/{seconds(teacher.get('backend_load_seconds'))}/{seconds(teacher.get('feature_seconds'))}/{seconds(teacher.get('scoring_seconds'))} s. Teacher attempt wall includes its preparation, generation and scoring, unlike weight inference-only process wall. Monetary and energy cost were not measured.", "Small9"))
    rows = [["Weight condition", "Valid", "Invalid JSON/weights", "Infrastructure", "Changed Top-10"]]
    token_lines = []
    for condition, label in [("attributes", "Attributes"), ("no_attributes", "Attributes hidden")]:
        counts = summary.get("weight_diagnostics", {}).get(condition, {}).get("counts", {})
        rows.append([label, counts.get("valid_outputs", "n/a"), counts.get("invalid_fallbacks", "n/a"),
                     counts.get("infrastructure_fallbacks", "n/a"), counts.get("changed_top10", "n/a")])
        count, _, ti, to = saved_generation_cost(summary, condition)
        if ti is not None:
            token_lines.append(f"{label}: {ti:,}/{to:,} input/output tokens over {count} captured requests")
    s += [table(rows, [WIDTH-296, 48, 95, 83, 70]), Spacer(1, 5)]
    count, _, ti, to = saved_generation_cost(summary, "instructor")
    if ti is not None:
        token_lines.append(f"provided Encoder: {ti:,}/{to:,} over {count} exact unique prompts")
    coverage = ("; ".join(token_lines) + ". " if token_lines else "")
    coverage += (f"Weight rows use {sub} intervention users; the other {n-sub} retain counts. "
                 f"Teacher fallback: {teacher.get('invalid_asset_count','n/a')}/{teacher.get('asset_count',summary['eligible_assets'])} assets, "
                 f"{teacher.get('invalid_unique_prompt_count','n/a')} unique prompts, affecting {teacher.get('users_with_fallback_asset_in_history','n/a')} histories. "
                 "Tokens cover captured responses only; infrastructure gaps are not zero-cost generations. Teacher text-length validity does not verify facts.")
    s.append(para(coverage, "Small9"))
    if "llmrec_encoder" not in metrics:
        partial_teacher = summary.get("partial_execution", {}).get("instructor", {})
        if partial_teacher:
            s.append(para(f"<b>Provided Encoder NOT COMPLETE at cutoff:</b> {partial_teacher.get('genuine_captured_unique_responses',0)}/{partial_teacher.get('planned_unique_prompts','n/a')} unique paraphrase responses were captured, covering {partial_teacher.get('asset_documents_with_matching_captured_response',0)}/{partial_teacher.get('planned_asset_documents',summary['eligible_assets'])} asset documents; {partial_teacher.get('captured_invalid_unique_responses',0)} captured unique texts failed its length rule. This is partial execution coverage, not a scored full Encoder. Its matched original-text control is completed; the missing Encoder/control performance contrast remains unestimated.", "Small9"))
    s += [para("Discussion and individual contribution", "Head9"),
          para("These fallback-inclusive development results include previously inspected users and sparse labels; they establish neither population superiority nor profit. Attribute masking does not guarantee anonymity. The missing original package/draft/pilot files are a provenance gap, not an active execution blocker for completed runs. Any both-valid-user analysis is a conditional diagnostic and does not replace the all-user comparison.", "Small9"),
          para("Saved team notes assign Maria history-profile weights, Zlata retrieval/filling and Vladislav reranking, with shared evaluation and separate controls. No new team meeting or implemented hybrid is claimed. The next experiment should predeclare a fresh development window and test persistence, while reserving the official final set.", "Small9"),
          para("7. AI Usage Disclosure", "Head9"),
          para("Codex and helper agents implemented, ran and audited the comparisons and drafted this report; native JSONL and hashes preserve actual calls/results with an export cutoff. " +
               ("Maria personally checked the displayed U30 original-text CBF IDs, ranks and DCG/IDCG/nDCG denominator. Her exact reply is preserved. " if student_done else "Student personal verification remains PENDING. ") +
               "LLM outputs, prompts, code and all-user metrics were checked by agents, not personally by Maria. No public upload, message or submission is implied. Code, protocols, raw outputs, failure receipts and separate worksheets accompany the PDF. Lectures 7-9 [7] support the bounded comparison; news RAG remains optional.", "Small9"),
          PageBreak(), para("References", "Head9")]
    refs = [
        '[1] J. Sanz-Cruzado, N. Droukas, and R. McCreadie, "FAR-Trans: An Investment Dataset for Financial Asset Recommendation," Fin-RecSys, 2024. <link href="https://arxiv.org/abs/2407.08692">arXiv:2407.08692</link>. Data: <link href="https://doi.org/10.5525/gla.researchdata.1658">doi:10.5525/gla.researchdata.1658</link> (CC BY 4.0).',
        '[2] H. Lyu et al., "LLM-Rec: Personalized Recommendation via Prompting Large Language Models," Findings of NAACL, pp. 583-612, 2024. <link href="https://aclanthology.org/2024.findings-naacl.39/">doi:10.18653/v1/2024.findings-naacl.39</link>.',
        '[3] Y. Xi et al., "Towards Open-World Recommendation with Knowledge Augmentation from Large Language Models," arXiv:2306.10933v4, 2023. <link href="https://arxiv.org/abs/2306.10933v4">arxiv.org/abs/2306.10933v4</link>.',
        '[4] J. Li et al., "Text Is All You Need: Learning Language Representations for Sequential Recommendation," KDD, 2023. <link href="https://doi.org/10.1145/3580305.3599519">doi:10.1145/3580305.3599519</link>.',
        '[5] S. Jin, RecSys-LLMs: FAR-Trans starter, provided LLM Encoder and HW3 instructions. Pinned source commit 799e54c0493cf7e2b014152548ae5c18ee24a8f5. <link href="https://github.com/dryjins/RecSys-LLMs/tree/799e54c0493cf7e2b014152548ae5c18ee24a8f5/project">Pinned teaching source</link>.',
        '[6] Qwen Team, Qwen2.5-3B-Instruct, checkpoint and qwen-research license. Revision aa8e72537993ba99e69dfaafa59ed015b17504d1. <link href="https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/tree/aa8e72537993ba99e69dfaafa59ed015b17504d1">Pinned model</link>.',
        '[7] S. Jin, LLM4Recsys lectures 7-9, supplied course slides, 2026. Lecture 9: "Beyond Fixed Prompts: RAG, Strong Baselines, and Controlled Experiments," slides 3-7,19,24-27. Exact local source hashes and inspection notes are retained in the lecture alignment audit.',
    ]
    s += [para(ref) for ref in refs]
    s.append(para("Published method scores are not reused as this experiment's measurements. The report's source commit identifies a local reviewable snapshot, not a claim of public publication.", "Small9"))
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=HW / "analysis")
    parser.add_argument("--outputs-dir", type=Path, default=HW / "outputs")
    parser.add_argument("--release-metadata", type=Path, default=HW / "release_metadata.json")
    parser.add_argument("--student-confirmation", type=Path, default=HW / "audit/student_confirmation.json")
    parser.add_argument("--hardware", help="Verified hardware description; defaults to a local read-only device query")
    parser.add_argument("--output", type=Path, default=FINAL)
    parser.add_argument("--qa-dir", type=Path, default=HW / "qa/final_pdf")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--manual-method", choices=("original_text_cbf", "history_attributes", "cbf"), default="original_text_cbf",
                        help="Keep the previously delivered control worksheet fixed unless explicitly changed")
    parser.add_argument("--check-data", action="store_true", help="Validate input readiness without creating a PDF")
    args = parser.parse_args()
    summary, errors, manifests, teacher, complete = load_state(args)
    if args.check_data:
        print(json.dumps({"ready": True, "complete_comparison": complete,
                          "users": summary["groups"]["all"], "methods": list(summary["metrics"]),
                          "default_output": str(args.output)}, indent=2))
        return
    if args.output.name.endswith("_report_draft.pdf"):
        raise ValueError("Preserve the historical draft: choose a distinct final/partial output filename")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    student_done = confirmed_control(args, errors)
    footer = ("Development experiment - personal verification scope disclosed" if complete else
              "Partial development results - required comparisons incomplete")
    def page(canvas, doc):
        canvas.setStrokeColor(TEAL)
        canvas.setLineWidth(0.8)
        canvas.line(48, A4[1]-36, A4[0]-48, A4[1]-36)
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(GRAY)
        canvas.drawString(48, A4[1]-28, "SPARSE SIGNALS  /  HOMEWORK 9 - SESSION 3")
        canvas.drawString(48, 26, footer)
        canvas.drawRightString(A4[0]-48, 26, str(doc.page))
    doc = SimpleDocTemplate(str(args.output), pagesize=A4, rightMargin=48, leftMargin=48,
                            topMargin=52, bottomMargin=45,
                            title="Sparse Signals Homework 9 - Development Experiment",
                            author="Maria Kodzaeva; AI assistance disclosed")
    doc.build(build_story(args, summary, errors, manifests, teacher, complete),
              onFirstPage=page, onLaterPages=page)
    pdf = PdfReader(args.output)
    texts = [item.extract_text() or "" for item in pdf.pages]
    references = [i for i, text in enumerate(texts) if "\nReferences\n" in text]
    if len(references) != 1:
        raise ValueError("Cannot establish the references/body page boundary")
    main_pages = references[0]
    if main_pages > 5:
        raise ValueError(f"Main body exceeds five pages: {main_pages}; PDF is not ready for delivery")
    args.qa_dir.mkdir(parents=True, exist_ok=True)
    rendered = pdfium.PdfDocument(str(args.output))
    for i in range(len(rendered)):
        rendered[i].render(scale=1.5).to_pil().save(args.qa_dir / f"page-{i+1:02d}.png")
    (args.qa_dir / "report_extracted.txt").write_text("\n\n".join(texts), encoding="utf-8")
    check = {"pages": len(pdf.pages), "main_pages": main_pages,
             "references_pages": len(pdf.pages)-main_pages,
             "contains_pending_student_check": any("PENDING" in text for text in texts),
             "complete_comparison": complete,
             "new_llm_results_claimed": any(method in summary["metrics"] for method in
                                             ("history_attributes", "history_no_attributes", "llmrec_encoder")),
             "completed_llm_methods": [method for method in ("history_attributes", "history_no_attributes", "llmrec_encoder")
                                       if method in summary["metrics"]],
             "incomplete_runs": summary.get("missing_runs", []),
             "student_control_check_confirmed": student_done, "student_llm_check_confirmed": False,
             "protocol_hash": summary["protocol_hash"], "output": str(args.output),
             "summary_sha256": hashlib.sha256((args.analysis_dir/"summary.json").read_bytes()).hexdigest(),
             "builder_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             "visual_inspection": "PENDING - inspect the rendered final pages before delivery"}
    (args.qa_dir / "pdf_check.json").write_text(json.dumps(check, indent=2)+"\n")
    print(json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
