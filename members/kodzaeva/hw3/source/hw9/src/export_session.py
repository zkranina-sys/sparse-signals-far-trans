#!/usr/bin/env python3
"""Snapshot one authentic Codex session and its descendants, without rewriting logs.

Uses only native session JSONL files beneath the requested sessions directory.
Discovery reads their first-line session metadata only. Full log content is read
only after exact root/session/parent membership has been established. No network
request, credentials, application database, or unrelated chat content is accessed.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def metadata(path):
    with path.open("rb") as stream:
        first = stream.readline()
    row = json.loads(first)
    if row.get("type") != "session_meta" or not isinstance(row.get("payload"), dict):
        raise ValueError("First native JSONL event is not session_meta")
    p = row["payload"]
    spawn = p.get("source", {})
    if isinstance(spawn, dict):
        spawn = spawn.get("subagent", {}).get("thread_spawn", {})
    else:
        spawn = {}
    return {"id": p.get("id"), "session_id": p.get("session_id"),
            "parent_thread_id": p.get("parent_thread_id") or spawn.get("parent_thread_id"),
            "forked_from_id": p.get("forked_from_id"), "cwd": p.get("cwd"),
            "timestamp": p.get("timestamp"), "thread_source": p.get("thread_source"),
            "agent_path": p.get("agent_path") or spawn.get("agent_path"),
            "cli_version": p.get("cli_version"), "source_path": str(path)}


def discover(sessions_dir, root_id, workspace):
    headers, errors = [], []
    for path in sorted(sessions_dir.rglob("*.jsonl")):
        try:
            headers.append(metadata(path))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append({"source_path": str(path), "error": str(exc)})
    roots = [h for h in headers if h["id"] == root_id]
    if len(roots) != 1:
        raise ValueError(f"Expected exactly one native root log for {root_id}; found {len(roots)}")
    if Path(roots[0]["cwd"]).resolve() != workspace:
        raise ValueError("Root native-log cwd does not match the explicitly selected workspace")
    selected_ids = {root_id}
    while True:
        previous = set(selected_ids)
        for h in headers:
            if (h["session_id"] == root_id or h["parent_thread_id"] in selected_ids
                    or h["forked_from_id"] in selected_ids):
                selected_ids.add(h["id"])
        if selected_ids == previous:
            break
    selected = [h for h in headers if h["id"] in selected_ids]
    # Shared workspace alone is never sufficient to select a chat.
    return selected, errors, len(headers)


def snapshot(path):
    """Read an exact complete byte prefix; retry if an append was mid-event."""
    for attempt in range(6):
        with path.open("rb") as stream:
            length_at_open = os.fstat(stream.fileno()).st_size
            data = stream.read(length_at_open)
        if len(data) != length_at_open:
            raise ValueError(f"Native log shrank while reading: {path}")
        if data and data.endswith(b"\n"):
            break
        if attempt == 5:
            raise ValueError(f"Native log has an incomplete final line; no bytes exported: {path}")
        time.sleep(0.05)
    counts, timestamps = Counter(), []
    for number, line in enumerate(data.splitlines(), 1):
        try:
            event = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid native JSONL at {path}:{number}: {exc}") from exc
        if not isinstance(event, dict):
            raise ValueError(f"Native JSONL event is not an object: {path}:{number}")
        counts[str(event.get("type"))] += 1
        if isinstance(event.get("timestamp"), str):
            timestamps.append(event["timestamp"])
    return data, {"bytes": len(data), "sha256": digest(data),
                  "validated_jsonl_lines": sum(counts.values()),
                  "event_type_counts": dict(sorted(counts.items())),
                  "first_event_timestamp": timestamps[0] if timestamps else None,
                  "last_event_timestamp": timestamps[-1] if timestamps else None,
                  "snapshot_read_at_utc": datetime.now(timezone.utc).isoformat(),
                  "source_size_at_open": length_at_open,
                  "source_size_after_read": path.stat().st_size,
                  "lossless_complete_byte_prefix": True}


def context_provenance(workspace):
    recovered = [
        "source/instructions/homework3.md", "instructions/homework8.md",
        "instructions/hw7_study_plan.md", "instructions/hw7_report_text.md",
        "instructions/teammates_source.txt", "instructions/report_guidelines.txt",
        "evidence/team_sources.txt", "evidence/source_provenance.json", "README.txt",
        "instructor_repo/project/far-trans-llm/encoder.py",
        "instructor_repo/project/far-trans-llm/data_adapter.py",
        "instructor_repo/project/far-trans-llm/runtime.py",
        "hw9/protocol_frozen.json", "hw9/audit/missing_package_search.json",
        "hw9/audit/missing_package_search.md", "hw9/audit/prior_results_audit.md",
        "hw9/audit/reproduction.json", "hw9/audit/reproduction.md",
        "hw9/audit/instructor_adapter.md",
        "hw9/audit/lectures_7_9_alignment.md",
        "hw9/audit/lecture_extracts/source_manifest.json",
        "hw9/audit/student_confirmation.json",
        "hw9/audit/resource_continuation.json", "hw9/resume_experiment.py",
        "hw9/src/resource_chunk.py",
        "hw9/audit/resilient_runtime_amendment.json", "hw9/audit/infrastructure_failures.jsonl",
        "hw9/audit/execution_deadline.json",
    ]
    result = []
    for relative in recovered:
        path = workspace / relative
        if path.is_file():
            data = path.read_bytes()
            result.append({"path": relative, "bytes": len(data), "sha256": digest(data),
                           "role": "actual local context or current work evidence"})
        else:
            result.append({"path": relative, "status": "not present at export cutoff"})
    return {"actual_local_sources": result,
            "recovered_downloaded_instruction": {
                "path": "/Users/laptop/Downloads/Авито магистратура/5-6 мл/_homework9.md",
                "bytes": 3824,
                "sha256": "c6d9fa3cfc78e93088a400a0dc11c9186d4a22a5c47453d6b72bfd02390e4803",
                "verified_before_export": "Byte-identical to source/instructions/homework3.md; "
                                          "the copied workspace instruction is included verbatim."},
            "missing_requested_hw9_inputs": ["hw9_working_package.zip",
                                             "HW9 report_draft.md",
                                             "pilot_weight_diagnostics.csv"],
            "missing_input_scope": "Not recovered by recorded local search; iCloud enumeration denied. "
                                   "An older Session 1 report_draft.md is not the requested HW9 draft.",
            "plan_status": "HW9 protocol reconstructed from available sources; exact agreement "
                           "with the unavailable original package is not claimed.",
            "current_student_personal_verification": (
                "The exact user-supplied U30 original_text_cbf ID/DCG/IDCG/nDCG answer is preserved in "
                "hw9/audit/student_confirmation.json. No student LLM/prompt/all-user check is claimed."
                if (workspace / "hw9/audit/student_confirmation.json").is_file() else
                "No new HW9 student check established by export.")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-id", required=True)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--sessions-dir", type=Path,
                        default=Path.home() / ".codex" / "sessions")
    parser.add_argument("--output", type=Path,
                        default=Path("hw9/submission/Maria_Kodzaeva_homework9_ai_session.zip"))
    parser.add_argument("--include", type=Path, action="append", default=[],
                        help="Optional additional workspace artifact; copied verbatim")
    parser.add_argument("--inspect", action="store_true",
                        help="Inspect root/descendant metadata without exporting logs")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    selected, header_errors, header_count = discover(args.sessions_dir.resolve(), args.root_id, workspace)
    if args.inspect:
        print(json.dumps({"root_id": args.root_id, "selected": selected,
                          "metadata_headers_inspected": header_count,
                          "header_errors": header_errors}, ensure_ascii=False, indent=2))
        return
    output = args.output.resolve()
    output.relative_to(workspace)
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite a session snapshot: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    started = datetime.now(timezone.utc).isoformat()
    payloads, records = {}, []
    for header in selected:
        path = Path(header["source_path"])
        data, validation = snapshot(path)
        archive_name = "native/" + path.name
        if archive_name in payloads:
            raise ValueError("Duplicate native archive member name")
        payloads[archive_name] = data
        records.append(dict(header, archive_path=archive_name, **validation))
    artifact_paths = [Path(__file__).resolve(), workspace / "hw9/protocol_frozen.json",
                      workspace / "hw9/audit/missing_package_search.json",
                      workspace / "hw9/audit/missing_package_search.md",
                      workspace / "hw9/audit/prior_results_audit.md",
                      workspace / "hw9/audit/lectures_7_9_alignment.md",
                      workspace / "hw9/audit/lecture_extracts/source_manifest.json",
                      workspace / "source/instructions/homework3.md",
                      workspace / "source/starter.py",
                      workspace / "src/history_encoder.py",
                      workspace / "instructor_repo/project/far-trans-llm/encoder.py",
                      workspace / "instructor_repo/project/far-trans-llm/data_adapter.py",
                      workspace / "instructor_repo/project/far-trans-llm/runtime.py",
                      workspace / "hw9/run_experiment.py"]
    artifact_paths += sorted((workspace / "hw9/src").glob("*.py"))
    artifact_paths += sorted((workspace / "hw9/source_versions").glob("*.py"))
    artifact_paths += sorted((workspace / "hw9").glob("*.py")) + args.include
    if (workspace / "hw9/audit/student_confirmation.json").is_file():
        artifact_paths.append(workspace / "hw9/audit/student_confirmation.json")
    for relative in ("hw9/resume_experiment.py", "hw9/audit/resource_continuation.json",
                     "hw9/audit/resilient_runtime_amendment.json", "hw9/audit/infrastructure_failures.jsonl"):
        if (workspace / relative).is_file():
            artifact_paths.append(workspace / relative)
    if (workspace / "hw9/audit/execution_deadline.json").is_file():
        artifact_paths.append(workspace / "hw9/audit/execution_deadline.json")
    artifacts = []
    for path in artifact_paths:
        path = path.resolve()
        relative = path.relative_to(workspace)
        if not path.is_file():
            raise FileNotFoundError(f"Requested export artifact is unavailable: {path}")
        member = "artifacts/" + relative.as_posix()
        if member in payloads:
            continue
        data = path.read_bytes()
        payloads[member] = data
        artifacts.append({"path": relative.as_posix(), "archive_path": member,
                          "bytes": len(data), "sha256": digest(data)})
    manifest = {"format": "codex-native-jsonl-snapshot-zip-v1",
                "root_id": args.root_id, "workspace": str(workspace),
                "snapshot_started_at_utc": started,
                "snapshot_manifest_created_at_utc": datetime.now(timezone.utc).isoformat(),
                "cutoff": "Each native file is copied as an exact complete byte prefix at its "
                          "recorded read time. Later events, including export completion, its "
                          "validation result, and the assistant's final reply, are outside this snapshot.",
                "native_logs_rewritten": False,
                "native_selection_rule": "Exact selected root id; same session_id or recursively "
                                         "linked parent_thread_id/forked_from_id. Cwd alone never selects a log.",
                "discovery": {"metadata_headers_inspected": header_count,
                              "unreadable_header_count": len(header_errors),
                              "unreadable_headers": header_errors},
                "native_logs": records, "workspace_artifacts": artifacts,
                "context_provenance": context_provenance(workspace),
                "limitations": ["Snapshot byte verification alone does not establish experimental completion or personal student work; see the specific evidence and scope in context_provenance.",
                                "Imported ChatGPT context is preserved as received in the native root log; "
                                "no unavailable original conversation history is reconstructed.",
                                "The ZIP is a private local deliverable; no public upload performed."]}
    payloads["manifest.json"] = encoded(manifest)
    payloads["README.txt"] = (
        "Maria Kodzaeva - Homework 9 / Session 3 AI-session snapshot\n\n"
        "native/*.jsonl are authentic, byte-for-byte native Codex JSONL snapshots.\n"
        "manifest.json records exact provenance, root/descendant relationships,\n"
        "timestamps, byte sizes, validated line counts, and SHA-256 hashes.\n"
        "No native event, code argument, tool call or tool result was summarized\n"
        "or rewritten. Artifacts are supplementary verbatim workspace copies.\n"
        "Files remain JSONL: after ZIP extraction, inspect them directly or use\n"
        "any JSONL reader. The ZIP does not claim to be a tool-native ZIP format.\n\n"
        "Cutoff: each file ends at its recorded read time. Events after export\n"
        "starts can fall outside the snapshot, including the final assistant reply.\n"
        "This unavoidable self-export cutoff is explicit rather than fabricated.\n"
        "Student-check scope and experiment status require their specific supporting evidence.\n"
    ).encode("utf-8")
    try:
        with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for name, data in payloads.items():
                archive.writestr(name, data)
        with zipfile.ZipFile(output) as archive:
            if archive.testzip() is not None:
                raise ValueError("ZIP CRC check failed")
            for name, data in payloads.items():
                if archive.read(name) != data:
                    raise ValueError(f"ZIP round-trip byte mismatch: {name}")
        receipt = {"status": "passed", "output": str(output),
                   "zip_bytes": output.stat().st_size,
                   "zip_sha256": digest(output.read_bytes()),
                   "native_log_count": len(records),
                   "native_jsonl_lines": sum(r["validated_jsonl_lines"] for r in records),
                   "all_native_jsonl_lines_validated": True,
                   "all_zip_members_byte_identical_to_snapshots": True,
                   "snapshot_started_at_utc": started,
                   "validated_at_utc": datetime.now(timezone.utc).isoformat(),
                   "cutoff_note": manifest["cutoff"]}
        receipt_path = output.with_suffix(".receipt.json")
        receipt_path.write_bytes(encoded(receipt))
        print(json.dumps(receipt, indent=2))
    except Exception:
        # Preserve any failed archive for evidence; never delete or pretend success.
        raise


if __name__ == "__main__":
    main()
