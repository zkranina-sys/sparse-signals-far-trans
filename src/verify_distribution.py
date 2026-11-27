#!/usr/bin/env python3
"""Verify the actual final ZIP, then replay and decode its extracted contents.

Python standard library only. This never exports sessions, rebuilds a PDF,
downloads weights, or calls a model. Run only after final packaging is complete.
"""
from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import stat
import subprocess
import sys
import time
import zipfile


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def command_result(command, cwd):
    env = dict(os.environ)
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)
    env.update(PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1')
    started = time.perf_counter()
    result = subprocess.run(command, cwd=cwd, env=env, text=True,
                            capture_output=True, check=False)
    return {'command': command, 'cwd': str(cwd), 'exit_code': result.returncode,
            'seconds': time.perf_counter() - started,
            'stdout': result.stdout, 'stderr': result.stderr}


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--version', default='v2')
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--receipt', type=Path)
    parser.add_argument('--expected-pdf', type=Path)
    args = parser.parse_args()
    require(bool(re.fullmatch(r'[A-Za-z0-9_-]+', args.version)), 'Invalid artifact version')
    suffix = '_' + args.version
    args.archive = args.archive.expanduser().resolve()
    args.work_dir = args.work_dir.expanduser().resolve()
    args.receipt = (args.receipt or root / ('evidence/final_distribution_verification' + suffix + '.json')).expanduser().resolve()
    args.expected_pdf = (args.expected_pdf or root / ('output/pdf/Maria_Kodzaeva_homework8_report' + suffix + '.pdf')).expanduser().resolve()
    require(not args.receipt.exists(), 'Refusing to overwrite an existing final-verification receipt')
    require(not args.work_dir.exists(), 'Choose a fresh extraction/replay work directory')
    started = time.perf_counter()
    record = {'verification_kind': 'AI-agent verification of the final distributed ZIP',
              'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'entrypoint_command': [sys.executable, *sys.argv],
              'entrypoint_sha256': digest(Path(__file__)),
              'archive': str(args.archive), 'version': args.version,
              'no_model_calls': True, 'network_used': False,
              'python_site_packages_disabled_for_replay_and_decode': True,
              'checks': {}}
    try:
        require(sys.version_info >= (3, 10), 'Python 3.10 or newer is required')
        record['archive_sha256'] = digest(args.archive)
        record['archive_bytes'] = args.archive.stat().st_size
        args.work_dir.mkdir(parents=True)
        extraction = args.work_dir / 'extracted'
        extraction.mkdir()
        with zipfile.ZipFile(args.archive) as archive:
            names = archive.namelist()
            require(len(names) == len(set(names)), 'ZIP has duplicate member names')
            for info in archive.infolist():
                path = Path(info.filename)
                require(not path.is_absolute() and '..' not in path.parts,
                        'ZIP has an unsafe member path')
                require(not stat.S_ISLNK(info.external_attr >> 16), 'ZIP symlinks are unsupported')
            require(archive.testzip() is None, 'ZIP CRC validation failed')
            manifest = json.loads(archive.read('manifest.json'))
            require(set(names) == set(manifest['files']) | {'manifest.json'},
                    'ZIP members differ from the complete manifest')
            for name, item in manifest['files'].items():
                data = archive.read(name)
                require(len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256'],
                        'Manifest hash/size mismatch: ' + name)
            require(manifest.get('session_included') is True, 'The final ZIP must include the session container')
            require(manifest.get('contains_model_weights') is False, 'Unexpected model-weight declaration')
            archive.extractall(extraction)
        record['checks']['complete_zip_crc_manifest_sizes_and_hashes_match'] = True
        record['manifest_members_verified'] = len(manifest['files'])
        record['experiment_commit'] = manifest.get('experiment_commit')

        pdf_relative = 'output/pdf/Maria_Kodzaeva_homework8_report' + suffix + '.pdf'
        packaged_pdf = extraction / pdf_relative
        require(digest(packaged_pdf) == digest(args.expected_pdf), 'Packaged PDF differs from the final standalone PDF')
        record['checks']['packaged_pdf_matches_final_standalone_pdf'] = True
        record['pdf_sha256'] = digest(packaged_pdf)
        session_name = 'Maria_Kodzaeva_homework8_session' + suffix + '.json'
        packaged_session = extraction / session_name
        standalone_session = root / 'submission' / session_name
        require(digest(packaged_session) == digest(standalone_session),
                'Packaged session differs from the final standalone session')
        record['checks']['packaged_session_matches_final_standalone_session'] = True
        record['session_sha256'] = digest(packaged_session)
        container = json.loads(packaged_session.read_bytes())
        if 'artifacts_xz_base64' in container:
            require(container.get('artifacts_encoding') == 'xz+base64-json-utf8', 'Unsupported artifact dictionary encoding')
            artifact_bytes = lzma.decompress(base64.b64decode(container['artifacts_xz_base64'], validate=True))
            require(hashlib.sha256(artifact_bytes).hexdigest() == container['artifacts_raw_sha256']
                    and len(artifact_bytes) == container['artifacts_raw_bytes'], 'Artifact dictionary hash/size mismatch')
            artifacts = json.loads(artifact_bytes)
            require(len(artifacts) == container['artifact_count'], 'Artifact dictionary count mismatch')
        else:
            artifacts = container.get('artifacts', {})
        for name, item in artifacts.items():
            require(hashlib.sha256(item['content_utf8'].encode('utf-8')).hexdigest() == item['sha256'],
                    'Session artifact text hash mismatch: ' + name)
        record['checks']['all_session_embedded_artifact_text_hashes_match'] = True

        replay = command_result([sys.executable, '-S', str(extraction / 'reproduce.py'),
                                 '--output-dir', str(args.work_dir / 'replay'),
                                 '--receipt', str(args.work_dir / 'replay_receipt.json')], args.work_dir)
        record['experiment_replay'] = replay
        require(replay['exit_code'] == 0, 'Fresh extracted ZIP experiment replay failed')
        replay_receipt = json.loads((args.work_dir / 'replay_receipt.json').read_text())
        require(replay_receipt.get('status') == 'passed' and replay_receipt.get('users') == 100
                and replay_receipt.get('prediction_rows') == 5000 and replay_receipt.get('per_user_rows') == 500
                and replay_receipt.get('max_absolute_per_user_error') <= 1e-12
                and replay_receipt.get('max_absolute_aggregate_error') <= 1e-12,
                'Fresh ZIP replay did not verify the complete frozen experiment')
        record['checks']['fresh_zip_stdlib_replay_all_100_users_5000_predictions_500_metrics'] = True
        record['replay_max_absolute_per_user_error'] = replay_receipt['max_absolute_per_user_error']
        record['replay_max_absolute_aggregate_error'] = replay_receipt['max_absolute_aggregate_error']

        decoded = args.work_dir / 'decoded_native_logs'
        decode = command_result([sys.executable, '-S', str(extraction / 'src/decode_session.py'),
                                 str(packaged_session), '--output-dir', str(decoded)], args.work_dir)
        record['native_decode'] = decode
        require(decode['exit_code'] == 0, 'Fresh ZIP native-session decoding failed')
        restored = []
        for source in container['native_sources']:
            destination = decoded / Path(source['raw_snapshot_path']).name
            require(digest(destination) == source['raw_sha256'], 'Restored native file hash mismatch')
            raw = destination.read_bytes()
            require(len(raw) == source['raw_bytes'], 'Restored native file size mismatch')
            if source['kind'] == 'Codex native JSONL':
                events = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
                require(len(events) == source['event_count'], 'Restored native event count mismatch')
            else:
                json.loads(raw)
            restored.append({'name': destination.name, 'sha256': source['raw_sha256'], 'bytes': len(raw)})
        require(len([path for path in decoded.iterdir() if path.is_file()]) == len(restored),
                'Unexpected restored native file coverage')
        for name, item in artifacts.items():
            path = decoded / 'artifacts' / name
            require(digest(path) == item['sha256'] and path.stat().st_size == item['bytes'],
                    'Restored artifact hash/size mismatch: ' + name)
        record['checks']['all_native_logs_byte_identical_valid_json_and_event_counts'] = True
        record['native_files_restored'] = len(restored)
        record['artifact_files_restored'] = len(artifacts)
        record['restored_native_files'] = restored
        record['status'] = 'passed'
    except Exception as error:
        record['status'] = 'failed'
        record['error'] = {'type': type(error).__name__, 'message': str(error)}
    record['seconds'] = time.perf_counter() - started
    record['ended_at_utc'] = datetime.now(timezone.utc).isoformat()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps({'status': record['status'], 'receipt': str(args.receipt),
                      'native_files_restored': record.get('native_files_restored'),
                      'manifest_members_verified': record.get('manifest_members_verified'),
                      'error': record.get('error')}))
    return 0 if record['status'] == 'passed' else 1


if __name__ == '__main__':
    raise SystemExit(main())
