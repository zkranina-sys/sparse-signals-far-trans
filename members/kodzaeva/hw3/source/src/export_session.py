"""Create a documented, lossless-content derivative of actual native AI logs.

Native JSONL/JSON bytes are compressed without loss and separately snapshotted.
Exact restoration is checked against SHA-256 and the original raw snapshots.
No prompts, tool calls, outputs, timestamps or user statements are invented.
"""
import datetime
import argparse
import base64
import gzip
import hashlib
import json
import lzma
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--version',default='')
args=parser.parse_args()
suffix='_'+args.version if args.version else ''
ROOT_ID = '01a1f905-1134-7213-998f-03b64025055e'
NATIVE_DIR = Path('/Users/laptop/.codex/sessions/2026/11/20')
snapshots = ROOT/('logs/native_export'+suffix)
snapshots.mkdir(parents=True,exist_ok=True)
output = ROOT/('submission/Maria_Kodzaeva_homework8_session'+suffix+'.json')
if output.exists():raise SystemExit('Refusing to overwrite a completed session derivative')

def digest(data):return hashlib.sha256(data).hexdigest()
def pack_xz(data):return base64.b64encode(lzma.compress(data,format=lzma.FORMAT_XZ,check=lzma.CHECK_SHA256,preset=6)).decode('ascii')
catalog={}
for path in NATIVE_DIR.glob('*.jsonl'):
    with path.open() as stream:meta=json.loads(stream.readline()).get('payload',{})
    if meta.get('cwd')==str(ROOT):catalog[meta.get('id')]=(path,meta)
if ROOT_ID not in catalog:raise SystemExit('Actual root Codex native log missing')
selected={ROOT_ID}
while True:
    before=set(selected)
    for sid,(_,meta) in catalog.items():
        source=meta.get('source',{})
        parent=(source.get('subagent',{}).get('thread_spawn',{}).get('parent_thread_id')
                if isinstance(source,dict) else None)
        if parent in selected:selected.add(sid)
    if selected==before:break
native=[]
for sid in sorted(selected,key=lambda x:x!=ROOT_ID):
    path,meta=catalog[sid]
    raw=path.read_bytes()
    events=[json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
    target=snapshots/path.name
    if target.exists():raise SystemExit('Refusing to overwrite a native snapshot')
    target.write_bytes(raw)
    native.append({'kind':'Codex native JSONL','session_id':sid,
      'raw_snapshot_path':str(target.relative_to(ROOT)),'raw_sha256':digest(raw),
      'raw_bytes':len(raw),'event_count':len(events),'encoding':'xz+base64',
      'content_xz_base64':pack_xz(raw)})
    if sid!=ROOT_ID:
        # Main native trace already records delegation and returned results.
        # Full child traces supplement it in the archive without duplication.
        native[-1].pop('content_xz_base64')
        native[-1]['encoding']='external-raw-native-snapshot'
        native[-1]['external_raw_snapshot_path']=str(target.relative_to(ROOT))
for name in ['OpenCode_HW8_code_native.json','opencode_initial_failed_session.json']:
    path=ROOT/'logs'/name
    if not path.is_file():raise SystemExit(f'Actual OpenCode export missing: {name}')
    raw=path.read_bytes();target=snapshots/name
    target.write_bytes(raw)
    native.append({'kind':'OpenCode native JSON','raw_snapshot_path':str(target.relative_to(ROOT)),
      'raw_sha256':digest(raw),'raw_bytes':len(raw),'encoding':'xz+base64',
      'content_xz_base64':pack_xz(raw)})

artifacts={}
def include(path):
    path=Path(path)
    if path.is_file() and '__pycache__' not in path.parts:
        raw=path.read_bytes()
        artifacts[str(path.relative_to(ROOT))]={'sha256':digest(raw),'bytes':len(raw),
          'content_utf8':raw.decode('utf-8')}
for directory in ['src','source']:
    for path in (ROOT/directory).glob('*.py'):include(path)
for path in (ROOT/'evidence').glob('*.json'):
    if not path.name.startswith('session_export_verification'):include(path)
for name in ['README.txt','requirements.lock.txt','reproduce.py','report/build_report.py',
             'report/compose_report.py','report/report_data.json',
             'coding_session/src/history_encoder.py','coding_session/src/test_history_encoder.py']:
    include(ROOT/name)
if suffix:
    for name in ['report/compose_report'+suffix+'.py','report/report_data'+suffix+'.json']:include(ROOT/name)
for directory in ['outputs/baseline','outputs/change','outputs/uniform']:
    for name in ['metrics.json','protocol.json','per_user.csv','predictions.csv']:
        if directory!='outputs/change' and name in ['per_user.csv','predictions.csv']:continue
        include(ROOT/directory/name)
if (ROOT/'outputs/sqrt/metrics.json').exists():include(ROOT/'outputs/sqrt/metrics.json')
for directory in ['outputs/llm_pilot','outputs/llm_full']:
    for name in ['run_manifest.json','generations.jsonl','responses.jsonl']:include(ROOT/directory/name)
for name in ['verification/model_replay/specification.json','verification/model_replay/actual_replays.jsonl']:
    include(ROOT/name)

artifact_bytes=json.dumps(artifacts,ensure_ascii=False,separators=(',',':')).encode('utf-8')
data={'format':'documented-derivative-of-native-AI-session-exports-v2',
 'is_native_opencode_format':False,'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'readme':[
   'This is a documented derivative, not a synthetic session or a native OpenCode-format claim.',
   'The complete primary Codex native trace and OpenCode native exports are embedded as exact bytes via lossless XZ/LZMA+base64.',
   'Supplementary child-agent native traces are referenced by SHA-256 and archive path; their unchanged raw files are included in the accompanying ZIP.',
   'Use src/decode_session.py to restore the exact native JSONL/JSON files and artifact texts with SHA-256 validation; standard Python only.',
   'No native event field, code, tool call, result, timestamp or user statement is changed by compression.',
   'Byte-identical raw source snapshots, their hashes, and all experiment artifacts are preserved in the accompanying reproducibility ZIP.',
   'The current Codex root session and its explicitly spawned child sessions are included; unrelated/background sessions are excluded.',
   'Snapshots end at export time before delivery; primary experiments and completed verification precede this snapshot.',
   'Code-only OpenCode generation and local Codex-managed Python execution are separate and accurately disclosed.',
   'The full artifact dictionary is also losslessly XZ+base64 encoded; decoding restores exact UTF-8 text including original newlines, code, saved real model responses and metric tables.',
 ],
 'native_sources':native,'artifact_count':len(artifacts),
 'artifacts_encoding':'xz+base64-json-utf8','artifacts_raw_sha256':digest(artifact_bytes),
 'artifacts_raw_bytes':len(artifact_bytes),'artifacts_xz_base64':pack_xz(artifact_bytes)}
output.parent.mkdir(exist_ok=True)
payload=json.dumps(data,ensure_ascii=False,separators=(',',':')).encode('utf-8')
if len(payload)>10_000_000:raise SystemExit(f'Lossless session container exceeds 10 MB: {len(payload)} bytes; no final JSON written')
output.write_bytes(payload)
check=json.loads(output.read_bytes())
for source in check['native_sources']:
    raw=(ROOT/source['raw_snapshot_path']).read_bytes()
    assert digest(raw)==source['raw_sha256']
    restored=(lzma.decompress(base64.b64decode(source['content_xz_base64'],validate=True))
              if source['encoding']=='xz+base64' else (ROOT/source['external_raw_snapshot_path']).read_bytes())
    assert restored==raw
    if source['kind']=='Codex native JSONL':
        assert len([json.loads(line) for line in restored.decode().splitlines() if line.strip()])==source['event_count']
    else:json.loads(restored)
restored_artifact_bytes=lzma.decompress(base64.b64decode(check['artifacts_xz_base64'],validate=True))
assert digest(restored_artifact_bytes)==check['artifacts_raw_sha256'] and len(restored_artifact_bytes)==check['artifacts_raw_bytes']
restored_artifacts=json.loads(restored_artifact_bytes)
assert len(restored_artifacts)==check['artifact_count'] and restored_artifacts==artifacts
for item in restored_artifacts.values():assert digest(item['content_utf8'].encode('utf-8'))==item['sha256']
receipt={'status':'passed','path':str(output),'bytes':output.stat().st_size,
 'sha256':digest(output.read_bytes()),'native_sources':len(native),
 'codex_events':sum(x.get('event_count',0) for x in native),'artifacts':len(artifacts),
 'derivative_documented':True,'native_event_fields_preserved':True,'artifact_text_hashes_verified':True}
(ROOT/('evidence/session_export_verification'+suffix+'.json')).write_text(json.dumps(receipt,indent=2))
print(json.dumps(receipt,indent=2))
