"""Create a verifiable private reproducibility archive, excluding model weights."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output',required=True,type=Path)
parser.add_argument('--include-session',action='store_true')
parser.add_argument('--version',default='')
args = parser.parse_args()
suffix='_'+args.version if args.version else ''
output = args.output if args.output.is_absolute() else ROOT/args.output
if output.exists(): raise SystemExit('Refusing to overwrite an archive')
files = {}
def add(path, name=None):
    path = Path(path)
    if path.is_file() and '__pycache__' not in path.parts and path.name != '.DS_Store':
        files[name or str(path.relative_to(ROOT))] = path
def tree(relative):
    for path in (ROOT/relative).rglob('*'): add(path)
for name in ['.gitignore','README.txt','requirements.lock.txt','reproduce.py']:
    add(ROOT/name)
for directory in ['src','source','report','evidence','data/FAR-Trans',
                  'outputs/baseline','outputs/change','outputs/uniform',
                  'outputs/llm_pilot','outputs/llm_full','outputs/sqrt','verification/model_replay']:
    tree(directory)
for path in (ROOT/'logs').iterdir():
    if path.is_file(): add(path)
if (ROOT/('logs/native_export'+suffix)).exists(): tree('logs/native_export'+suffix)
for name in ['output/pdf/Maria_Kodzaeva_homework8_report'+suffix+'.pdf',
             'output/pdf/Maria_Kodzaeva_homework8_report'+suffix+'.build.json',
             'submission/experiment.bundle',
             'coding_session/CODING_TASK.txt','coding_session/CODE_NOTES.txt','coding_session/opencode.json',
             'coding_session/src/history_encoder.py','coding_session/src/test_history_encoder.py']:
    add(ROOT/name)
if args.include_session:
    session = ROOT/('submission/Maria_Kodzaeva_homework8_session'+suffix+'.json')
    if not session.is_file(): raise SystemExit('Actual session export is required')
    add(session,'Maria_Kodzaeva_homework8_session'+suffix+'.json')
for mandatory in ['reproduce.py','source/starter.py','outputs/change/predictions.csv',
                  'outputs/llm_full/responses.jsonl','evidence/source_provenance.json',
                  'output/pdf/Maria_Kodzaeva_homework8_report'+suffix+'.pdf','submission/experiment.bundle']:
    if mandatory not in files: raise SystemExit(f'Missing required archive member: {mandatory}')
manifest = {'schema':'hw8-reproducibility-manifest-v1',
 'created_at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
 'experiment_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
 'contains_model_weights':False,'contains_future_removed_derivative':False,
 'session_included':args.include_session,'files':{}}
for name,path in sorted(files.items()):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    manifest['files'][name]={'sha256':digest.hexdigest(),'bytes':path.stat().st_size}
output.parent.mkdir(parents=True,exist_ok=True)
with zipfile.ZipFile(output,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
    for name,path in sorted(files.items()): archive.write(path,name)
    archive.writestr('manifest.json',json.dumps(manifest,ensure_ascii=False,indent=2))
with zipfile.ZipFile(output) as archive:
    if archive.testzip() is not None: raise SystemExit('ZIP CRC validation failed')
    for name,item in manifest['files'].items():
        digest=hashlib.sha256()
        with archive.open(name) as stream:
            for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
        if digest.hexdigest()!=item['sha256']:raise SystemExit(f'Archive hash mismatch: {name}')
print(json.dumps({'status':'passed','archive':str(output),'bytes':output.stat().st_size,
                  'members':len(files)+1,'session_included':args.include_session,
                  'sha256':hashlib.sha256(output.read_bytes()).hexdigest()},indent=2))
