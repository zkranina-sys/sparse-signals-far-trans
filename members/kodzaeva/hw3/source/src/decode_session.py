"""Restore byte-identical native AI logs from the documented session container."""
import argparse
import base64
import gzip
import hashlib
import json
import lzma
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('session',type=Path)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
if args.output_dir.exists():raise SystemExit('Choose a fresh output directory')
args.output_dir.mkdir(parents=True)
container=json.loads(args.session.read_bytes())
def artifact_dictionary(container):
    if 'artifacts_xz_base64' in container:
        if container.get('artifacts_encoding')!='xz+base64-json-utf8':raise SystemExit('Unsupported artifact encoding')
        raw=lzma.decompress(base64.b64decode(container['artifacts_xz_base64'],validate=True))
        if hashlib.sha256(raw).hexdigest()!=container['artifacts_raw_sha256'] or len(raw)!=container['artifacts_raw_bytes']:
            raise SystemExit('Artifact dictionary SHA-256/size mismatch')
        artifacts=json.loads(raw)
        if len(artifacts)!=container['artifact_count']:raise SystemExit('Artifact count mismatch')
        return artifacts
    return container.get('artifacts',{})

for source in container['native_sources']:
    if source.get('encoding')=='gzip+base64':
        raw=gzip.decompress(base64.b64decode(source['content_gzip_base64'],validate=True))
    elif source.get('encoding')=='xz+base64':
        raw=lzma.decompress(base64.b64decode(source['content_xz_base64'],validate=True))
    elif source.get('encoding')=='external-raw-native-snapshot':
        path=Path(__file__).resolve().parents[1]/source['external_raw_snapshot_path']
        if not path.is_file():raise SystemExit('Extract the accompanying ZIP to restore supplementary child-agent traces')
        raw=path.read_bytes()
    else:raise SystemExit('Unsupported source encoding')
    if hashlib.sha256(raw).hexdigest()!=source['raw_sha256']:raise SystemExit('Native source SHA-256 mismatch')
    name=Path(source['raw_snapshot_path']).name
    destination=args.output_dir/name
    if destination.exists():raise SystemExit('Duplicate native source filename')
    destination.write_bytes(raw)
artifacts=artifact_dictionary(container)
for name,item in artifacts.items():
    relative=Path(name)
    if relative.is_absolute() or '..' in relative.parts:raise SystemExit('Unsafe artifact path')
    raw=item['content_utf8'].encode('utf-8')
    if hashlib.sha256(raw).hexdigest()!=item['sha256'] or len(raw)!=item['bytes']:raise SystemExit('Artifact text SHA-256/size mismatch')
    destination=args.output_dir/'artifacts'/relative
    destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists():raise SystemExit('Duplicate artifact filename')
    destination.write_bytes(raw)
print(json.dumps({'status':'passed','native_files':len(container['native_sources']),
                  'artifact_files':len(artifacts),'output_dir':str(args.output_dir.resolve()),'byte_identical':True}))
