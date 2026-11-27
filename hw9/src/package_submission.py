#!/usr/bin/env python3
"""Package actual HW9 evidence privately; omit model weights and unrelated files."""
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / 'hw9'
OUTPUT = HW / 'submission/Maria_Kodzaeva_homework9_reproducibility.zip'


def selected():
    files = set()
    def add(path):
        if path.is_file() and '__pycache__' not in path.parts:
            files.add(path)
    for directory in ['source', 'src', 'instructor_repo/project/far-trans-llm']:
        for path in (ROOT / directory).rglob('*'):
            if path.suffix in {'.py', '.md', '.txt'}:
                add(path)
    for name in ['README.txt', 'requirements.lock.txt', 'reproduce.py']:
        add(ROOT / name)
    add(ROOT / 'source/.gitignore')
    for name in ['transactions.csv','asset_information.csv','customer_information.csv','close_prices.csv','README.txt']:
        add(ROOT / 'data/FAR-Trans' / name)
    for directory in ['baseline','change','uniform','sqrt','llm_full','llm_pilot']:
        for name in ['protocol.json','contexts.jsonl','predictions.csv','per_user.csv','metrics.json',
                     'responses.jsonl','generations.jsonl','run_manifest.json']:
            add(ROOT / 'outputs' / directory / name)
    for name in ['source_provenance.json','model_download.json','primary_change_summary.json',
                 'encoder_effect_check.json','paired_uncertainty_analysis.json',
                 'independent_verification.json','uniform_execution.json','sqrt_execution.json']:
        add(ROOT / 'evidence' / name)
    for name in ['homework8.md','hw7_report_text.md','hw7_study_plan.md','report_guidelines.txt','teammates_source.txt']:
        add(ROOT / 'instructions' / name)
    for directory in ['src','outputs','analysis','audit','logs']:
        for path in (HW / directory).rglob('*'):
            # Rendered lecture figures are review intermediates, not experiment inputs.
            if path.suffix.lower() not in {'.png','.jpg','.jpeg','.pyc'}:
                add(path)
    for name in ['README.txt','protocol_frozen.json','run_experiment.py','release_metadata.json','report_requirements.txt']:
        add(HW / name)
    for name in ['pdf_check.json','report_extracted.txt']:
        add(HW / 'qa' / name)
    for directory in ['hw8_replay','uniform','sqrt']:
        for name in ['replay_receipt.json','execution.json','stdout.txt','stderr.txt','starter.stdout.txt','starter.stderr.txt']:
            add(HW / 'reproduction' / directory / name)
    add(ROOT / 'output/pdf/Maria_Kodzaeva_homework9_report_draft.pdf')
    add(HW / 'submission/hw9_source.bundle')
    return sorted(files)


def main():
    if OUTPUT.exists():
        raise FileExistsError('Refusing to overwrite a completed package')
    OUTPUT.parent.mkdir(exist_ok=True, parents=True)
    manifest = {'format':'hw9-private-reproducibility-package-v1',
                'status':'PARTIAL_NOT_SUBMISSION_READY',
                'new_model_inference_completed':False,
                'student_personal_verification':'PENDING',
                'omitted':['Qwen weight cache (6+ GB), virtual environment, unrelated chats/files',
                           'duplicate raw data copies from old replay; original raw CSVs are included'],
                'sources':[]}
    with zipfile.ZipFile(OUTPUT, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in selected():
            data = path.read_bytes()
            relative = path.relative_to(ROOT).as_posix()
            z.writestr(relative, data)
            manifest['sources'].append({'path':relative,'bytes':len(data),
                'sha256':hashlib.sha256(data).hexdigest()})
        z.writestr('PACKAGE_MANIFEST.json', json.dumps(manifest,indent=2)+'\n')
        z.writestr('START_HERE.txt', 'Extract this ZIP into a new directory. Read hw9/README.txt.\n'
            'This is a PARTIAL development experiment: three new LLM conditions are unexecuted.\n'
            'Raw FAR-Trans data, exact measured outputs and genuine saved HW8 responses are included.\n'
            'The model checkpoint is pinned but weights are omitted; see src/download_model.py.\n'
            'The authentic AI-session ZIP is delivered separately.\n'
            'The local source commit is preserved by hw9/submission/hw9_source.bundle.\n')
    with zipfile.ZipFile(OUTPUT) as z:
        assert z.testzip() is None
        for item in manifest['sources']:
            data = z.read(item['path'])
            assert len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256']
    receipt = {'status':'passed','path':str(OUTPUT),'files':len(manifest['sources']),
               'bytes':OUTPUT.stat().st_size,'sha256':hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),
               'all_archived_bytes_and_hashes_verified':True}
    (HW / 'submission/reproducibility_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
