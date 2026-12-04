#!/usr/bin/env python3
"""Package actual HW9 evidence privately; omit model weights and unrelated files."""
from pathlib import Path
import argparse
import hashlib
import json
import zipfile

ROOT = Path(__file__).resolve().parents[2]
HW = ROOT / 'hw9'
DEFAULT_OUTPUT = HW / 'submission/Maria_Kodzaeva_homework9_reproducibility.zip'


def selected(report, source_bundle, outputs_dir, analysis_dir):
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
    for directory in ['src','source_versions','outputs','outputs_versions','analysis','analysis_versions','audit','logs']:
        for path in (HW / directory).rglob('*'):
            # Rendered lecture figures are review intermediates, not experiment inputs.
            if path.suffix.lower() not in {'.png','.jpg','.jpeg','.pyc'}:
                add(path)
    for directory in (outputs_dir, analysis_dir):
        for path in directory.rglob('*'):
            if path.suffix.lower() not in {'.png', '.jpg', '.jpeg', '.pyc'}:
                add(path)
    for name in ['README.txt','protocol_frozen.json','execution_deadline.json','run_experiment.py','resume_experiment.py','release_metadata.json','report_requirements.txt']:
        add(HW / name)
    for path in HW.glob('*.py'):
        add(path)
    for name in ['pdf_check.json','report_extracted.txt']:
        add(HW / 'qa' / name)
    for directory in ['hw8_replay','uniform','sqrt']:
        for name in ['replay_receipt.json','execution.json','stdout.txt','stderr.txt','starter.stdout.txt','starter.stderr.txt']:
            add(HW / 'reproduction' / directory / name)
    add(report)
    add(source_bundle)
    add(HW / 'resume_archive/partial_before_model_resume/ARCHIVE_MANIFEST.json')
    return sorted(files)


def experiment_status(outputs_dir=None, analysis_dir=None):
    """Promote status only when actual files corroborate the analysis."""
    outputs_dir = Path(outputs_dir or HW / 'outputs').resolve()
    analysis_dir = Path(analysis_dir or HW / 'analysis').resolve()
    summary_path = analysis_dir / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    complete = summary.get('complete_comparison') is True
    coverage = {}
    total_infrastructure_failures = total_invalid_outputs = 0
    required_methods = {'popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell',
                        'uniform_weights', 'sqrt_weights', 'original_text_cbf',
                        'history_attributes', 'history_no_attributes', 'llmrec_encoder'}
    if complete:
        if not required_methods <= set(summary.get('metrics', {})) or summary.get('missing_runs'):
            raise ValueError('Complete analysis lacks required measured methods')
        baseline = json.loads((outputs_dir / 'baseline/protocol.json').read_text())
        def has_genuine_new_event(path):
            # Resource-safe resumes may finish in an all-cache final process.
            # Earlier real calls remain recorded in the append-only log.
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        event = json.loads(line)
                        if event.get('cache_hit') is False and event.get('protocol_hash') == baseline['protocol_hash']:
                            return True
            return False
        for condition in ('attributes', 'no_attributes'):
            manifest = json.loads((outputs_dir / f'{condition}_inference/manifest.json').read_text())
            metrics = json.loads((outputs_dir / f'{condition}/metrics.json').read_text())
            protocol = json.loads((outputs_dir / f'{condition}/protocol.json').read_text())
            if (manifest.get('completed') is not True
                    or not has_genuine_new_event(outputs_dir / f'{condition}_inference/generations.jsonl')
                    or manifest.get('protocol_hash') != baseline['protocol_hash']
                    or metrics.get('protocol_hash') != baseline['protocol_hash'] or protocol != baseline):
                raise ValueError(f'Analysis is complete but actual {condition} execution is not corroborated')
            captured = manifest.get('calls', 0) + manifest.get('cache_hits', 0)
            infra = manifest.get('infrastructure_fallbacks', 0)
            invalid = manifest.get('invalid_output_fallbacks', 0)
            coverage[condition] = {'model_response_users': captured,
                                  'valid_weight_users': captured - invalid,
                                  'model_invalid_output_users': invalid,
                                  'infrastructure_failure_users': infra,
                                  'outside_intervention_count_identity_users': manifest['outside_4plus_identity']}
            total_infrastructure_failures += infra
            total_invalid_outputs += invalid
        instructor = json.loads((outputs_dir / 'instructor/run_manifest.json').read_text())
        metrics = json.loads((outputs_dir / 'instructor/metrics.json').read_text())
        if (instructor.get('completed') is not True
                or not has_genuine_new_event(outputs_dir / 'instructor/generations.jsonl')
                or instructor.get('protocol_hash') != baseline['protocol_hash']
                or metrics.get('protocol_hash') != baseline['protocol_hash']
                or not {'original_text_cbf', 'llmrec_encoder'} <= set(metrics.get('methods', {}))):
            raise ValueError('Analysis is complete but actual instructor inference is not corroborated')
        coverage['instructor'] = {'asset_views': instructor['asset_count'],
                                  'invalid_asset_views': instructor.get('invalid_asset_count', 0),
                                  'new_calls_in_final_process': instructor.get('new_calls', 0),
                                  'cache_hits_in_final_process': instructor.get('cache_hits', 0)}
        total_invalid_outputs += instructor.get('invalid_asset_count', 0)
    else:
        # A partial comparison can still contain a genuinely completed main
        # condition. Preserve that achievement without implying all methods ran.
        for condition in ('attributes', 'no_attributes'):
            path = outputs_dir / f'{condition}_inference/manifest.json'
            manifest = json.loads(path.read_text()) if path.is_file() else {}
            if manifest.get('completed') is True:
                captured = manifest.get('calls', 0) + manifest.get('cache_hits', 0)
                infra, invalid = manifest.get('infrastructure_fallbacks', 0), manifest.get('invalid_output_fallbacks', 0)
                coverage[condition] = {'model_response_users': captured,
                                      'valid_weight_users': captured - invalid,
                                      'model_invalid_output_users': invalid,
                                      'infrastructure_failure_users': infra,
                                      'outside_intervention_count_identity_users': manifest['outside_4plus_identity']}
                total_infrastructure_failures += infra
                total_invalid_outputs += invalid
    confirmation_path = HW / 'audit/student_confirmation.json'
    confirmation = json.loads(confirmation_path.read_text()) if confirmation_path.is_file() else {}
    student_checked = confirmation.get('status') == 'COMPLETED_FOR_U30_ORIGINAL_TEXT_CBF_ONLY'
    completed_status = ('EXPERIMENT_COMPLETE_SCOPED_STUDENT_CHECK_RECORDED' if student_checked else
                        'EXPERIMENT_COMPLETE_STUDENT_CHECK_PENDING')
    if total_infrastructure_failures:
        completed_status = 'FULL_USER_EVALUATION_WITH_DISCLOSED_INFRASTRUCTURE_FALLBACKS'
    return {'status': completed_status if complete else 'PARTIAL_EXPERIMENT_NOT_SUBMISSION_READY',
            'new_model_inference_completed': complete,
            'any_new_model_condition_evaluated': bool(coverage),
            'full_new_model_comparison_evaluated': complete,
            'full_user_evaluation_completed': complete,
            'all_required_model_outputs_captured_and_format_valid': (complete and not total_infrastructure_failures and not total_invalid_outputs),
            'completion_scope': 'Completed method evaluation may include recorded count-weight fallbacks; no successful model response is claimed for infrastructure failures.',
            'inference_coverage': coverage,
            'student_personal_verification': ('Student supplied U30 original_text_cbf ID matching and DCG/IDCG/nDCG calculation only; no student LLM/prompt/all-user check claimed.'
                                              if student_checked else 'PENDING'),
            'student_confirmation_evidence': 'hw9/audit/student_confirmation.json' if student_checked else None,
            'missing_runs': summary.get('missing_runs', ['attributes', 'no_attributes', 'instructor']),
            'outputs_root': outputs_dir.relative_to(ROOT).as_posix(),
            'analysis_root': analysis_dir.relative_to(ROOT).as_posix(),
            'original_hw9_package_available': False,
            'protocol_scope': 'Reconstructed frozen development500; not claimed identical to unavailable original package'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--source-bundle', type=Path)
    parser.add_argument('--outputs-dir', type=Path, default=HW / 'outputs')
    parser.add_argument('--analysis-dir', type=Path, default=HW / 'analysis')
    parser.add_argument('--partial-status', choices=(
        'PARTIAL_RELEVANT_LLM_ENCODER_INCOMPLETE', 'PARTIAL_EXPERIMENT_NOT_SUBMISSION_READY'))
    args = parser.parse_args()
    outputs_dir, analysis_dir = args.outputs_dir.resolve(), args.analysis_dir.resolve()
    status = experiment_status(outputs_dir, analysis_dir)
    if args.partial_status:
        if status['full_new_model_comparison_evaluated']:
            raise ValueError('Actual full completion must not be relabeled as an incomplete experiment')
        if (args.partial_status == 'PARTIAL_RELEVANT_LLM_ENCODER_INCOMPLETE'
                and set(status['missing_runs']) != {'instructor'}):
            raise ValueError('This partial status requires completed main/ablation and only the instructor Encoder missing')
        status['status'] = args.partial_status
    if status['new_model_inference_completed'] and (args.report is None or args.source_bundle is None):
        raise ValueError('A completed experiment requires explicit --report and --source-bundle paths')
    output = args.output.resolve()
    report = (args.report or ROOT / 'output/pdf/Maria_Kodzaeva_homework9_report_draft.pdf').resolve()
    source_bundle = (args.source_bundle or HW / 'submission/hw9_source.bundle').resolve()
    for required in (report, source_bundle):
        if not required.is_file():
            raise FileNotFoundError(f'Required deliverable is unavailable: {required}')
        required.relative_to(ROOT)
    if output.exists():
        raise FileExistsError('Refusing to overwrite a completed package')
    output.parent.mkdir(exist_ok=True, parents=True)
    manifest = {'format':'hw9-private-reproducibility-package-v1',
                **status,
                'omitted':['Qwen weight cache (6+ GB), virtual environment, unrelated chats/files',
                           'duplicate raw data copies from old replay; original raw CSVs are included'],
                'sources':[]}
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path in selected(report, source_bundle, outputs_dir, analysis_dir):
            data = path.read_bytes()
            relative = path.relative_to(ROOT).as_posix()
            z.writestr(relative, data)
            manifest['sources'].append({'path':relative,'bytes':len(data),
                'sha256':hashlib.sha256(data).hexdigest()})
        z.writestr('PACKAGE_MANIFEST.json', json.dumps(manifest,indent=2)+'\n')
        description = ('All three development conditions were evaluated on the full cohort with explicitly recorded model/invalid/infrastructure coverage; see manifest.\n'
                       if status['new_model_inference_completed'] else
                       'This is a PARTIAL development experiment; see manifest missing_runs for unexecuted conditions.\n')
        z.writestr('START_HERE.txt', 'Extract this ZIP into a new directory. Read hw9/README.txt.\n' + description +
            'Raw FAR-Trans data, exact measured outputs and genuine saved HW8 responses are included.\n'
            'The model checkpoint is pinned but weights are omitted; see src/download_model.py.\n'
            'The authentic AI-session ZIP is delivered separately.\n'
            'The selected local source commit is preserved by the bundled Git bundle.\n')
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        for item in manifest['sources']:
            data = z.read(item['path'])
            assert len(data) == item['bytes'] and hashlib.sha256(data).hexdigest() == item['sha256']
    receipt = {'status':'passed','path':str(output),'files':len(manifest['sources']),
               'experiment_status': status,
               'bytes':output.stat().st_size,'sha256':hashlib.sha256(output.read_bytes()).hexdigest(),
               'all_archived_bytes_and_hashes_verified':True}
    output.with_suffix('.receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))


if __name__ == '__main__':
    main()
