"""Summarize completed, independently checked saved outputs; no inference."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def read(name):
    return json.loads((ROOT/name).read_text())

v = read('evidence/independent_verification.json')
e = read('evidence/encoder_effect_check.json')
assert v['status'] == e['status'] == 'passed'
b = read('outputs/baseline/metrics.json')
c = read('outputs/change/metrics.json')
p = read('outputs/llm_pilot/run_manifest.json')
f = read('outputs/llm_full/run_manifest.json')
assert b['protocol_hash'] == c['protocol_hash'] == f['protocol_hash'] == p['protocol_hash']
assert f['completed'] and f['mode'] == 'full' and f['response_count'] == 100
generations = [json.loads(x) for x in (ROOT/'outputs/llm_full/generations.jsonl').read_text().splitlines()]
failure_users = {x['user_id'] for x in generations if x['status'] == 'fallback'}
failure_users |= {x['user_id'] for x in c['custom_failures']}
timing = {
    'baseline_four_methods_whole_process_seconds': read('evidence/baseline_execution.json')['whole_run_seconds'],
    'change_five_methods_whole_process_seconds': read('evidence/change_execution.json')['whole_process_seconds'],
    'pilot_process_seconds': read('evidence/llm_pilot_execution.json')['whole_process_seconds'],
    'full_process_seconds': read('evidence/llm_full_execution.json')['whole_process_seconds'],
    'generation_seconds_unique_calls': p['total_measured_generation_seconds'] + f['total_measured_generation_seconds'],
    'model_download_seconds': read('evidence/model_download.json')['download_seconds'],
    'scope_note': 'Per-method classical timing was not measured. Generation sum includes pilot once; full-run cache hits have zero new generation time. Process sums include two model loads/setup/hashing and identity users.'
}
out = {
    'status': 'completed_and_independently_verified', 'protocol_hash': c['protocol_hash'],
    'cohort_counts': v['cohort_counts'], 'methods_by_group': v['runs']['change']['methods'],
    'paired_custom_minus_cbf': v['runs']['change']['custom_minus_cbf'],
    'all_user_metrics': c['methods'], 'effect': e['saved_response_analysis'],
    'generation': {'subgroup_profiles': f['subgroup_count'], 'unique_model_calls': p['calls']+f['calls'],
                   'pilot_calls': p['calls'], 'new_full_calls': f['calls'], 'full_reused': f['reused'],
                   'identity_outside_subgroup': f['identity_count'], 'failed_users': len(failure_users),
                   'inference_manifest_failures': f['failures'], 'starter_failure_count':len(c['custom_failures']),
                   'valid_profile_outputs':sum(x['status']=='valid' for x in generations)},
    'timing':timing, 'independent_check_instances':v['total_check_instances'],
    'student_personal_check':read('evidence/student_confirmation.json'),
    'model':f['model'], 'settings':f['settings'], 'dependencies':f['dependencies'],
}
all_delta = out['paired_custom_minus_cbf']['all_users']['mean_paired_custom_minus_cbf']
sub_delta = out['paired_custom_minus_cbf']['history_4plus']['mean_paired_custom_minus_cbf']
assert abs(all_delta - sub_delta * f['subgroup_count']/100) < 1e-12
out['dilution_identity_verified'] = True
uniform_path = ROOT/'evidence/uniform_independent_verification.json'
if uniform_path.exists():
    u = read('evidence/uniform_independent_verification.json')
    assert u['status'] == 'passed'
    assert u['runs']['change']['protocol_hash'] == c['protocol_hash']
    out['posthoc_uniform_control'] = {
        'declared_after_primary_results': True,
        'model_calls': 0,
        'metrics': read('outputs/uniform/metrics.json')['methods']['custom'],
        'groups':u['runs']['change']['methods']['custom'],
        'paired_custom_minus_cbf':u['runs']['change']['custom_minus_cbf'],
        'whole_five_method_process_seconds':read('evidence/uniform_execution.json')['whole_process_seconds'],
        'specification':'evidence/uniform_control_specification.json',
    }
(ROOT/'evidence/change_summary.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
print(json.dumps({k:out[k] for k in ['status','generation','timing']},ensure_ascii=False,indent=2))
