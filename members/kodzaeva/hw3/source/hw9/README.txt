COMPLETED DEVELOPMENT COMPARISONS (with disclosed failures)
All500 users retained;62 nonempty. Main .03422574252692663; no-attribute ablation .03225811676059308; provided Encoder .03606780560765302; matched original-text control .0368893908854671. Main:152valid,2invalid-output,6infrastructure fallback. Ablation:156valid,0invalid-output,4infrastructure fallback. Teacher:280unique real prompts,767 assets,0format-invalid asset outputs. Student personally confirmed ONLY U30 original-text control IDs and DCG/IDCG/nDCG. No claim of profitability, significance or broad superiority.

CURRENT RESULTS: hw9/analysis_completed
Run full audit: python hw9/src/analyze_results.py --output-dir /tmp/hw9-analysis-new
Historical status text below records earlier stages; see the current completed summary for final status.

Maria Kodzaeva | Sparse Signals | HW9 / Homework 3 / Session 3
DEADLINE CODE EDITION - actual final data status is analysis/summary.json.

WHAT IS REAL
The frozen 500-user classical benchmark and the attributes-informed history
method were executed. Main nDCG@10: 0.0342 all users and
0.2760 for 62 users with future purchases. Its 160-user
intervention group has152 valid weight outputs, 2 invalid-output count fallbacks
and 6 receipt-backed infrastructure count fallbacks; 340 other users keep counts.
Raw output/tokens/per-call time for infrastructure failures are null, not
invented. All 500 users remain in the evaluation. All four supplied classical
outputs are unchanged across the evaluated methods.

The no-attributes condition and provided LLM Encoder have separate actual
completion states. Read the deadline PDF and analysis/summary.json after the
14:51UTC execution cutoff; do not infer a completed comparison from this code
snapshot. If the instructor Encoder is unfinished, its nDCG and full-comparison
claims remain unavailable and delivery is explicitly partial. The original-text
TF-IDF matched control was actually measured without a model.

The student supplied U30 original_text_cbf ID matching and hand calculation:
relevant rank 1; DCG 1; IDCG 1.6309 for two unique future assets; nDCG 0.6131.
audit/student_confirmation.json preserves her exact answer and message source.
This verifies that control example only, not LLM prompts/code/all-user results.
Execution and full-data audits are AI-agent work. No new team discussion or
public GitHub publication is asserted.

PROTOCOL AND LIMITATIONS
Historical warm users in unchanged sha256(42:uid) order, first 500. Cutoff
2021-06-01; end-exclusive2021-07-01; repeat purchases allowed; Top10 over 767
as-of eligible assets. candidate-count 50 is a retained starter setting, not a
reranking restriction. Primary nDCG counts empty truth as zero. Actual cohort:
500 users/62 nonempty; historical 4+ subgroup 160/48 nonempty.

The main prompt sees full retained past Buy counts and five categorical fields,
with local Hxx labels. Direct asset/customer names, ISINs, profiles, candidates
and future outcomes are not model inputs. The ablation hides only prompt
attribute values as unknown; counts/labels/order/full history and downstream
scoring attributes stay fixed. Positive finite complete JSON is required;
invalid text falls back to counts without repair or dropping users.

hw9_working_package.zip, the HW9 report_draft.md and pilot_weight_diagnostics.csv
were unavailable; the user acknowledged that they may not exist. The protocol
was reconstructed from real HW7-8/teacher materials and frozen before dev500
comparisons. Exact agreement with the missing package is not claimed. dev500
includes the old teaching100, not a fresh holdout or official final benchmark.
All 5,000 old100 predictions/500 per-user metrics reproduced exactly; 37 genuine
fresh model texts/weights also matched HW8. This does not establish statistical
robustness or investment suitability/profit.

RUNTIME AMENDMENTS - ALL ATTEMPTS PRESERVED
Original MPS attempts failed on long inputs; a query-chunk resource preflight
returned no response and is not used by the canonical method. The original
46 captured outputs were reused only on exact request/cache matches.
weight_resilient.py keeps model/prompt/scorer unchanged and adds GENERATION_BEGIN
markers plus the receipt-backed infrastructure journal. Only an actually failed
request may get count identity, with no fake JSON/cache or measured generation
cost. Each condition needs its own failure evidence. Controlled chunk exit 75
and deadline exit 76 are not infrastructure/model-output failures. The execution
safety cap was explicitly raised 5 to 8 after an actual stop, before aggregate
LLM metrics; cap5 code/amendment and predeadline wrapper copies are retained.

Processes stop before starting more than 16 new model calls and clear unused
MPS allocator memory. Generation timings include cleanup; deduplicate saved
source-generation cost across cache events and label whole-attempt scope
separately, including failed attempts and model-loading/restart overhead.
The actual deadline guard is audit/execution_deadline.json: no new model calls
after 2026-11-27 14:51UTC; requested delivery 14:58:39UTC. No automatic model
continuation after delivery is authorized. Later continuation requires a new
user decision and a separately documented deadline update.

REQUIREMENTS / COMMANDS (run from repository root)
Python >=3.10 for classical runs, response replay and analysis. Here the system
python3 is 3.9.6; existing .venv/bin/python is 3.12.14. Inference also needs root
requirements.lock.txt (tested torch 2.11.0, transformers 4.57.6), actual MPS and
the pinned local Qwen snapshot. CPU fallback/model substitution is disabled.
For a fresh source checkout: python3.12 -m venv .venv, then install the root
requirements.lock.txt with .venv/bin/python -m pip install -r requirements.lock.txt.
PDF dependencies are in hw9/report_requirements.txt.

Data: data/FAR-Trans/{transactions.csv,asset_information.csv,
customer_information.csv,close_prices.csv}. All hashes match protocol.
Public CC BY4.0 source: https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip
Credit Sanz-Cruzado, Droukas and McCreadie (2024). Model:
Qwen/Qwen2.5-3B-Instruct, revision aa8e72537993ba99e69dfaafa59ed015b17504d1.
All 11 recorded local files including both shards match prior hashes.
MPS float16, seed 42, greedy; max_new_tokens 512 (history) /160 (instructor).
Local files only, trust_remote_code=False, no training or external teacher API.

Actual model-free preparation command (completed):
.venv/bin/python hw9/run_experiment.py --prepare-only

Actual resilient inference/evaluation controller (deadline guard applies):
.venv/bin/python hw9/continue_resilient.py

Model-free replay of the completed main from saved genuine/fallback weights:
PYTHONHASHSEED=0 .venv/bin/python -S source/starter.py run --data-dir data/FAR-Trans --output-dir /tmp/hw9-main-replay-new --cutoff 2021-06-01 --horizon-days 30 --max-users 500 --cohort warm --candidate-count 50 --stage encoder --responses hw9/outputs/attributes_inference/responses.jsonl --on-invalid error

Use fresh output folders. Replay does not regenerate model text. For a completed
ablation, use its no_attributes_inference/responses.jsonl with the same settings.
Independent available-results analysis (no model calls):
.venv/bin/python -S hw9/src/analyze_results.py --allow-partial --output-dir /tmp/hw9-analysis-new

EVIDENCE / PRIVATE PACKAGE
protocol_frozen.json and outputs/*/protocol.json: conditions/users/universe/
data hashes. logs/: commands, stdout/stderr, exit codes and actual process times.
outputs/: actual predictions, per-user values, exact metrics and raw responses.
outputs_versions/, analysis_versions/, source_versions/ and resume_archive/:
historical stages; do not relabel them as completed current outcomes.
audit/resilient_runtime_amendment*.json and infrastructure_failures.jsonl:
actual failure policy/source versions/request evidence. analysis/: measured
tables, paired results and error/no-change mechanisms; unfinished teacher
metrics stay absent. manual_check_control_confirmation.md records the accepted
control calculation; older PENDING worksheets are preserved historically.
audit/fresh_hw8_final_subset.json and reproduction.json: reproduction checks.
audit/final_requirements_audit.json and deadline integrity receipt: actual
completion/remaining work. The private reproducibility ZIP supplies raw data,
responses and logs; the code-only Git bundle deliberately omits user-level data
and model weights. Native AI-session bytes are exported separately unchanged.
