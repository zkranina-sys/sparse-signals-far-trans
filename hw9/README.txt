Maria Kodzaeva | Sparse Signals | HW9 / Homework 3 / Session 3

STATUS
This is a partially executed development experiment. Actual dev500 runs:
- Four supplied classical baselines: Popularity, CBF, Latest buy, Latest buy or sell.
- Uniform and square-root history-weight controls.
- Instructor masked original-text TF-IDF CBF control (no model or generated view).

NOT RUN on dev500: Qwen history weights with attributes, its no-attributes
prompt ablation, and the instructor original+generated-text LLM Encoder.
Their predictions, metrics, failed-output counts and inference runtimes are
unavailable. Prompt preparation and old saved-response replay are not new model
execution. Uniform/sqrt controls do not substitute for the attribute ablation.

The user declined the model launch outside the restricted process; it was not
retried. Ordinary process checks report MPS built but unavailable and CUDA
unavailable. The loader disables CPU fallback. Complete hash-matched local
model files do not establish that new inference completed.

hw9_working_package.zip, the HW9 report_draft.md and pilot_weight_diagnostics.csv
were unavailable after search. protocol_frozen.json explicitly reconstructs a
500-user development protocol; exact agreement with the missing plan is not
claimed. It includes the old teaching100 and is not a new holdout or official
final benchmark. All execution/checks here are AI-agent work; personal student
HW9 verification remains PENDING.

ACTUAL PROTOCOL
Historical warm users in unchanged starter sha256(42:uid) order, first 500;
cutoff 2021-06-01; end-exclusive 2021-07-01; repeat purchases allowed; Top10 over
767 eligible assets; candidate-count 50 retained. Primary nDCG counts empty
truth as zero. Also report nonempty-truth nDCG and its denominator.
Actual counts: 500 total/62 nonempty; history 4+ subgroup 160/48 nonempty.
The main intervention applies only to history 4+ and preserves counts elsewhere.
Its planned ablation hides only prompt attribute values; counts, labels, order,
full history and downstream scoring attributes remain unchanged.

REQUIREMENTS
Run commands from the repository root, one level above hw9/.
Classical runs, saved-response replay and analysis need only Python >=3.10 and
the standard library. This machine's system python3 is 3.9.6; the existing
.venv/bin/python is 3.12.14. Inference additionally needs the root pinned
requirements.lock.txt (tested torch 2.11.0, transformers 4.57.6) and working MPS.

Required local data: data/FAR-Trans/{transactions.csv,asset_information.csv,
customer_information.csv,close_prices.csv}. All four hashes match protocol.
Public source: https://researchdata.gla.ac.uk/1658/1/FAR-Trans.zip
CC BY4.0; acknowledge Sanz-Cruzado, Droukas and McCreadie (2024).
Unchanged source/starter.py: dryjins/RecSys-LLMs commit
799e54c0493cf7e2b014152548ae5c18ee24a8f5.

Model: Qwen/Qwen2.5-3B-Instruct, revision
aa8e72537993ba99e69dfaafa59ed015b17504d1.
Local snapshot: .cache/huggingface/hub/models--Qwen--Qwen2.5-3B-Instruct/
snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1
All 11 recorded files including both weight shards match prior SHA-256 values.
Local-files-only, no remote code, MPS float16, seed 42, greedy decoding;
max_new_tokens 512 for history weights and 160 for instructor paraphrases.
No training, teacher API or silent model substitution.

GENUINE COMMANDS
Use fresh folders for independent runs; preserve retained outputs/receipts.

1. HW8 saved-response replay (executed here under reproduction/hw8_replay):
.venv/bin/python -S reproduce.py --output-dir /tmp/hw8-replay-new

Replays real saved HW8 responses. All 5,000 rankings/500 per-user metrics,
contexts and protocol matched exactly. It does not regenerate Qwen text.

2. Actual model-free dev500 workflow (successfully executed):
.venv/bin/python hw9/run_experiment.py --prepare-only

Runs/reuses baseline, uniform, sqrt and instructor prompt preparation. Never
loads a model. Successful existing receipt labels are skipped. Failed receipts
are preserved; changed runs require new labels/folders. Do not alter frozen
code/settings and present skipped results as a new experiment.

Independent fresh classical run:
PYTHONHASHSEED=0 .venv/bin/python -S source/starter.py run --data-dir data/FAR-Trans --output-dir /tmp/hw9-dev500-fresh --cutoff 2021-06-01 --horizon-days 30 --max-users 500 --cohort warm --candidate-count 50

3. Original-text control only (executed once with its default output path):
.venv/bin/python -S hw9/src/original_text_control.py --output-dir /tmp/hw9-original-text-new

Imports the instructor's unchanged TF-IDF/history scoring functions; uses the
same five masked as-of attributes and full universe. No generated text/model.

4. Independent partial analysis of actual available runs:
.venv/bin/python -S hw9/src/analyze_results.py --allow-partial --output-dir /tmp/hw9-analysis-new

Reports absent model runs as incomplete; no substituted or synthetic predictions.

The full pipeline entrypoint is .venv/bin/python hw9/run_experiment.py.
It is documented for a future permitted MPS environment only. It was not run
after the declined launch and no model/GPU retry is requested by this README.

EVIDENCE MAP
protocol_frozen.json: declared conditions/source hashes; outputs/*/protocol.json:
actual cohort, eligible universe, data hashes and complete protocol hash.
logs/: exact subprocess commands, stdout/stderr, exit codes and measured
whole-process timing. Classical timing covers the multi-method process, not
invented per-method times. Original-text control copies classical rankings.
outputs/: genuine predictions/per-user scores/exact metrics; instructor/
contains preparation artifacts only. No unexecuted method outcome is claimed.
src/weight_experiment.py: actual inference, full masked history validation,
exact cache records and logged count fallback for invalid model text.
src/instructor_comparison.py: unchanged provided TF-IDF/view/scoring math with
disclosed five-attribute masking, Qwen2.5 and MPS adaptation; not trained LLM-Rec.
analysis/{summary.json,results_table.csv,error_analysis.json}: measured results
and real non-LLM failure/no-change cases. No LLM effect can yet be analyzed.
analysis/manual_check.md: U30 actual Top10/truth, DCG 1, IDCG 1.630929753571,
nDCG 0.613147192765. Student must match IDs, recalculate and explain the result
herself, then confirm; until then personal HW9 verification stays PENDING.
audit/reproduction.json: old replay, independent raw-data nDCG/data/model hashes.
audit/weight_checks.json: no-model masking/ablation/validation/scorer checks.
audit/dev500_independent.json: independent frozen source, historical cohort,
raw truth, four-classical identity and nDCG audit.
audit/final_requirements_audit.json: partial completion and outstanding work.

These are development purchase-prediction results, not profitability or asset
suitability. No fresh team discussion, student participation, official test
performance or completed HW9 LLM experiment is asserted.

PDF AND SOURCE SNAPSHOT
The English evidence-limited draft has five main pages plus references.
Rebuild with Python and hw9/report_requirements.txt installed:
python hw9/src/build_report.py
Source snapshot repository: hw9/code_release; its local commit is recorded in
hw9/release_metadata.json. It is not published to the team GitHub.
The private reproducibility ZIP contains exact data/results and saved HW8
responses but omits model weights; download the pinned checkpoint with
src/download_model.py if restoring on another machine.
Personal check: preserve your completed answer separately before rerunning
the analyzer, which regenerates the worksheet.
