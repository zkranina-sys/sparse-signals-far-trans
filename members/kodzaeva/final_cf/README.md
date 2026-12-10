# LLM history reweighting for repeat-aware Item-based CF

**Research question.** Does an LLM User Encoder improve nDCG@10 over a matched numerical
history control, with identical information and a fixed repeat-purchase component?

Development HW9-500 and official AVITO-1000 both have positive D−C point estimates with paired CIs including zero. No statistically reliable incremental improvement was established under the tested protocols. This does not establish absence of an LLM effect. Teaching100 is negative; additional400 is positive but exploratory, not a fresh holdout.
This work is separate from the team's final model and from Kranina's semantic-edge/PPR experiment.

## Method and development protocol

Pinned team dependency: commit `6eb3e292dc3f6e3cb52e8886672ded6c199a2d4a`.
HW9 development500 uses the exact previously frozen ordered users: first 500 warm as-of-profile users
by `(sha256('42:'+uid), uid)`. Teaching100 is its first 100; additional400 is the set difference.
Cutoff 2021-06-01; evaluation [2021-06-01, 2021-07-01), 30 days. There are 767 eligible assets,
62 nonempty truth users (11 teaching100, 51 additional400). This is reused development, not official AVITO.
`results/protocol.json` records dataset and exact ordered-cohort hashes without publishing customer IDs.

Exact duplicate rows are removed; negative transaction IDs excluded. Eligible assets require metadata
and positive price strictly before cutoff. History uses eligible Buy events strictly before cutoff.
S comes from `members/kranina/final_ppr/ppr.py::_build_cobuy`, over ALL bank users before cutoff:
UI is binary; S is cosine-normalized UI.T @ UI, diagonal zero, zero rows remain zero. No PPR or text edges.

- **A / Latest Buy:** own assets by latest Buy date, ISIN ties; fill with historical distinct-buyer popularity.
- Numerical history weights: `w_i ∝ buy_count_i * exp(-days_since_last_buy_i / 90)`, sum=1.
- **B:** `CF = w @ S`.
- Repeat score: `r_i = w_i` for historical assets, zero for new assets.
- **C:** `0.5*(w @ S) + 0.5*r`.
- **D:** `0.5*(LLM_weights @ S) + 0.5*r`.

No additional score normalization. Own assets are allowed. All arms share eligibility, ascending-ISIN
score ties and historical popularity fallback for zero signal. The numerical repeat vector never changes.
The matched control and LLM see the same count/last-buy-age information; LLM sees only Hxx, buy_count,
days_since_last_buy. No asset names/IDs/attributes, customer profile or future data enter its prompt.
Hxx order follows ascending ISIN internally, exposed only as temporary keys.

## Model, fallback and cache

Local Qwen/Qwen2.5-3B-Instruct, revision `aa8e72537993ba99e69dfaafa59ed015b17504d1`;
MPS float16, seed 42, greedy do_sample=False, max_new_tokens=512, local_files_only=True,
trust_remote_code=False. Qwen environment: Python3.12.16, torch2.11.0, transformers4.57.6.
CF dependencies are pinned in requirements.lock.txt and isolated from the Qwen environment.

Fewer than four historical assets: numerical identity. Invalid JSON, duplicate/missing keys, negative,
nonfinite, boolean or zero-total weights: numerical fallback. Valid outputs normalize to sum1.
Infrastructure failures have a distinct retryable status, not fabricated model responses.
HW9 parser/inference helpers are vendored unchanged in hw9_encoder.py; no external HW9 installation
or old HW9 answers are required. baseline_starter.py is an unchanged local starter snapshot.
The only external code dependency is the pinned team's protocol.py, text.py and ppr.py (NumPy/pandas).

New prompt has its own cache: input/config/history/mapping/prompt, source, runtime, model-file hashes
and decoding settings bind requests. Reuse across cohorts requires reuse_cache.py validation and
migration receipts; user ID alone is insufficient. For development, 37 compatible teaching requests were migrated and 123 new requests generated. Official AVITO used a fresh cache: 277 new requests, no development-cache reuse.

## Development results only (all-user mean, empty truth = 0)

|Method|Teaching100|HW9-500|Additional400|
|---|---:|---:|---:|
|A: Latest Buy|0.02772265|0.04948636|0.05492729|
|Latest Buy or Sell|0.02710705|0.05031846|0.05612131|
|Popularity|0.02859001|0.03100990|0.03161487|
|Count-CBF|0.02010001|0.03225812|0.03529764|
|B: CF|0.03673684|0.02928410|0.02742091|
|C: CF + Repeat|0.03362695|0.05081537|0.05511247|
|D: LLM CF + Repeat|0.02760189|0.05139535|0.05734372|

|Contrast D-C|Mean|95% paired percentile CI|Wins/ties/losses|
|---|---:|---|---|
|Teaching100|-0.00602506|[-0.01563209, 0.00043907]|2/95/3|
|HW9-500|0.00057998|[-0.00181973, 0.00286997]|14/478/8|
|Additional400|0.00223124|[0.00040106, 0.00446114]|12/383/5|
|Nonempty500 (62)|0.00467728|[-0.01499628, 0.02309366]|14/40/8|
|Nonempty additional400 (51)|0.01749994|[0.00311542, 0.03431709]|12/34/5|

Bootstrap: 20,000 paired user resamples, seed 42, percentile2.5/97.5; unadjusted exploratory intervals.
Aggregate evidence is preserved under results/. On 500, 154 responses valid, 6 invalid fallback,
340 short-history identity. HW9-500 inference process: 1078.03 seconds, 123 new calls and 37 cache hits.
Teaching100 full continuation: 282.89 seconds (35 new calls, 2 reused pilot requests); pilot 46.05 seconds. See results/hw9_500/runtime.json and results/teaching100/manifest_aggregate.json for recorded runtimes.
Imported generation time belongs to teaching100; do not add it again to new-run generation cost.
Process elapsed includes model loading; uncaptured interrupted generations lack reliable durations.

## Development verification and Failure Analysis

Independent verify_final.py rebuilds truth/nDCG from raw CSV without importing project evaluator,
scorer or parser. 12,000 checks passed: cohort, eligibility, source/model hashes, Top10, formulas,
all 346 fallback C=D rankings, migrated requests and paired bootstrap. No numerical discrepancy above
1e-12; no future leakage found in checked artifacts. This cannot prove unrecorded execution history.

33/154 valid outputs are uniform (21.43%). A valid uniform response is NOT a fallback: in one checked
case an asset bought 473 days ago is strongly upweighted, displacing the relevant recommendation.
Later Hxx receive more weight: mean normalized weighted position0.53586; tie-adjusted last-key maximum
29.40% vs random-position reference16.05%. Exploratory permutation p ≈ 0.0001. Ascending-ISIN order confounds
position with asset composition: no causal position-bias claim without new order-permuted prompts.

Only 62 users have truth; all500 CI includes zero and teaching100 is negative. Additional400 was already
used in HW9 and examined after teaching results, so its positive CI is not confirmatory evidence.
No profit/suitability conclusions, parameter search or team-model modification. The later official evaluation below used the frozen method without test-driven tuning.

Historical scope='full teaching cohort' in HW9-500 is mislabeled. Original manifests/numbers are retained;
results/hw9_500/scope_correction.json explicitly corrects interpretation. Future runner scope uses config.
A telemetry-only fix also records each request's actual cache-hit flag. These changes alter runner hashes:
old private cache bindings require the archived original runner, not silent adoption by the new runner.

## Reproduction on another machine

Use a checkout containing the pinned team code. Supply your own authorized FAR-Trans data and local
pinned Qwen snapshot; neither is distributed here. Apple MPS is required by the original inference helper.
Run from repository root (no MacBook-specific paths):

```sh
CF=members/kodzaeva/final_cf
python3.12 -m venv "$CF/.venv"
"$CF/.venv/bin/python" -m pip install -r "$CF/requirements.lock.txt"
mkdir -p "$CF/outputs"
"$CF/.venv/bin/python" "$CF/make_config.py" --data-dir /path/to/FAR-Trans --users 500 --output "$CF/hw9_dev500.json"
"$CF/.venv/bin/python" "$CF/make_config.py" --data-dir /path/to/FAR-Trans --users 100 --output "$CF/teaching_smoke.json"
"$CF/.venv/bin/python" "$CF/d_pipeline.py" prepare --config "$CF/hw9_dev500.json" --output "$CF/outputs/d500_input.json"
"$CF/.venv/bin/python" "$CF/d_pipeline.py" prepare --config "$CF/teaching_smoke.json" --output "$CF/outputs/d_input.json"
export QWEN_PYTHON=/path/to/separate/qwen-env/bin/python
export QWEN_MODEL=/path/to/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1
bash "$CF/run_dev500.sh"
bash "$CF/score_dev500.sh"
```

Same inference command resumes completed requests; output metric directory must be new. No pretrained
answers are included publicly; a fresh full run generates all 160 intervention responses unless compatible
teaching requests are migrated first. For A/B/C alone use experiment.py --config ... --output ... --check
(omit historical baseline_predictions in reconstructed configs). Run tests with:
`<CF>/.venv/bin/python -m unittest discover -s <CF> -p 'test_*.py' -v`.

verify_final.py accepts --workspace-root and --model-path for locally supplied private evidence. Historical full verification requires private outputs/raw data/model and archived pre-publication sources;
it is not reproducible from aggregate-only public files alone. Local source snapshots and all original
teaching/HW9/cache/manual-case artifacts remain in ignored outputs/. Do not overwrite these directories.
Public aggregates intentionally exclude customer IDs, individual financial histories, predictions, raw
responses and manual cases pending permission for those records. See COMMIT_FILES.txt for exact scope.

## Development Failure Analysis: exploratory history-length and repeat/new diagnostics

Post-hoc subgroup analysis only; intervals are unadjusted for multiple comparisons. Small groups do not support strong conclusions. History length counts distinct retained eligible Buy assets, not transactions. Original recommendations and all parameters remain unchanged.

|History assets|Users|Nonempty truth|B|C|D|D-C|Wins/ties/losses|95% CI|
|---|---:|---:|---:|---:|---:|---:|---|---|
|0-3|340|14|0.00919411|0.02065980|0.02065980|+0.00000000|0/340/0|[0.00000000, 0.00000000]|
|4-7|101|19|0.04351315|0.08746442|0.08654423|-0.00092019|6/91/4|[-0.01161806, 0.00889814]|
|8-15|40|15|0.09238462|0.09563345|0.10245830|+0.00682485|4/35/1|[-0.00252666, 0.01854532]|
|16+|19|14|0.18030736|0.30126874|0.30705487|+0.00578613|4/12/3|[-0.01031383, 0.02566912]|

**Category nDCG definition:** repeat truth is eligible future Buy assets previously bought before cutoff; new truth is the remaining eligible future Buy assets. The original Top10 is not filtered or reranked. Relevance and IDCG are computed using only that truth category. The all500 mean gives zero to users without category truth; conditional means include only users with nonempty category truth. Category nDCGs are not additive. There are 83 repeat and 70 new user-asset truth pairs; 41 users have repeat truth and 36 have new truth, with overlap.

|Truth / denominator|Users|Nonempty|C|D|D-C|95% CI|
|---|---:|---:|---:|---:|---:|---|
|repeat / all500|500|41|0.04846074|0.04877320|+0.00031247|[-0.00124735, 0.00195614]|
|repeat / conditional_nonempty|41|41|0.59098457|0.59479514|+0.00381057|[-0.01534693, 0.02321941]|
|new / all500|500|36|0.00830084|0.00870201|+0.00040117|[-0.00152828, 0.00218303]|
|new / conditional_nonempty|36|36|0.11528950|0.12086130|+0.00557180|[-0.02247661, 0.03030917]|

Every nontrivial history-group and repeat/new CI includes zero. The negative 4–7 point estimate is retained. No subgroup result establishes a reliable improvement. Paired bootstrap is unchanged: 20,000 user resamples, seed 42, percentile 95%. Full aggregates including category B and wins/ties/losses are in results/hw9_500/exploratory_subgroups.json.

Reproduce this saved-prediction analysis with private local inputs: `<CF>/.venv/bin/python <CF>/analyze_subgroups.py --output /new/path/subgroups.json`. It requires the original d500 input/predictions, authorized raw transactions and saved eligible universe; it never calls Qwen.

Historical runner and HW9 helper are preserved byte-for-byte under historical/. Static compatibility checks passed against original bindings and all 160 completed cache records. See historical/README.md. Original outputs and manifests remain unchanged.

## Official AVITO-1000 protocol and final comparison

The official package replaces earlier AVITO lists. Exactly 1,000 users in the supplied order; cutoff 2021-09-01, test window [2021-09-01, 2021-10-31), 60 days, 785 eligible assets, repeat allowed. All four dataset SHA-256 and users.txt SHA-256 match the official protocol. There are 149 nonempty-truth users. No official future labels were used to choose variants, parameters or prompts. The same B/C/D algorithms, numerical features, alpha 0.5, decay 90, model/revision, greedy decoding, validator and fallback were retained. C/D are the official individual comparison; B and the four classical methods were not separately scored in this official stage, and their development scores are not presented as official results.

Primary metric is binary per-user nDCG@10, macro-averaged over all users; users with empty truth contribute zero. Absolute effect is D−C in nDCG units; relative effect is 100*(D−C)/C (not percentage points). Bootstrap uses 20,000 paired user samples, seed 42, percentile 95%; relative effects are descriptive point estimates.

|Protocol|N / nonempty|C|D|Absolute D−C|Relative effect|95% CI for D−C|Wins/ties/losses|
|---|---:|---:|---:|---:|---:|---|---|
|HW9 development|500 / 62|0.05081536777|0.05139535000|+0.00057998223|+1.14135%|[-0.00181973, 0.00286997]|14/478/8|
|AVITO official|1000 / 149|0.06565360962|0.06566300312|+0.00000939350|+0.01431%|[-0.00170594, 0.00163148]|27/957/16|

The official unrounded means are C=0.06565360962090926 and D=0.06566300312196878. Both primary intervals include zero. The official gain is approximately 0.00000939, or 0.01431% relative to C. Different cohorts, dates, eligible universes and horizons prevent interpreting the higher official absolute score as improvement from development. The conclusion is: **no statistically reliable incremental improvement was established under the tested protocols**.

### Coverage, validity, fallback and measured runtime

|Protocol|Top10 coverage|4+ histories|Valid / attempted|Invalid fallback|Short-history fallback|All fallback C=D|Process walltime|
|---|---:|---:|---:|---:|---:|---:|---:|
|HW9 development|500/500; 5,000 rows per method|160|154/160 (96.25%)|6|340|346/500|1,078.03 s|
|AVITO official|1,000/1,000; 10,000 rows per method|277|262/277 (94.58%)|15|723|738/1,000|2,311.18 s (38.52 min)|

HW9 walltime describes the continuation with 123 new calls and 37 verified cache hits; imported requests consumed 280.78 seconds of earlier teaching generation time. It is not a from-scratch160-call runtime. Official walltime includes loading and 277 new requests, zero cache hits; recorded unique generation time is 2,278.94 seconds (37.98 min). There are no unresolved infrastructure fallbacks in either completed cohort. Uniform valid responses count as valid inference, not fallback.

### Official Failure Analysis: exploratory diagnostics

Groups use retained unique eligible historical Buy assets. All subgroup intervals are unadjusted exploratory diagnostics, not confirmatory hypotheses. Report small strata cautiously; official parameters were not changed after seeing these results.

|Group|N / nonempty|C|D|D−C|95% CI|Wins/ties/losses|
|---|---:|---:|---:|---:|---|---|
|Valid LLM|262 / 97|0.16728339|0.16731924|+0.00003585|[-0.00654979, 0.00615071]|27/219/16|
|Nonempty truth|149 / 149|0.44062825|0.44069130|+0.00006304|[-0.01145362, 0.01083174]|27/106/16|
|Valid LLM + nonempty|97 / 97|0.45183761|0.45193445|+0.00009684|[-0.01781433, 0.01643069]|27/54/16|
|History 0–3|723 / 43|0.02694008|0.02694008|+0.00000000|[0.00000000, 0.00000000]|0/723/0|
|History 4–7|155 / 37|0.10616676|0.10702107|+0.00085431|[-0.00539705, 0.00621059]|6/146/3|
|History 8–15|84 / 42|0.22447941|0.22831017|+0.00383076|[-0.00996884, 0.01749372]|13/67/4|
|History 16+|38 / 27|0.28588976|0.27418429|-0.01170547|[-0.03553389, 0.00508036]|8/21/9|

All nontrivial official subgroup CIs include zero. The 16+ group has a negative estimate (−0.01170547) and only 38 users; the positive 8–15 estimate also remains uncertain. In 0–3, equality follows mechanically from numerical fallback.

|Valid-response diagnostic|HW9 development|AVITO official|
|---|---:|---:|
|Uniform weights (tolerance1e-10)|33/154 (21.43%)|64/262 (24.43%)|
|Mean normalized weighted Hxx position|0.53586|0.52989|
|Last-key maximum, fractional tie credit|29.40%|26.43%|
|Random-position maximum reference|16.05%|15.43%|

In both protocols, later Hxx are associated with higher weights; exploratory within-user permutation p ≈ 0.0001. Actual prompts use ascending ISIN order, not recency order, so position is confounded with asset identity and count/recency composition. **This does not establish causal position bias.** No counterfactual prompt-order inference was run. Uniform outputs can discard recency distinctions; one development failure displaced the relevant asset from Top10. These are failure hypotheses, not grounds for tuning on the official test.

### Independent verification and evidence links

Independent AVITO verification reconstructed eligible assets, past counts/ages, full-bank UI/S, C/D rankings and per-user truth/nDCG from source CSV. It imported no existing scorer/evaluator/parser and made no model calls. All 28,346 checks passed at 1e-12 tolerance, including exact official means, raw-response validation, source/model hashes, all 738 fallback rankings and immutable original artifacts. HW9 verification separately passed 12,000 checks. No signs of future leakage were detected in the checked artifacts: future purchases were used only for truth. This cannot prove unrecorded execution history or remove cohort-selection and sparse-truth limitations.

Code and compact public aggregates:
- [CF scorer and fixed repeat](experiment.py), [LLM runner](user_encoder.py), [HW9 aggregate verification](results/verification/verification.json), [HW9 subgroup analysis](results/hw9_500/exploratory_subgroups.json).
- [Official C metrics](results/avito1000/C_official_metrics.json), [official D metrics](results/avito1000/D_official_metrics.json), [AVITO independent aggregate verification, subgroup CI and order diagnostics](results/avito1000/verified_metrics.json), [reproducible AVITO verifier](verify_avito.py), [verification requirements and command](VERIFICATION.md).

Private evidence locations below are plain local paths, not GitHub links. They are excluded from publication because they contain customer-level records or private execution artifacts:
- HW9: C/D predictions (`outputs/d500_metrics/predictions.json`; private local file, not published), per-user metrics (`outputs/d500_metrics/per_user.csv`; private local file, not published), original binding (`outputs/d500_run/binding.json`; private local file, not published), [verification script](verify_final.py), independent results (`outputs/independent_verification/verification.json`; private local file, not published), manual failure cases (`outputs/independent_verification/manual_examples.md`; private local file, not published).
- AVITO: official protocol (`outputs/avito1000/package/protocol.json`; private local file, not published), instructions (`outputs/avito1000/package/AVITO_Final_Defence_Instructions.md`; private local file, not published), C predictions (`outputs/avito1000/C_predictions.csv`; private local file, not published), D predictions (`outputs/avito1000/D_predictions.csv`; private local file, not published), verification script (`outputs/avito1000/verify_avito.py`; private local file, not published), per-user verification (`outputs/avito1000/verification/per_user.csv`; private local file, not published), verification results (`outputs/avito1000/verification/verification.json`; private local file, not published), manifest (`outputs/avito1000/run/manifest.json`; private local file, not published), runtime (`outputs/avito1000/runtime.log`; private local file, not published), execution instructions (`outputs/avito1000/RUN.md`; private local file, not published).

Reproducibility retains separate CF/Qwen environments, pinned revisions, dataset/user hashes, deterministic ties, exact prompts, immutable original manifests and request-bound resume caches. [historical/](historical/README.md) preserves the development runner matching old cache hashes. The official run uses its own fresh cache; no incompatible HW9 responses were reused. Official results must not be overwritten or repeatedly used for selection. No new tuning, inference or experiments were performed for this report update.

The comparison isolates the user-history weighting intervention under a fixed numerical repeat component. It is not a semantic-edge/PPR intervention, a replacement for the team model, or a profitability claim. Evidence supports uncertainty about incremental LLM benefit, not proof that LLM effects are absent. The individual official C/D comparison also does not by itself fulfill every team submission/reference-baseline requirement in the official instructions.

A compact team-paper excerpt is available in [SHORT_PAPER_FRAGMENT.md](SHORT_PAPER_FRAGMENT.md); the shared team report was not edited.
