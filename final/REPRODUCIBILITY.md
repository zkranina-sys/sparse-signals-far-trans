# Reproducibility of the final submission

One page that states what can be reproduced, with which environment, and what cannot be reproduced bit for bit.
This file and [`../FINAL_DEFENCE.md`](../FINAL_DEFENCE.md) are the reference; if another README in the repository
says something different, it is an older snapshot.

## 0. Check the frozen files (no data, no packages, 1 second)

```bash
python3 verify.py        # -> STATUS: VERIFIED
```
Compares code, Qwen vectors, asset texts and the model with the SHA-256 values written to
`outputs/final_config.json` on 4 Dec 2026, before the official run, and checks that `outputs/predictions.csv`
is the scored file (`e184e5d7…`, 10,000 rows, 1,000 users, one method).

## 1. Regenerate the official predictions from the committed model and vectors (about 10 s, CPU)

Layout: this folder next to `Data FAR-Trans/` (FAR-Trans CSVs, https://researchdata.gla.ac.uk/1658/) and
`FAR_Trans_AVITO_Final/` (the course package `FAR_Trans_AVITO_Final_vF`, unpacked). Neither is committed.

```bash
pip install -r requirements.txt          # numpy 2.5.3, pandas 3.0.5, lightgbm 4.7.0; Python 3.13
python3 run_avito.py final               # writes outputs/avito/predictions.csv and outputs/predictions.csv
python3 run_avito.py ctrl                # report-only control, TF-IDF text features -> outputs/avito/ctrl.csv
python3 run_avito.py none                # report-only ablation, no text features   -> outputs/avito/none.csv
python3 ../FAR_Trans_AVITO_Final/avito_final_evaluate.py --data-dir "../Data FAR-Trans" --predictions outputs/predictions.csv
python3 tests/test_no_future.py          # features do not change when rows dated on/after the cutoff are deleted
```
Expected: nDCG@10 = 0.07152711071203341 and the same SHA-256 for all three prediction files.
Checked on 11 Dec 2026 in a clean copy of this folder: Python 3.13.18, Linux x86_64, the package versions above;
the three files came out byte-identical and the leak test passed.
`run_avito.py` refuses to run if any frozen file differs from `outputs/final_config.json`.
No LLM is called at this step: invalid outputs 0, fallbacks 0.

## 2. Retrain the ranker (optional; the model is committed)

```bash
export FINAL_CACHE=/path/with/about/4GB
python3 build_cache.py                   # candidate and feature tables for the 66 training cutoffs; repeat until CACHE_DONE
python3 gbm.py train --val 2021-09-01 --tag final --drop tfidf_prof,tfidf_rprof,tfidf_max
```
LightGBM parameters are in `outputs/final_config.json` (seed 0, `deterministic`, `force_row_wise`, 4 threads).
Retraining takes about 3 minutes once the cache exists (4.4 million rows, 66 cutoffs).
**Retraining does not give the same bytes.** Checked on 11 Dec 2026 (Linux x86_64, versions of step 1): the retrained
model has a different SHA-256 than the committed one, although the parameters, seed and training cutoffs are the same.
As a reproducibility check only, the retrained model was scored on the official users: nDCG@10 0.07180 against 0.07153
for the submitted model (difference 0.0003, far inside the bootstrap interval of about ±0.004); 46% of the 10,000 rows
are identical. The cause was not isolated; the first trees already differ, which points to last-digit differences in
float32 features between the two cache builds. The submitted model was not replaced: the committed
`outputs/gbm_final_2021-09-01.txt` (hash frozen on 4 Dec) is the model of record.

## 3. Re-create the Qwen asset vectors (optional; the vectors are committed)

```bash
pip install -r llm/requirements-encoder.txt
python3 llm/encode_assets.py             # reads emb/asset_texts.json, writes emb/llm.npz and emb/llm_manifest.json
```
Model `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`; float16; batch 8;
at most 128 tokens; mean of the last hidden states over the attention mask. The original run: Apple M3 Pro, device
`mps`, Python 3.13.1, torch 2.11.0, transformers 4.57.6, tokenizers 0.22.2, 159 s for 833 texts. Full record:
`emb/llm_environment.json`. The script loads the model from the local Hugging Face cache (`local_files_only=True`),
so download that revision first.

## 4. Course baselines (not our code)

`outputs/avito/baseline_predictions.csv` holds the predictions of the eight course methods for the same 1,000 users
(four classical baselines, the two Encoder variants, the LLM Ranker and its candidate order). They were produced by
the scripts of the course package; the Ranker ran on the course server (RTX 3080 Ti, bfloat16, 1,620 s,
`outputs/avito/ranker_runtime.json`). Score one of them with
`avito_final_evaluate.py --predictions outputs/avito/baseline_predictions.csv --method llmrank`.

## Known limits

- **Qwen vectors are not bit-reproducible across hardware.** float16 on `mps` gives slightly different last digits
  than `cuda` or `cpu`. The committed `emb/llm.npz` is therefore the frozen artifact (its hash is checked before every
  run); step 3 reproduces the procedure, not the bytes.
- **Package versions of the encoder run were not logged by the run itself.** They were read on 11 Dec 2026 from the
  virtual environment the run script used; that environment was installed on 18 Nov 2026 and not changed afterwards.
- **The ranker is not bit-reproducible by retraining** (step 2): same procedure and score within 0.0003, different bytes.
- **Predictions are byte-identical only in the environment of step 1.** On another platform a different order of
  floating-point operations can swap near-tied items. Observed once: the earlier development run on the FKN package
  scored 0.07265 on macOS arm64 and 0.07247 when regenerated on Linux x86_64. The official AVITO file was generated
  and regenerated on Linux x86_64 only.
- **scikit-learn is needed only to rebuild `emb/tfidf_counts.npz`** (`text.py`, `CountVectorizer`), the input of the report-only TF-IDF
  control. The counts are committed; the scikit-learn version used to build them was not recorded.
- **Not committed:** FAR-Trans data, the course package, the feature cache, development-cutoff models, raw Ranker
  generations (16 MB), AI-session logs.
- **Teammates' studies** (`members/kranina/final_ppr`, `members/kodzaeva/final_cf`) are documented in their own
  READMEs and are pinned to commit `6eb3e29`; their numbers in the paper are quoted, not recomputed here.
