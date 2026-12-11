# FINAL DEFENCE SUBMISSION — start here

Team **Sparse Signals** (Maria Kodzaeva, Zlata Kranina, Vladislav Kutranov), LLM4Rec, HSE University.

This file tells a reader (human or automated reviewer) which files in this repository belong to the
**final defence submission** (AVITO cohort) and which are earlier individual homework.

## 1. What is the final submission

| Item | Location |
|---|---|
| Submitted method | `gbm_qwen_asset_encoder` — LightGBM lambdarank reranker over 56 past-only behaviour features + 3 similarity features from a Qwen3-4B-Instruct-2507 encoder of asset descriptions (LLM role: Encoder) |
| **All final code** | [`final/`](final/) — everything under this folder, and nothing outside it, is the final method |
| **Official predictions** | [`final/outputs/predictions.csv`](final/outputs/predictions.csv) — 10,000 rows (1,000 AVITO users × 10), one method, SHA-256 `e184e5d7356e936c5de81284c17213a5d48d34936e4e479db97139a58e95ec2f` |
| Evaluator metrics | [`final/outputs/avito/avito_report.json`](final/outputs/avito/avito_report.json) — all scores and paired comparisons on the 1,000 official users |
| Frozen configuration | [`final/outputs/final_config.json`](final/outputs/final_config.json) — features, parameters, hashes of code, vectors and model; written before the official run |
| Final model | [`final/outputs/gbm_final_2021-09-01.txt`](final/outputs/gbm_final_2021-09-01.txt) |
| LLM asset vectors | [`final/emb/llm.npz`](final/emb/llm.npz), manifest [`final/emb/llm_manifest.json`](final/emb/llm_manifest.json) |
| README with commands | [`final/README.md`](final/README.md) |
| Reproducibility | [`final/REPRODUCIBILITY.md`](final/REPRODUCIBILITY.md), [`final/verify.py`](final/verify.py), [`final/requirements.txt`](final/requirements.txt) |
| Course baseline predictions | [`final/outputs/avito/baseline_predictions.csv`](final/outputs/avito/baseline_predictions.csv) — 8 course methods × 10,000 rows, including the LLM Encoder and the LLM Ranker |
| **Paper (PDF)** | [`final/report/Sparse_Signals_AVITO_Final_Report_EN.pdf`](final/report/Sparse_Signals_AVITO_Final_Report_EN.pdf) — team paper (merged version of 11 Dec): research question and decision rule, protocol, submitted method and official results, the three members' studies (sections 4–6), failure case, limitations, reproducibility and credit (section 7). HTML source next to it |
| Supplementary appendix (PDF) | [`final/report/Sparse_Signals_AVITO_Appendix_EN.pdf`](final/report/Sparse_Signals_AVITO_Appendix_EN.pdf) — separate file: the 59 input fields (Appendix A) and a worked encoder example (Appendix B) |

## 2. Official result (package `FAR_Trans_AVITO_Final_vF`, cutoff 2021-09-01, 60-day window, 1,000 users, 149 with purchases)

| Method | nDCG@10, all 1,000 | nDCG@10, 149 with purchases |
|---|---:|---:|
| **Submitted: reranker + Qwen encoder** | **0.07152711071203341** | **0.4800** |
| Report-only control: reranker + TF-IDF | 0.07278 | 0.4885 |
| Report-only ablation: reranker, no text | 0.07110 | 0.4772 |
| Latest buy | 0.06558 | 0.4401 |
| Course LLM Encoder (performance target) | 0.06526 | 0.4380 |
| Latest buy or sell | 0.06427 | 0.4313 |
| CBF | 0.03208 | 0.2153 |
| Popularity | 0.02080 | 0.1396 |
| Course LLM Ranker (Qwen3-1.7B, 50 CBF candidates, supplied `ranker.py`) | 0.03407473475782592 | 0.2287 |
| Ranker control: original order of the same candidates | 0.03208 | 0.2153 |

- The only performance target is to beat the course LLM Encoder: submitted − Encoder = **+0.0063 [+0.0021; +0.0107], sign-test p = 0.033** — met.
- Invalid outputs: **0**. Fallbacks: **0** (the LLM generates no text at recommendation time).
- Course LLM Ranker reference: submitted − Ranker = +0.0375 [+0.0284; +0.0473], p < 0.001; Ranker − original candidate order = +0.0020 [−0.0015; +0.0056]. Run on an NVIDIA RTX 3080 Ti (bfloat16, 1,620 s); 278 of 1,000 outputs invalid, served by the script's fallback. Evidence: `final/outputs/avito/ranker_metrics.json`, `ranker_eval.json`, `ranker_runtime.json`.
- The LLM features do not explain the gain: submitted − TF-IDF control = −0.0013 [−0.0035; +0.0010]; submitted − no text = +0.0004 [−0.0018; +0.0027]. The gain over the baselines comes from the learned reranker.
- Recommendation generation for 1,000 users: **6.8 s**. The configuration was frozen before the run and scored once.
- An earlier run on the `FAR_Trans_FKN_Final` package (500 other users, 0.0726) is development evidence, reported in the paper.

## 3. Reproduce the final predictions

Model: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`, fp16, mean of last
hidden states. Dependencies: Python 3.13, numpy 2.5.3, pandas 3.0.5, lightgbm 4.7.0 (`final/requirements.txt`);
scikit-learn only to rebuild the committed TF-IDF control counts (version not recorded);
torch 2.11.0 + transformers 4.57.6 for the encoder only (`final/llm/requirements-encoder.txt`,
`final/emb/llm_environment.json`). Full instructions and known limits: [`final/REPRODUCIBILITY.md`](final/REPRODUCIBILITY.md). Data: FAR-Trans from https://researchdata.gla.ac.uk/1658/ in `../Data FAR-Trans`, course package in
`../FAR_Trans_AVITO_Final` (neither is committed). Run environment of the official AVITO run: Python 3.13.18,
lightgbm 4.7.0, numpy 2.5.3, pandas 3.0.5.

```bash
cd final
python3 verify.py                                 # hashes of frozen files and of the submitted predictions; no data needed
python3 run_avito.py final                        # -> outputs/avito/predictions.csv (and copy outputs/predictions.csv)
python3 ../FAR_Trans_AVITO_Final/avito_final_evaluate.py --data-dir "../Data FAR-Trans" --predictions outputs/predictions.csv
```
Retraining from scratch (model already committed): `build_cache.py`, then
`gbm.py train --val 2021-09-01 --tag final --drop tfidf_prof,tfidf_rprof,tfidf_max`; Qwen vectors via `llm/encode_assets.py`.

## 4. Map of `final/`

| Path | Role in the final submission |
|---|---|
| `protocol.py`, `features.py`, `text.py`, `build_cache.py`, `gbm.py`, `rules.py`, `run_official.py`, `run_avito.py` | **Core pipeline** that produces `predictions.csv` |
| `tests/test_no_future.py` | Leakage test: features unchanged after deleting rows dated on or after the cutoff |
| `emb/`, `llm/encode_assets.py` | LLM asset encoder: texts, vectors, manifest |
| `outputs/predictions.csv`, `outputs/avito/`, `final_config.json`, `gbm_final_*.txt` | **Submitted artefacts** and AVITO metrics |
| `outputs/gbm_ctrl_*`, `gbm_none_*`, `outputs/avito/ctrl.csv`, `none.csv` | Report-only controls (TF-IDF, no text) |
| `report/` | Team AVITO paper (PDF), supplementary appendix (PDF) and their HTML sources |

## 5. What is NOT the final submission

| Location | What it is |
|---|---|
| `members/kutranov/hw1`, `hw2`, `hw3` | Kutranov's individual homework for Sessions 1–3. Development studies, cited in the paper |
| `members/kutranov/final_avito` | Earlier copy (10 Dec) of the AVITO final run in Kutranov's member folder; `final/` is the current version |
| `Sparse_Signals_AVITO_submission/` | Snapshot of the same submission uploaded on 10 Dec (same `predictions.csv`); `final/` is the current version |
| `members/kranina/hw2`, `hw3`, `final_ppr` | Kranina's studies: attribute-inference Item Encoder; PPR candidate generator with Qwen edges (paper section 5) |
| `members/kodzaeva/`, `members/kodzaeva/final_cf` | Kodzaeva's studies: LLM history re-weighting User Encoder, incl. its own official AVITO-1,000 comparison C/D (paper section 4) |

Only Kodzaeva's C/D comparison was also run on the official AVITO set (as an individual study, not as the team submission); the other studies are development evidence.

## 6. Contributions

- **Vladislav Kutranov** — submitted method (`final/`), AVITO official run, final LLM-interpretation and news study, news-ranker and prompt-rules experiments.
- **Zlata Kranina** — team repository and theme; attribute-inference study and PPR candidate-generator study (`members/kranina/`).
- **Maria Kodzaeva** — LLM history re-weighting study with matched numeric control, official AVITO-1,000 run and independent verification (`members/kodzaeva/final_cf`); common control and baseline accounting.

AI assistance (Claude, OpenCode/Codex) is disclosed in the paper. FAR-Trans data and AI-session logs are not committed.
