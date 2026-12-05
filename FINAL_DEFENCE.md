# FINAL DEFENCE SUBMISSION — start here

Team **Sparse Signals** (Maria Kodzaeva, Zlata Kranina, Vladislav Kutranov), LLM4Rec, HSE University.

This file tells a reader (human or automated reviewer) which files in this repository belong to the
**final defence submission** and which are earlier individual homework.

## 1. What is the final submission

| Item | Location |
|---|---|
| Submitted method | `gbm_qwen_asset_encoder` — LightGBM lambdarank reranker over 56 past-only behaviour features + 3 similarity features from a Qwen3-4B-Instruct-2507 encoder of asset descriptions (LLM role: Encoder) |
| **All final code** | [`final/`](final/) — everything under this folder, and nothing outside it, is the final method |
| **Official predictions** | [`final/outputs/predictions.csv`](final/outputs/predictions.csv) — 5,000 rows, one method, SHA-256 `2f4fe216a95636f225ab4487f5392a3eb031ea603ba7160df6f551c1123232eb` |
| Evaluator output | [`final/outputs/official_metrics.json`](final/outputs/official_metrics.json) |
| Frozen configuration | [`final/outputs/final_config.json`](final/outputs/final_config.json) — features, parameters, hashes of code, vectors and model; written before the official run |
| Final model | [`final/outputs/gbm_final_2021-09-01.txt`](final/outputs/gbm_final_2021-09-01.txt) |
| LLM asset vectors | [`final/emb/llm.npz`](final/emb/llm.npz), manifest [`final/emb/llm_manifest.json`](final/emb/llm_manifest.json) |
| README with commands | [`final/README.md`](final/README.md) |
| **Paper (PDF)** | [`final/report/Sparse_Signals_Team_Final_Report_EN.pdf`](final/report/Sparse_Signals_Team_Final_Report_EN.pdf) — A4, 6 pages of main text plus references and Appendices A–D; includes the paperreview.ai token. Extended version with appendices A–J: [`final/report/Sparse_Signals_Team_Final_Report_EN_extended.pdf`](final/report/Sparse_Signals_Team_Final_Report_EN_extended.pdf) |

## 2. Official result (package `FAR_Trans_FKN_Final`, cutoff 2021-09-01, 60-day window, 500 users)

| Method | nDCG@10, all 500 | nDCG@10, 71 with purchases |
|---|---:|---:|
| **Submitted: reranker + Qwen encoder** | **0.07264851724621758** | **0.5116** |
| Report-only control: reranker + TF-IDF | 0.0730 | 0.5138 |
| Report-only ablation: reranker, no text | 0.0731 | 0.5144 |
| Latest buy | 0.0642 | 0.4523 |
| Latest buy or sell | 0.0619 | 0.4358 |
| Course LLM Encoder (package reference, not rerun) | 0.0485 | 0.3416 |
| CBF | 0.0351 | 0.2475 |
| Course LLM Ranker (package reference, not rerun) | 0.0350 | 0.2467 |
| Popularity | 0.0201 | 0.1413 |

- Invalid outputs: **0**. Fallbacks: **0** (the LLM generates no text at recommendation time; no fallback rule is needed).
- Recommendation generation for 500 users: **4.7 s** end to end. Training: 58 s (reported separately).
  Asset encoding: 159 s, once, cached. Candidate tables: about 5 min, once, cached.
- The LLM features do not explain the gain: submitted − TF-IDF control = −0.0003 [−0.0033; +0.0025].
  The gain over the baselines comes from the learned reranker. This is stated in the paper.
- The official set was scored once, after the configuration was frozen. The two report-only rows were
  computed afterwards for the paper and did not influence the submission.

## 3. Reproduce the final predictions

Model: `Qwen/Qwen3-4B-Instruct-2507`, revision `cdbee75f17c01a7cc42f958dc650907174af0554`, fp16, mean of last
hidden states. Dependencies: Python 3.10+, numpy 2.2.6, pandas 2.3.3, scikit-learn, lightgbm 4.7.0;
transformers + torch for the encoder only. Data: FAR-Trans from https://researchdata.gla.ac.uk/1658/
in `../Data FAR-Trans`, course package in `../FAR_Trans_FKN_Final` (neither is committed).

```bash
cd final
python3 text.py                                   # asset texts and TF-IDF counts
# llm/encode_assets.command (Mac, MPS): Qwen vectors -> emb/llm.npz (already committed)
export FINAL_CACHE=/path/to/cache && python3 build_cache.py   # repeat until CACHE_DONE
python3 gbm.py train --val 2021-09-01 --tag final --drop tfidf_prof,tfidf_rprof,tfidf_max
python3 run_official.py predict                   # -> outputs/predictions.csv
python3 ../FAR_Trans_FKN_Final/fkn_final_evaluate.py --data-dir "../Data FAR-Trans" --predictions outputs/predictions.csv
```

## 4. Map of `final/`

| Path | Role in the final submission |
|---|---|
| `protocol.py`, `features.py`, `text.py`, `build_cache.py`, `gbm.py`, `run_official.py` | **Core pipeline** that produces `predictions.csv` |
| `tests/test_no_future.py` | Leakage test: features unchanged after deleting rows dated on or after the cutoff |
| `emb/`, `llm/encode_assets.*` | LLM asset encoder: texts, vectors, manifest, run log |
| `outputs/predictions.csv`, `official_*.json`, `final_config.json`, `gbm_final_*.txt` | **Submitted artefacts** |
| `outputs/gbm_ctrl_*`, `gbm_none_*`, `report_*.csv` | Report-only controls (TF-IDF, no text) |
| `outputs/dev_*.json`, `per_user_*.npz` | Development results on five cutoffs (2021-03-01 … 2021-07-01) |
| `llm/rules_exp*`, `llm/rules_exp/` | Development study "reranker findings as prompt rules" (paper section 5); not part of the submitted method |
| `llm/make_examples.py`, `colab_llm.py`, `fkn_final_llm.ipynb`, `COLAB.md`, `blend.py`, `rules.py` | Abandoned QLoRA ranker and blending; **not used**, no results claimed |
| `news/` | Partial GDELT collection; **not used** in the submitted method |

## 5. What is NOT the final submission

| Location | What it is |
|---|---|
| `members/kutranov/hw1`, `hw2`, `hw3` | Kutranov's individual homework for Sessions 1–3 (research question; "Duet" hybrid; news ranker). Development studies, cited in paper sections 1 and 6 |
| `members/kranina/hw2`, `hw3` | Kranina's individual homework: attribute-inference Item Encoder (paper section 6) |
| `members/kodzaeva/`, `members/kodzaeva/hw2`; branch `codex/kodzaeva-hw9-completed` → `members/kodzaeva/hw3` | Kodzaeva's individual homework: history-weight User Encoder (paper section 6) |

None of the homework methods was run on the official set. They are development evidence only.

## 6. Contributions

- **Vladislav Kutranov** — submitted method (`final/`), official run, news-ranker study, prompt-rules experiment.
- **Zlata Kranina** — team repository and theme; attribute-inference study (`members/kranina/`).
- **Maria Kodzaeva** — common control and baseline accounting; history-weight study and independent audit (`members/kodzaeva/`).

AI assistance (Claude, OpenCode/Codex) is disclosed in the paper. FAR-Trans data and AI-session logs are not committed.
