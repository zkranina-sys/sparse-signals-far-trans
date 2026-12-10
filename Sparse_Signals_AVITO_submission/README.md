# Sparse Signals — AVITO final submission

Team Sparse Signals (Maria Kodzaeva, Zlata Kranina, Vladislav Kutranov), LLM4Rec, HSE University, 10 December 2026.

## Contents
| File | What it is |
|---|---|
| `predictions.csv` | Final method `gbm_qwen_asset_encoder`, 10,000 rows (1,000 official AVITO users × 10). Header `method,user_id,rank,ISIN`. SHA-256 e184e5d7356e936c5de81284c17213a5d48d34936e4e479db97139a58e95ec2f. Official evaluator: all-user nDCG@10 = 0.07152711071203341. |
| `Sparse_Signals_AVITO_Final_Report_EN.pdf` | Short paper: question & prior work, method & protocol, results & ablation (official vs development separated), failure case, limitations, reproduction, credit, AI-use disclosure. |
| `code/` | All final code, the frozen LightGBM model, two report-only control models, Qwen asset vectors, AVITO run metrics, and `code/README.md` with the exact run command, model revision, dependencies and fallback counts. |

## Headline result (1,000 official AVITO users, 149 with purchases)
| Method | nDCG@10, all 1,000 |
|---|---|
| **gbm_qwen_asset_encoder (submitted)** | **0.07153** |
| Course LLM Encoder (performance target) | 0.06526 |
| Latest Buy | 0.06558 |

Submitted − course LLM Encoder: +0.0063 [+0.0021; +0.0107], p = 0.033 → the required target (beat the Encoder) is met. Ablation: the LLM features add nothing measurable; the gain comes from the LightGBM reranker over behaviour features.

## Reproduce
From `code/`, with `../Data FAR-Trans/` (FAR-Trans CSVs) and `../FAR_Trans_AVITO_Final/` next to it:
```
python3 run_avito.py final
python3 ../FAR_Trans_AVITO_Final/avito_final_evaluate.py --data-dir "../Data FAR-Trans" --predictions outputs/avito/predictions.csv
```

## Registered repository
github.com/elebrane/ML-RS-Project-vladislav-kutranov, folder `final_method/` (branch `main`); also in the team repo `zkranina-sys/sparse-signals-far-trans` under `members/kutranov/`.

## Note on the course LLM Ranker
The supplied `ranker.py` (Qwen3-1.7B) did not finish on the available Mac (float32 off CUDA → swap). A CUDA run is planned; its result will be reported at the defence if available. This does not affect the submission: the only performance target is beating the Encoder, which is met.
