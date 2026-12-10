# sparse-signals-far-trans

> **FINAL SUBMISSION → [`Sparse_Signals_AVITO_submission/`](Sparse_Signals_AVITO_submission/)** (start with its [`README.md`](Sparse_Signals_AVITO_submission/README.md)).
> Official prediction file: [`Sparse_Signals_AVITO_submission/predictions.csv`](Sparse_Signals_AVITO_submission/predictions.csv). It has 10,000 rows (1,000 official AVITO users × 10) from the method `gbm_qwen_asset_encoder`. SHA-256 `e184e5d7356e936c5de81284c17213a5d48d34936e4e479db97139a58e95ec2f`.
> Report: [`Sparse_Signals_AVITO_Final_Report_EN.pdf`](Sparse_Signals_AVITO_submission/Sparse_Signals_AVITO_Final_Report_EN.pdf).

LLM4Rec (HSE, AVITO) — Filling the Gaps: Where LLMs Improve a Repeat-Purchase Recommender on FAR-Trans

## Official AVITO result (1,000 users, 149 with purchases)

| Method | nDCG@10, all users |
|---|---:|
| **gbm_qwen_asset_encoder (submitted)** | **0.0715271** |
| Course LLM Encoder (target) | 0.0652552 |
| Latest Buy | 0.0655802 |

Submitted − course LLM Encoder: +0.0063, 95% CI [+0.0021, +0.0107]. The target is met.

Matched controls (report only): TF-IDF text features 0.0727839, no text features 0.0710982. The LLM features add no measurable gain; the gain comes from the LightGBM reranker over behaviour features.

Source: [`code/outputs/avito/avito_report.json`](Sparse_Signals_AVITO_submission/code/outputs/avito/avito_report.json).

## Individual contributions

- **Maria Kodzaeva** — [`members/kodzaeva/`](members/kodzaeva/):
  - Session 1 study plan;
  - baseline evidence and reproduction;
  - final experiment: an LLM User Encoder reweighting purchase history for repeat-aware item CF, against a matched numerical control ([`final_cf/`](members/kodzaeva/final_cf/)).
- **Zlata Kranina** — [`members/kranina/`](members/kranina/):
  - attribute-inference Item Encoder (HW2–HW3);
  - final experiment: Personalized PageRank with LLM (Qwen) asset-similarity edges as a candidate generator, against a matched TF-IDF control ([`final_ppr/`](members/kranina/final_ppr/)).
- **Vladislav Kutranov** — [`members/kutranov/`](members/kutranov/):
  - Sessions 1–3 homework;
  - the final method `gbm_qwen_asset_encoder` and the official AVITO run ([`final_avito/`](members/kutranov/final_avito/)).

All three LLM checks reach the same conclusion: with a matched non-LLM control, the LLM representation brings no reliable improvement on FAR-Trans.

## Note on older files

`predictions.csv` in the repository root comes from the earlier run on the FKN package (500 users, SHA-256 `2f4fe216…`). It is **not** the final submission. The scripts in `members/kranina/final_ppr` and `members/kodzaeva/final_cf` are pinned to commit `6eb3e29`, where the former `final/` folder still exists.
