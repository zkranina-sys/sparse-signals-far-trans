# Sparse Signals — FAR-Trans AVITO

LLM4Rec (HSE, AVITO) — Filling the Gaps: Where LLMs Improve a Repeat-Purchase Recommender on FAR-Trans.

**Team:** Maria Kodzaeva, Zlata Kranina, Vladislav Kutranov.

## Final AVITO submission — December 10, 2026

The current final submission is available in [Sparse_Signals_AVITO_submission/](Sparse_Signals_AVITO_submission/).

- [Final research paper (PDF)](Sparse_Signals_AVITO_submission/Sparse_Signals_AVITO_Final_Report_EN.pdf)
- [Official predictions.csv](Sparse_Signals_AVITO_submission/predictions.csv)
- [Source code and model artifacts](Sparse_Signals_AVITO_submission/code/)
- [Reproducibility instructions](Sparse_Signals_AVITO_submission/README.md)

### Final benchmark result

- Method: `gbm_qwen_asset_encoder`
- Official AVITO evaluation: 1,000 users
- Recommendations: 10 per user
- Total predictions: 10,000
- Official all-user nDCG@10: **0.07152711071203341**

## Individual research contributions

- [Maria Kodzaeva](members/kodzaeva/) — Repeat-aware Collaborative Filtering, LLM User Encoder, official AVITO evaluation and independent verification.
- [Zlata Kranina](members/kranina/) — Personalized PageRank, LLM asset embeddings, candidate generation and controlled experiments.
- [Vladislav Kutranov](members/kutranov/) — LightGBM ranking, Qwen Asset Encoder, final model and official benchmark evaluation.

Individual homework and research materials are preserved under `members/`.

## Previous project materials

Earlier reports and predictions are retained for reference. For the current official AVITO submission, please use the files in `Sparse_Signals_AVITO_submission/` linked above.
