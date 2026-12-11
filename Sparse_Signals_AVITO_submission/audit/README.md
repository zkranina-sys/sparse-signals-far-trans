# Independent AVITO submission audit

The saved audit verifies the immutable submitted CSV (`gbm_qwen_asset_encoder`) against the supplied AVITO protocol and FAR-Trans source data. It is an AI-assisted verification of saved predictions, not a retraining or proof of historical model selection. No raw customer data are included.

From `Sparse_Signals_AVITO_submission/`, with the authorized dataset and course package available locally:

```bash
python3 FAR_Trans_AVITO_Final/avito_final_evaluate.py \
  --data-dir 'Data FAR-Trans' --predictions predictions.csv
python3 audit/verify_avito_submission_independent.py \
  --data-dir 'Data FAR-Trans' --package FAR_Trans_AVITO_Final \
  --predictions predictions.csv
```

Expected SHA-256: `e184e5d7356e936c5de81284c17213a5d48d34936e4e479db97139a58e95ec2f`.
Expected all-user nDCG@10: `0.07152711071203341`; 1,000 users, 149 nonempty, 10,000 rows, 785 eligible assets. The verifier checks the source hashes, user-list hash and complete distinct eligible Top-10s. It does not check model file hashes or historical freezing; those are separate checks. Evidence snapshot: `5fb085641742e3feb17342ec7e55ff60274bf2ca`.

`AVITO_evaluator_recheck.json` contains the saved course-evaluator output; `AVITO_submission_verification.json` contains the comparison with the separate standard-library verifier. Do not publish the source dataset or private logs. The preceding two JSON files concern the submitted model; the separate baseline audit below includes the Course LLM Ranker.

## Independent verification of all eight baseline methods

Evidence snapshot: `37ac42277ac8b77c99998a73c4f91e73795e9dab`. The eight-method export is at `../final/outputs/avito/baseline_predictions.csv` relative to the canonical submission directory. It contains 80,000 rows, separate from the immutable 10,000-row team submission. Do not copy it over the official CSV. It is not necessary to rerun inference.

From `Sparse_Signals_AVITO_submission/`, using Python 3.10+ and NumPy, with the authorized FAR-Trans data and extracted official AVITO package available:

```bash
python3 audit/verify_avito_baselines.py \
  --data-dir 'Data FAR-Trans' --package FAR_Trans_AVITO_Final \
  --baselines ../final/outputs/avito/baseline_predictions.csv \
  --predictions predictions.csv --output /tmp/avito_baseline_recheck.json
```

Keep the original `AVITO_baseline_verification.json` unchanged. The script expects the saved `avito_report.json`, `ranker_eval.json`, and `ranker_metrics.json` next to the baseline CSV. It checks all nine methods against the protocol and reference scores, separately invokes the official evaluator, and runs an ordinary paired user bootstrap (20,000 draws, seed 42). The scoring implementation reconstructs truth from the raw transactions independently; the evaluator subprocess is a separate cross-check. The script uses NumPy for bootstrap. Do not use Python's optimized `-O` mode, which disables its assertions.

The combined CSV SHA-256 is `8bec91e5a6faa570ab992a141526fd2917bbe8a3297bbca0fd96f964e639b910`. The original six-method Ranker-run hash was `5a87a6ae637f923e530cedc92b7c41258903dc3f534e2393ca0ecf05b8ec215f`. Neither the combined file nor the mechanically filtered six-method subset matches the original hash; byte identity is not established. The published predictions do independently reproduce the stored evaluator metrics for every method to 1e-12 tolerance. The candidate_order_first10 and cbf lists coincide for every user. These checks cover saved outputs, not regeneration or historical model selection. No model selection, training or inference was performed for this audit.


## V7 — independent verification of all 11 methods (preferred audit)

This extends the previous audits to both report-only LightGBM controls (`ctrl.csv`, `none.csv`). All 110,000 saved prediction rows were independently scored from the four FAR-Trans source CSVs and cross-checked with the official evaluator. All stored metrics agree within 1e-12; source hashes, user-list hash, both control manifest hashes and ten frozen file hashes pass. There are 1,000 users, 149 nonempty truth sets and 785 eligible assets. No inference or retraining was performed.

From `Sparse_Signals_AVITO_submission/`:

```bash
python3 audit/verify_avito_all_methods.py \
  --data-dir 'Data FAR-Trans' --package FAR_Trans_AVITO_Final \
  --baselines ../final/outputs/avito/baseline_predictions.csv \
  --predictions predictions.csv --output /tmp/avito_all_methods_recheck.json
```

Python 3 and NumPy are required. The script locates `ctrl.csv`, `none.csv`, `run_ctrl.json`, `run_none.json`, `avito_report.json`, `ranker_eval.json`, `ranker_metrics.json` alongside the baseline CSV and verifies the canonical `code/` directory next to `predictions.csv`. Do not run with `python -O`. Keep the older JSONs as historical evidence. The V7 output is `AVITO_all_methods_verification.json`. The ordinary paired user bootstrap (20,000 draws, seed 42, unadjusted percentile intervals) is separate from the stored Poisson bootstrap. Neither method proves equivalence. The original six-method Ranker export's byte identity is still unestablished. Do not publish raw data, private logs, or new user-level evidence without authorization.
