# AVITO Final Project Feedback - Sparse Signals

Feedback on the reviewed draft or repository evidence, not a grade or defence decision.

**C1 - What the result supports.** On the reviewed FKN run, your trained pipeline beat Latest Buy (0.0726 vs 0.0642), but the matched TF-IDF and no-text variants scored 0.0730 and 0.0731. Lead with the pipeline result; the matched comparison does not show added value from Qwen embeddings. Cached embeddings count as an Encoder intervention, but the supplied course Encoder is not the matched control for that claim.

**C2 - What to make verifiable.** The reviewed archive identifies the prediction file, evaluator result and commit `d4816e7`. Explain in the reproduction instructions that `gbm.py train --val 2021-09-01` sets the prediction cutoff and that the pinned code fits on completed pre-cutoff label windows, not September outcomes. Preserve the individual evidence links and point to the exact AVITO submission file.

## Final submission

Freeze your method on development data. Use the official AVITO 1,000-user package, report all-user nDCG@10 as primary, and label development and FKN scores separately. Report the four classical baselines and **both supplied LLM references: Encoder and Ranker**. The only performance target is to beat the supplied LLM Encoder on unrounded all-user nDCG@10. You do not need to beat the Ranker, Latest Buy, or Latest Buy or Sell. If your method falls short of the Encoder, report the shortfall. Also include the matched control for your claim. Link the exact commit, settings, submitted CSV and evaluator output. In Credit, link evidence of each member's completed contribution.
