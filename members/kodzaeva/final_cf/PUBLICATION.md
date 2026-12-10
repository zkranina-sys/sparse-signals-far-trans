# Publication boundary

No customer-level evidence is included in the proposed commit. All original local artifacts remain
unchanged under ignored outputs/, including teaching100, HW9-500, cache migration, individual
predictions/weights, raw responses, three manual cases and independent verification. The old source
snapshots needed to interpret their hashes remain in outputs/source_before_publication/.

Public results/ files are compact aggregate copies. Manifest copies omit selected customer IDs;
the original manifest SHA256 and scope correction are recorded separately. No original manifest is edited.
Public reproduction reconstructs the precise cohorts using local licensed data and ordered-ID hashes.
Raw datasets, model weights, virtual environments, identity-bearing configs, logs and customer records
are not authorized for public redistribution here. Their absence does not prevent rerunning from
user-supplied data/model, but aggregate files alone cannot reproduce private per-user evidence.

Future-only maintenance: scope follows config, request cache-hit telemetry corrected, Qwen executable/model
locations are explicit environment variables. Changing the runner changes its source hash, so historical
caches must use archived sources or a separately verified migration; never rewrite their bindings silently.
No scorer, prompt, decoding parameters, fallback decisions or numerical results were changed.

Exact proposed paths: COMMIT_FILES.txt (repository-relative). Nothing is staged or committed.
The current checkout is detached at the pinned team commit; create a new branch before staging.
The branch name's availability on the remote was not re-audited. Coordinate with the team before merge.
