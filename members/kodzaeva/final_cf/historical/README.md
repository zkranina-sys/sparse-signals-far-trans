# Original inference runner snapshot

user_encoder.py and hw9_encoder.py are byte-identical to the runner/helper that generated the
completed teaching100 and HW9-500 evidence. Their hashes match the original binding.json, unlike the
publication runner whose scope/telemetry were later corrected. No algorithm, prompt, decoding, or
fallback modifications are included here. Dependency versions must match the saved settings.

Static checks in analyze_subgroups.py confirm original input hash, both source hashes,160 completed
HW9-500 cache descriptors/keys/raw-response hashes. No runner or inference was executed for this check.
The private original input/run directory is preserved locally but is not publicly distributed.
A complete numerical rerun from aggregate-only public files still requires licensed data and model.

To replay existing cached responses without overwriting historical files, first verify all160 cache
records are present and versions/model match, then copy the complete private run directory to a NEW
path. Invoke this original runner with the UNCHANGED original input and the copied output directory:

```sh
# CF, QWEN_PYTHON, QWEN_MODEL are configured by the user.
test ! -e "$CF/outputs/d500_cached_replay"
cp -a "$CF/outputs/d500_run" "$CF/outputs/d500_cached_replay"
"$QWEN_PYTHON" "$CF/historical/user_encoder.py" \
 --input "$CF/outputs/d500_input.json" --output "$CF/outputs/d500_cached_replay" \
 --model-path "$QWEN_MODEL" --full
```

With the verified complete cache this performs160 cache hits and no model loading/generation. If any
cache is missing or modified, stop: the original runner has no cache-only flag and could generate.
Keep original run directories immutable; the replay command writes only to its copied directory.
