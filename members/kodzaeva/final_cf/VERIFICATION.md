# Reproducing independent verification

The public repository includes independent verification code and aggregate verification outcomes.
It intentionally does not include individual financial histories, customer identifiers, per-user
predictions, raw responses, LLM cache, model tensors, or licensed datasets. Public aggregates alone
cannot reproduce raw-transaction verification. README lists private evidence locations as plain text,
not links to files unavailable on GitHub.

## AVITO1000

`verify_avito.py` is the independent script used for the official experiment, with path-configuration
options added for portability only. No metric, scorer, parser, bootstrap, model or experimental
parameter was changed. Its verified predecessor remains unmodified in local outputs/avito1000/.
The script imports stdlib and NumPy, not Qwen or the existing evaluator/scorer/parser.
It recomputes truth, nDCG, CF formulas, fallback checks, bootstrap and diagnostics from saved evidence;
it never performs model inference. Running it is optional and was not repeated for publication.

Authorized holders must supply an intact private AVITO artifact directory containing package/protocol.json,
package/users.txt, input.json, preparation.json, C/D_predictions.csv, C/D_official_metrics.json,
run/{binding.json,responses.json,manifest.json,cache/}, and the four original FAR-Trans CSVs plus the
pinned local Qwen snapshot for file-hash checks. Preserve original input/binding bytes. `--data-dir`
lets the verifier read relocated datasets without editing those signed inputs. Source hashes require
the original experiment/dependency versions (team base6eb3e29, experiment releasee101d12).
Choose a new output directory:

```sh
CF=members/kodzaeva/final_cf
PYTHONDONTWRITEBYTECODE=1 "$CF/.venv/bin/python" "$CF/verify_avito.py" \
 --artifact-dir /path/to/private/avito1000 \
 --data-dir /path/to/FAR-Trans \
 --model-path /path/to/snapshots/aa8e72537993ba99e69dfaafa59ed015b17504d1 \
 --output /path/to/new/verification
```

Dependency setup is in README. Model files are hashed, not loaded for inference. Verification also
checks input/raw-response hashes, frozen source provenance, official dataset/user checksums and source
artifact immutability. Its output contains private per-user records and should not be published wholesale.

## HW9 development500

Use `verify_final.py` with `--workspace-root` and `--model-path`, the intact private historical outputs,
and archived original sources. `historical/README.md` explains original runner/cache compatibility.
Aggregate outputs are preserved under results/verification and results/hw9_500. No old experiment was
recomputed during official verification or publication. Public cohort reconstruction from an authorized
FAR-Trans copy uses make_config.py and results/protocol.json.
