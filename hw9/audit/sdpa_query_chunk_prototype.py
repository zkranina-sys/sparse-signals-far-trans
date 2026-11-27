"""CPU-tested resource prototype; NOT part of the executed model pipeline.

Only query rows are sliced. Keys/values and each row's original mask are kept.
This does not promise bitwise equivalence between different attention kernels.
"""
from __future__ import annotations


def make_query_chunked_sdpa(torch, original, chunk_size=128):
    if chunk_size < 1:
        raise ValueError("Require positive query chunk size")

    def attention(query, key, value, attn_mask=None, dropout_p=0.0,
                  is_causal=False, *, scale=None, enable_gqa=False):
        common = {"dropout_p": dropout_p, "scale": scale, "enable_gqa": enable_gqa}
        nq, nk = query.shape[-2], key.shape[-2]
        # Preserve original behavior for stochastic attention or unsupported
        # mask combinations instead of changing RNG/error semantics.
        if (nq <= chunk_size or dropout_p != 0 or
                (is_causal and attn_mask is not None) or
                (attn_mask is not None and (attn_mask.ndim < 2 or
                 attn_mask.shape[-2] not in (1, nq)))):
            return original(query, key, value, attn_mask=attn_mask,
                            is_causal=is_causal, **common)
        result = []
        for start in range(0, nq, chunk_size):
            end = min(start + chunk_size, nq)
            mask = attn_mask
            if is_causal:
                # Original SDPA's upper-left causal mask uses global query-row
                # coordinates. Restarting an is_causal=True mask for each
                # chunk would incorrectly hide earlier keys.
                q_rows = torch.arange(start, end, device=query.device)
                k_rows = torch.arange(nk, device=query.device)
                mask = k_rows.unsqueeze(0) <= q_rows.unsqueeze(1)
            elif mask is not None and mask.shape[-2] != 1:
                mask = mask[..., start:end, :]
            result.append(original(query[..., start:end, :], key, value,
                                   attn_mask=mask, is_causal=False, **common))
        return torch.cat(result, dim=-2)

    return attention


def cpu_equivalence_check():
    import hashlib
    import json
    from pathlib import Path
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(42)
    original = torch.nn.functional.scaled_dot_product_attention
    chunked = make_query_chunked_sdpa(torch, original, chunk_size=7)
    cases = []
    for dtype in (torch.float32, torch.float16):
        for nq, nk in ((19, 19), (19, 31)):
            for gqa in (False, True):
                q = torch.randn(2, 4, nq, 8, dtype=dtype)
                k = torch.randn(2, 2 if gqa else 4, nk, 8, dtype=dtype)
                v = torch.randn_like(k)
                bool_mask = torch.rand(nq, nk) > 0.3
                bool_mask[:, 0] = True
                additive = torch.zeros(nq, nk, dtype=dtype).masked_fill(~bool_mask, float("-inf"))
                broadcast = torch.ones(2, 1, 1, nk, dtype=torch.bool)
                broadcast[..., -3:] = False
                options = (("unmasked", None, False), ("causal", None, True),
                           ("bool", bool_mask, False), ("additive", additive, False),
                           ("broadcast", broadcast, False))
                for name, mask, causal in options:
                    kwargs = {"attn_mask": mask, "is_causal": causal,
                              "dropout_p": 0.0, "scale": 0.37, "enable_gqa": gqa}
                    expected = original(q, k, v, **kwargs)
                    actual = chunked(q, k, v, **kwargs)
                    error = float((actual - expected).abs().max())
                    tolerance = 2e-6 if dtype == torch.float32 else 0.002
                    if not torch.allclose(actual, expected, atol=tolerance, rtol=tolerance):
                        raise AssertionError((dtype, nq, nk, gqa, name, error))
                    cases.append({"dtype": str(dtype), "queries": nq, "keys": nk,
                                  "gqa": gqa, "mask": name, "max_absolute_error": error})
    path = Path(__file__).resolve()
    receipt = {"status": "passed_cpu_equivalence_checks_only", "model_called": False,
               "gpu_used": False, "torch": torch.__version__, "cases": len(cases),
               "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "max_float32_error": max(c["max_absolute_error"] for c in cases if c["dtype"] == "torch.float32"),
               "max_float16_error": max(c["max_absolute_error"] for c in cases if c["dtype"] == "torch.float16"),
               "case_details": cases,
               "limitations": ["Prototype not installed in any model run by this check.",
                               "Checks mathematical row/mask equivalence on CPU; no bitwise MPS/backend guarantee.",
                               "Any use in model execution requires an explicit recorded runtime amendment."]}
    output = path.with_suffix(".json")
    if output.exists():
        raise FileExistsError("Preserve previous receipt")
    output.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "case_details"}))


if __name__ == "__main__":
    cpu_equivalence_check()
