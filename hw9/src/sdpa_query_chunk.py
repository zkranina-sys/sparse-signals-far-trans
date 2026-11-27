"""Query-row SDPA resource helper; CPU proof retained in hw9/audit.

Keys, values, row masks and generation arguments are preserved. Runtime use
requires the per-output/cache policy enforced by resource_chunk_sdpa.py.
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


def install_query_chunking(torch, chunk_size=128):
    """Install attention only; return JSON-safe metadata with live counters."""
    import hashlib
    from pathlib import Path
    original = torch.nn.functional.scaled_dot_product_attention
    existing = getattr(original, '_hw9_query_chunking', None)
    if existing is not None:
        if existing['query_chunk_size'] != chunk_size:
            raise ValueError('Different query policy already installed; use a fresh process')
        return existing
    counts = {'attention_calls': 0, 'underlying_sdpa_calls': 0,
              'chunked_attention_calls': 0, 'maximum_query_rows': 0}

    def counted_original(*args, **kwargs):
        counts['underlying_sdpa_calls'] += 1
        return original(*args, **kwargs)

    attention = make_query_chunked_sdpa(torch, counted_original, chunk_size)

    def observed(query, *args, **kwargs):
        counts['attention_calls'] += 1
        counts['maximum_query_rows'] = max(counts['maximum_query_rows'], int(query.shape[-2]))
        before = counts['underlying_sdpa_calls']
        output = attention(query, *args, **kwargs)
        counts['chunked_attention_calls'] += counts['underlying_sdpa_calls'] - before > 1
        return output

    metadata = {'query_chunk_size': chunk_size,
                'helper_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'counters': counts}
    observed._hw9_query_chunking = metadata
    torch.nn.functional.scaled_dot_product_attention = observed
    return metadata
