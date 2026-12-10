"""The same-contract ops-transformer baseline for DenseMHAFwdOp."""


def ops_transformer_flash_attn(q, k, v):
    """Run one noncausal BF16 head and return the public FP32 output.

    The timed call includes BSND views, metadata generation, the device
    attention call and the BF16-to-FP32 output conversion.
    """
    from cann_ops_transformer.ops import flash_attn, flash_attn_metadata

    q_len, dim = q.shape
    kv_len = k.shape[0]
    layout = {"layout_q": "BSND", "layout_kv": "BSND", "layout_out": "BSND"}
    # CANN 9.1 takes a single head dimension for K and V. Newer schemas
    # allow an explicit value dimension; this operator uses 128 for both.
    metadata_kwargs = dict(layout)
    if any(arg.name == "head_dim_v" for arg in flash_attn_metadata.default._schema.arguments):
        metadata_kwargs["head_dim_v"] = dim
    metadata = flash_attn_metadata(
        num_heads_q=1,
        num_heads_kv=1,
        head_dim=dim,
        batch_size=1,
        max_seqlen_q=q_len,
        max_seqlen_kv=kv_len,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        **metadata_kwargs,
    )
    output, _ = flash_attn(
        q.view(1, q_len, 1, dim),
        k.view(1, kv_len, 1, dim),
        v.view(1, kv_len, 1, dim),
        metadata=metadata,
        softmax_scale=dim**-0.5,
        mask_mode=0,
        max_seqlen_q=q_len,
        max_seqlen_kv=kv_len,
        return_softmax_lse=False,
        **layout,
    )
    return output[0, :, 0, :].float()
