"""Post/pre transition between two residual stream layers."""

from collections.abc import Mapping
from typing import ClassVar

import torch

from tileops._kernels.kernel_base import Kernel, KernelInterface
from tileops._kernels.sequence_modeling.hyper_connection.call_spec import (
    HyperConnectionPostPreCall,
    HyperConnectionPostPreFwdInterface,
)
from tileops._kernels.sequence_modeling.hyper_connection.post_pre import (
    HyperConnectionPostPreKernel,
)
from tileops._ops.typed.op_base import Op
from tileops.backend import Target


class HyperConnectionPostPreFwdOp(Op):
    """The seam between two blocks of a manifold hyper-connection: block ``i``'s post mix,
    block ``i + 1``'s pre step on the streams it made, then that block's input RMSNorm.

    Per token, ``residual_out`` is ``HyperConnectionPostFwdOp`` of ``x``, ``residual`` and the
    two input mixes; ``post_mix``, ``comb_mix`` and the stream sum are
    ``HyperConnectionPreFwdOp`` of ``residual_out``; and ``layer_input`` is the stream sum
    RMS-normalized and scaled by ``norm_weight``, as ``RMSNormFwdOp`` computes it. The mixes
    are read and written in one dtype, ``float32`` (DeepSeek-V4-Flash) or ``bfloat16``
    (GLM-5.3-Flash, which rounds them before the post mix); ``bfloat16`` output mixes are the
    ``float32`` ones rounded once.

    A call of one or two tokens equals the three ops in turn bitwise. A longer call equals
    them bitwise but for ``layer_input``, whose squares are summed in another order than
    ``RMSNormFwdOp``'s, so an element can differ from it by one ``bfloat16`` rounding.

    Ascend preserves ordinary stream ordering. The PDL option is accepted
    for API compatibility and has no scheduling effect on this backend.
    """

    launch_parameters: ClassVar[tuple[str, ...]] = ("pdl",)
    injected_parameters: ClassVar[tuple[str, ...]] = launch_parameters
    kernel_types: ClassVar[Mapping[str, type[Kernel]]] = {
        "hyper_connection_post_pre": HyperConnectionPostPreKernel
    }
    interfaces: ClassVar[Mapping[str, type[KernelInterface]]] = {
        "hyper_connection_post_pre": HyperConnectionPostPreFwdInterface
    }

    def __init__(
        self,
        rms_eps: float,
        hc_pre_eps: float,
        hc_sinkhorn_eps: float,
        hc_post_mult_value: float,
        sinkhorn_repeat: int,
        norm_eps: float,
        *,
        target: Target = None,
        pdl: bool = False,
    ) -> None:
        """Build the op. Shapes are taken from each call.

        Args:
            rms_eps: Added to the streams' mean square before the root in the pre step.
            hc_pre_eps: Added to each pre weight.
            hc_sinkhorn_eps: Added to the softmax and to each normalization's divisor.
            hc_post_mult_value: Multiplies each post weight.
            sinkhorn_repeat: Sinkhorn iterations, the first one's row step being the softmax.
            norm_eps: Added to the stream sum's mean square before the root in the RMSNorm.
            target: Which set of kernels serves this op — a target name, ``BUILTIN``
                for the in-tree kernels, or ``None`` to decide from the input device.
            pdl: Request programmatic dependent launch where available.
        """
        self.rms_eps = rms_eps
        self.hc_pre_eps = hc_pre_eps
        self.hc_sinkhorn_eps = hc_sinkhorn_eps
        self.hc_post_mult_value = hc_post_mult_value
        self.sinkhorn_repeat = sinkhorn_repeat
        self.norm_eps = norm_eps
        self.pdl = pdl
        super().__init__(target=target)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_layer_mix: torch.Tensor,
        comb_res_mix: torch.Tensor,
        fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
        norm_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Mix block ``i``'s output into the streams and the new streams down to block
        ``i + 1``'s normalized input.

        Args:
            x: Block ``i``'s output, ``(*S, C)`` bfloat16.
            residual: The ``n`` streams block ``i`` read, ``(*S, n, C)`` bfloat16.
            post_layer_mix: Block ``i``'s post mix, ``(*S, n, 1)``, float32 or bfloat16.
            comb_res_mix: Block ``i``'s comb mix, ``(*S, n, n)``, in ``post_layer_mix``'s
                dtype.
            fn: Block ``i + 1``'s ``(n * n + 2 * n, n * C)`` float32 projection.
            hc_scale: Block ``i + 1``'s ``(3,)`` float32 logit scales.
            hc_base: Block ``i + 1``'s ``(n * n + 2 * n,)`` float32 logit biases.
            norm_weight: Block ``i + 1``'s ``(C,)`` bfloat16 input-norm weight.

        Returns:
            ``residual_out`` ``(*S, n, C)`` bfloat16, block ``i + 1``'s ``post_mix``
            ``(*S, n, 1)`` and ``comb_mix`` ``(*S, n, n)`` in the input mixes' dtype, and its
            ``layer_input`` ``(*S, C)`` bfloat16.

        Example:
            ```python linenums="1"
            import torch
            from tileops.sequence_modeling import HyperConnectionPostPreFwdOp

            op = HyperConnectionPostPreFwdOp(1e-6, 1e-6, 1e-6, 2.0, 20, 1e-6)
            x = torch.randn(1, 4096, dtype=torch.bfloat16, device="cuda")
            residual = torch.randn(1, 4, 4096, dtype=torch.bfloat16, device="cuda")
            post = torch.rand(1, 4, 1, device="cuda") * 2
            comb = torch.softmax(torch.randn(1, 4, 4, device="cuda"), dim=-1)
            fn = torch.randn(24, 16384, device="cuda") / 128
            hc_scale, hc_base = torch.ones(3, device="cuda"), torch.zeros(24, device="cuda")
            weight = torch.ones(4096, dtype=torch.bfloat16, device="cuda")
            residual, post, comb, x = op(x, residual, post, comb, fn, hc_scale, hc_base, weight)
            ```
        """
        x = x.contiguous()
        residual = residual.contiguous()
        post_layer_mix = post_layer_mix.contiguous()
        comb_res_mix = comb_res_mix.contiguous()
        fn = fn.contiguous()
        hc_scale = hc_scale.contiguous()
        hc_base = hc_base.contiguous()
        norm_weight = norm_weight.contiguous()
        kernel = self.kernel_for(
            "hyper_connection_post_pre",
            lambda: HyperConnectionPostPreCall(
                device=residual.device,
                n=residual.shape[-2],
                c=residual.shape[-1],
                mix_dtype=post_layer_mix.dtype,
                rms_eps=self.rms_eps,
                hc_pre_eps=self.hc_pre_eps,
                hc_sinkhorn_eps=self.hc_sinkhorn_eps,
                hc_post_mult_value=self.hc_post_mult_value,
                sinkhorn_repeat=self.sinkhorn_repeat,
                norm_eps=self.norm_eps,
                pdl=self.pdl,
            ),
        )
        return kernel(x, residual, post_layer_mix, comb_res_mix, fn, hc_scale, hc_base, norm_weight)
