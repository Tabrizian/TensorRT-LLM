# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# GLM-5.3 SM103 decode copy of tensorrt_llm/_torch/moe/kernels/megamoe_kernels.py: that shared file keeps its own
# version; the changes this
# target's decode needs live in this copy (imports re-pointed at the other copies of this package).
"""MegaMoE KernelClass entry points from the vendored ``cutedsl_megamoe`` package."""

from tensorrt_llm._torch.modeling_v2.models.glm_moe_dsa.glm_5_3_nvfp4__sm_103__dp8tp4_base.kernels.megamoe.block_scaled_swap_ab_mega_moe_kernel import (  # noqa: E501
    BlockScaledSwapAbMegaMoeKernel as BlackwellInferenceMegaMoE,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.rubin.inference.local_mega.block_scaled_swap_ab_local_mega_moe_kernel import (  # noqa: E501
    BlockScaledSwapAbLocalMegaMoeKernel as RubinInferenceLocalMegaMoE,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel import (  # noqa: E501
    BlockScaledSwapAbMegaMoeKernel as RubinInferenceMegaMoE,
)
from tensorrt_llm._torch.moe.kernels.cutedsl_megamoe.kernel_src.rubin.inference.mega.block_scaled_swap_ab_mega_moe_kernel_gen_specialized import (  # noqa: E501
    BlockScaledSwapAbGenphaseMoeKernel as RubinInferenceGenphaseMegaMoE,
)

__all__ = [
    "BlackwellInferenceMegaMoE",
    "RubinInferenceGenphaseMegaMoE",
    "RubinInferenceLocalMegaMoE",
    "RubinInferenceMegaMoE",
]
