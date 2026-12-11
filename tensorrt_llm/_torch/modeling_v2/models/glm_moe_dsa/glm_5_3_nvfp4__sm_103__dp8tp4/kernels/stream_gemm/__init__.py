# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""stream_gemm: weight-streaming swap-AB tcgen05 BF16 GEMM for decode row counts (``kernel.py``, from
workstream E's GLM-5.2 TP8 target, ftp/tekit glm53-e-gemm 94d7fd057c3), as D32n's DEP16 MegaMoE target ships it
(ftp/tekit glm53-d32n 1bad9653f36, sg7), used by this target's TP4 attention projections (``attn_gemm.py``)."""

from .gemm import MAX_ROWS, Schedule, default_schedule, n_mma_for, stream_gemm

__all__ = ["MAX_ROWS", "Schedule", "default_schedule", "n_mma_for", "stream_gemm"]
