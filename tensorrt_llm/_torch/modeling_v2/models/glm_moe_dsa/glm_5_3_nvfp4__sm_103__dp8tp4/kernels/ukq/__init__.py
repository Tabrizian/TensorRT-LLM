# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P2C (vprof/P2C.md): vLLM's UkQpack kernel (w_uk BMM + FP8 query pack + q_pe RoPE in one launch), vendored
(``glm53_uk_qpack.py``, ``glm53_splitk_gemm.py``, ``cvt.py``: Apache-2.0, vLLM contributors) and adapted to TRT-LLM's
decode tensors and RoPE arithmetic in ``trt.py``."""
