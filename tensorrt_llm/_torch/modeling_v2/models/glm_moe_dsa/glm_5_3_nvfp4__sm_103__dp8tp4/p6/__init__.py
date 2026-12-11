# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""P6: the GLM-5.3 decode MoE chain on the DP8xTP4 trunk layers (on by default; modeling ``_P6_MOE``).

Vendored from the vLLM GLM-5.3 deltas (patch ``glm53/v3.17.7-rc3`` in NVIDIA/InferenceMAX#1944 @ c5e1d00a, against
vLLM nightly c2cc003c), Apache-2.0, "Copyright contributors to the vLLM project":

- ``csrc/frecv.cu``: the one-kernel EP dispatch on FlashInfer's one-sided Lamport transport. The received NVFP4
  rows land in the tensors FC1 gathers from; one routing CTA writes the swap-AB routing slot (moe_sort's outputs)
  during the flight. Also the round close (re-arm + epoch).
- ``csrc/moex_tail.cu``: finPush (moex a1f): finalize every receive row, store it into its source rank's Lamport
  combine landing row, then poll and reduce this rank's tokens.
- ``swapab/``: the glm53/fc2 fork of FlashInfer 0.7.4's CuTe DSL swap-AB MoE kernels (``moe_swap_ab_kernel.py``
  is NVIDIA BSD-3-Clause; the launchers Apache-2.0), with the trtllm_exact SwiGLU epilogue, early weights (EW) and
  dynamic gather.

Not vendored (TRT-LLM): ``chain.py`` (the chain without the modular-kernel plumbing), ``csrc/finrows.cu`` (combine
B, modeling ``_P6_COMBINE = "rows"``: unweighted FC2 rows per (token, k) to the token's rank and the base tail's
arithmetic there, in finPush's place) and ``selfcheck.py`` (``_P6_SELFCHECK``, measurement only).

TRT-LLM changes to the vendored files (each marked "TRT-LLM P6 port"): ``swapab/moe_swap_ab.py`` falls back when
FlashInfer 0.7.3 lacks 0.7.4's ClampedRelu2 validator; ``swapab/moe_swap_ab_kernel.py`` adds ``GATE_FIRST`` so FC1
reads MegaMoE's own NVFP4 weights ([gate16; up16] interleave) without a second weight copy. Both files' comments
are also reworded, and ``moe_swap_ab_kernel.py``'s H1B reserve override reads ``TRTLLM_KHTMOE_H1B_RESERVE``.

FlashInfer: TRT-LLM pins 0.7.3; the reference validated the Lamport transport on 0.7.4 (header sha256 c370c287...). The
0.7.3 header in the TRT-LLM image (sha256 5d364527...) differs from 0.7.4's only in the architecture guard (0.7.4 adds
sm_107), so the transport these kernels drive is the same on sm_103.
"""
