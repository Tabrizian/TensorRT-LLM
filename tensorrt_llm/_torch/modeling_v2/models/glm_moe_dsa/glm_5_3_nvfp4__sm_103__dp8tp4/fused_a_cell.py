# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The attention's fused A projection (``kv_a_proj_with_mqa``, BF16 [rows, 6144] x [2624, 6144]) at small decode row
counts on GLM-5.2 TEP4's CuTe DSL cell (``self_attn_kv_a_proj_with_mqa_m64_n2624_k6144_bf16_l2prefetch``).

Under attention-DP groups every rank of a group projects the group's rows through the replicated fused A weight (32 MB).
The built-in path runs the dsv3 fused-A kernel at 1-16 rows and cuBLAS above. GB300, cold weights, CUDA graph
(``g4/lab/proj_lab.py``, JHB 2371736), us per call: dsv3 7.0-7.5 at 3-16 rows vs the cell 6.8-6.9; cuBLAS 9.1 at
18-24 rows vs 7.2; 9.4 at 48 vs 8.5; at 72-120 rows the cell (its 128-row cell) is slower than cuBLAS (10.6-10.7 vs
9.6-10.0), so rows above ``_MAX_ROWS`` keep the built-in path.

Not bitwise: 0.1-0.3 % of the outputs differ from the built-in kernels' by an FP32 summation order; the error against
an FP64 reference is the built-in kernels' (max relative ~2.2-2.7e-3, BF16 output rounding). The layout's numerics gate
covers it. Decode row counts only (1-48 rows, BF16, contiguous, no bias / LoRA / quantization); every other call is
the module's own.
"""

from __future__ import annotations

import types
from typing import Dict, Optional

import torch

from tensorrt_llm.logger import logger

_KERNEL = "qkva"
_N, _K = 2624, 6144
#: Largest row count served (the cell wins up to 48 rows on GB300, loses from 72).
_MAX_ROWS = 48
#: Largest compiled cell kept (cells above it are never launched here).
_MAX_CELL = 64


class _Cells:
    def __init__(self):
        self.cells: Optional[Dict[int, object]] = None
        self.by_rows: Dict[int, Optional[object]] = {}
        self.failed = False

    def ensure(self, weight: torch.Tensor) -> None:
        if self.cells is not None or self.failed or torch.cuda.is_current_stream_capturing():
            return
        from ..glm_5_2_nvfp4__sm_103__tep4.ops.gemm import cute_dsl_projection as proj

        try:
            cells = {}
            for m in proj.ROWS[_KERNEL] + proj.MTP_ROWS[_KERNEL]:
                if m <= _MAX_CELL:
                    try:
                        cells[m] = proj.build(_KERNEL, m, weight)
                    except Exception as e:  # noqa: BLE001 -- that row count keeps the built-in path
                        logger.warning(
                            f"modeling_v2 GLM-5.3 DP x TP fused A cell: {m} rows not built ({e})"
                        )
            self.cells = cells
            logger.info(f"modeling_v2 GLM-5.3 DP x TP fused A cells built at rows {sorted(cells)}")
        except Exception as e:  # noqa: BLE001
            self.failed = True
            logger.warning(
                f"modeling_v2 GLM-5.3 DP x TP fused A cells unavailable ({type(e).__name__}: {e})"
            )

    def cell(self, rows: int):
        if not self.cells:
            return None
        if rows not in self.by_rows:
            from ..glm_5_2_nvfp4__sm_103__tep4.ops.gemm import cute_dsl_projection as proj

            cell = self.cells.get(rows)
            if cell is None:
                for m in sorted(c for c in self.cells if c > rows):
                    cell = proj.at_rows(self.cells[m], rows)
                    if cell is not None:
                        break
            self.by_rows[rows] = cell
        return self.by_rows[rows]


_CELLS: Dict[int, _Cells] = {}


def _plain(module, weight) -> bool:
    return (
        weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (_N, _K)
        and weight.is_contiguous()
        and not getattr(module, "has_any_quant", False)
        and getattr(module, "_locality_domain_weight_shards", None) is None
    )


def _apply_linear(self, input, bias, lora_params=None, layer_idx=None):
    weight = self.weight
    rows = int(input.shape[0]) if input.dim() == 2 else -1
    # Rows the attention stream GEMM serves (attn_gemm.py re-classes this module) go to it, bit for bit dsv3.
    if hasattr(self, "stream_rows_max") and 1 <= rows <= self.stream_rows_max():
        return type(self).apply_linear(self, input, bias, lora_params, layer_idx)
    if _plain(self, weight):
        cells = _CELLS.setdefault(weight.device.index, _Cells())
        cells.ensure(weight)
        if (
            1 <= rows <= _MAX_ROWS
            and bias is None
            and not lora_params
            and input.dtype == torch.bfloat16
            and input.is_contiguous()
            and input.shape[1] == _K
        ):
            cell = cells.cell(rows)
            if cell is not None:
                out = torch.empty((rows, _N), dtype=torch.bfloat16, device=input.device)
                cell.launch(input, weight, out)
                return out
    return type(self).apply_linear(self, input, bias, lora_params, layer_idx)


def adopt_fused_a_cells(model: torch.nn.Module) -> int:
    """Route the decode rows of every attention's fused A projection of ``model`` (trunk and MTP) through the TEP4
    cell; returns the number of projections."""
    count = 0
    for module in model.modules():
        proj = getattr(module, "kv_a_proj_with_mqa", None)
        if (
            proj is None
            or not hasattr(proj, "apply_linear")
            or getattr(proj, "_g4_fused_a_cell", False)
        ):
            continue
        if getattr(proj, "in_features", _K) != _K or getattr(proj, "out_features", _N) != _N:
            continue
        proj.apply_linear = types.MethodType(_apply_linear, proj)
        proj._g4_fused_a_cell = True
        count += 1
    return count
