# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The MoE router GEMM of a decode row slice on GLM-5.2 TEP4's CuTe DSL router cell.

Each MoE layer of the row-slice layer projects this rank's ``ceil(R / t)`` rows ([rows, 6144] BF16) through the BF16
router ([256, 6144]) into FP32 logits. The built-in ``dsv3_router_gemm_op`` runs its dsv3 kernel at 1-16 rows (3.6-7.1
us standalone on GB300, growing with rows) and above 16 rows falls back to cuBLAS (split-K + FP32 reduce, ~7 us;
8.7 us PDL-effective in the engine at 18 rows). The TEP4 target's router cell
(``mlp_gate_m64_n256_k6144_bf16_fp32``, one launch, compiled per row count and launched at any count up to its own)
runs 2.7-2.8 us at 1-32 rows and 4.2-4.3 at 33-64 (cold weights, CUDA graph; ``g4/lab/router_lab.py``, JHB 2371835).

Not bitwise: another FP32 summation order over K. Its error against an FP64 reference (max relative ~1e-6) sits
between dsv3's (~1e-7) and cuBLAS's (~1.4e-6); a top-8 choice can change only on a near tie of two experts' logits.
The layout's numerics gate covers it. Decode slices only (1-64 rows, BF16, contiguous); every other call is the
built-in gate's.
"""

from __future__ import annotations

import types
from typing import Dict, Optional

import torch

from tensorrt_llm.logger import logger

_MAX_ROWS = 64
_KERNEL = "router"


class _RouterCells:
    """The TEP4 router cells of one device, built on the first eager call (outside CUDA-graph capture)."""

    def __init__(self):
        self.cells: Optional[Dict[int, object]] = None
        self.by_rows: Dict[int, Optional[object]] = {}
        self.failed = False

    def _build(self, weight: torch.Tensor) -> None:
        from ..glm_5_2_nvfp4__sm_103__tep4.ops.gemm import cute_dsl_projection as proj

        cells = {}
        for m in proj.ROWS[_KERNEL] + proj.MTP_ROWS[_KERNEL]:
            if m > _MAX_ROWS:
                continue
            try:
                cells[m] = proj.build(_KERNEL, m, weight)
            except Exception as e:  # noqa: BLE001 -- that row count keeps the built-in gate
                logger.warning(
                    f"modeling_v2 GLM-5.3 DP x TP router cell: {m} rows not built ({type(e).__name__})"
                )
        self.cells = cells
        logger.info(f"modeling_v2 GLM-5.3 DP x TP router cells built at rows {sorted(cells)}")

    def cell(self, rows: int, weight: torch.Tensor):
        if self.failed:
            return None
        if self.cells is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            try:
                self._build(weight)
            except Exception as e:  # noqa: BLE001
                self.failed = True
                logger.warning(
                    f"modeling_v2 GLM-5.3 DP x TP router cells unavailable ({type(e).__name__}: {e})"
                )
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


_CELLS: Dict[int, _RouterCells] = {}


def _router_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    x = (
        hidden_states.view(-1, hidden_states.shape[-1])
        if hidden_states.dim() != 2
        else hidden_states
    )
    rows = int(x.shape[0])
    weight = self.weight
    cells = _CELLS.setdefault(x.device.index, _RouterCells())
    if (
        cells.cells is None
        and not cells.failed
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (256, 6144)
        and not torch.cuda.is_current_stream_capturing()
    ):
        # Built on the first eager call whatever its rows (the KV estimation's or a warmup's forward), so every
        # captured decode graph finds its cell.
        cells.cell(1, weight)
    if (
        1 <= rows <= _MAX_ROWS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.dtype == torch.bfloat16
        and tuple(weight.shape) == (256, x.shape[1])
        and x.shape[1] == 6144
        and weight.is_contiguous()
    ):
        cell = cells.cell(rows, weight)
        if cell is not None:
            out = torch.empty((rows, weight.shape[0]), dtype=torch.float32, device=x.device)
            cell.launch(x, weight, out)
            return out.view(*hidden_states.shape[:-1], weight.shape[0])
    return type(self).forward(self, hidden_states)


def adopt_router_cells(model: torch.nn.Module) -> int:
    """Route the decode-slice router GEMM of every BF16 MoE gate of ``model`` (trunk and MTP layers) through the TEP4
    cell; returns the number of gates."""
    from tensorrt_llm._torch.models.modeling_deepseekv3 import DeepseekV3Gate

    count = 0
    for module in model.modules():
        if type(module) is not DeepseekV3Gate:
            continue
        if getattr(module, "_locality_domain_weight_shards", None) is not None or getattr(
            module, "use_cute_dsl_bf16_gemm", False
        ):
            continue
        module.forward = types.MethodType(_router_forward, module)
        count += 1
    return count
