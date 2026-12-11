# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3 DP x TP4 decode: the BF16 attention projections of the TP4 attention on the weight-streaming GEMM
(``kernels/stream_gemm``, D32n's sg7 kernels).

Under attention-DP groups each rank of a group projects all of the group's query rows (draft steps: B rows, MTP5
verify: 6B rows, B requests per group) through its TP4 shard of the attention weights: ``o_proj`` (4096 -> 6144,
50 MB, row-parallel, a partial the group reduce-scatter sums), ``q_b_proj`` (2048 -> 4096, 17 MB, 16 heads), the
replicated fused ``[q_a | kv_a]`` projection (6144 -> 2624, 32 MB) and the absorbed-MLA head BMMs ``w_uk``
(``k_b_proj_trans`` [16, 512, 192]) and ``w_uv`` (``v_b_proj`` [16, 256, 512]). The built-in kernels (cuBLAS, dsv3 for
the fused A at <= 16 rows) start streaming the weight only after the PDL wait, which on 3-50 MB weights leaves them at
1.4-2.1x the HBM floor (G4 lab, JHB 2371736). ``stream_gemm`` issues its weight ring before the dependency wait.

Schedules per (projection, MMA width) come from the G4 lab (``g4/lab/tp4_stream_lab.py``, JHB 2375055 / 2375270; one
GB300, cold weights, CUDA graph, after a 3 us PDL predecessor holding 96 SMs), us per call against the built-in:

* ``q_b_proj``, clusters of 4 along K (128 CTAs): 2.9-3.3 vs 5.3-7.1 at 3-16 rows, 3.2-3.4 vs 5.0-5.3 at 18-30, 4.7-5.1
  vs 5.0-5.4 at 36-48; ties at 60-64 and loses above, so 1-48 rows. Not bitwise (cuBLAS runs one unsplit K chain
  here): error vs FP64 equal to cuBLAS's; it rides the layout's numerics gate as D32n's o_proj did at DEP32.
* ``o_proj``, one CTA per 128-row tile, no K split (cuBLAS's own chain at this shape: bit for bit F.linear and
  cublas_mm): 9.3-9.6 vs 9.9-10.7 at 1-16 rows; above 16 rows every schedule loses to cuBLAS (9.4-11.6).
* fused A, clusters of 4 along K (dsv3's four K quarters: bit for bit dsv3): 6.0-6.5 vs 7.2-7.7 at 1-16 rows. Above
  16 rows the TEP4 cell (``fused_a_cell.py``) keeps it.
* The head BMMs (16 heads, 3-4 MB) stay on cuBLAS: its batched GEMM is 1.7-2.0 us (w_uk) and 2.0-2.4 (w_uv), the
  stream form 2.0-3.7 / 2.1-4.5 (the hook is kept, serving no rows).

Each bitwise (projection, rows) is compared with the built-in on its first ``VERIFY_CALLS`` eager calls and falls back
to the built-in for good on a mismatch (another cuBLAS / dsv3 build). Every other call (prefill chunks, more rows,
LoRA, bias, quantized weights, compile) keeps the module's own path.
"""

from typing import Dict, Optional, Tuple

import torch

from tensorrt_llm.logger import logger

from .kernels.stream_gemm import gemm as _sg

ROW_MIN = 1

# (out_features, in_features) of each TP4 projection, and the (heads, N, K) of the head-BMM weights.
O_PROJ = (6144, 4096)
Q_B_PROJ = (4096, 2048)
FUSED_A = (2624, 6144)
W_UK = (16, 512, 192)
W_UV = (16, 256, 512)

#: Rows each projection takes (the lab's winning range; above it the built-in / the TEP4 cell); 0 = not served.
ROWS_MAX = {O_PROJ: 16, Q_B_PROJ: 48, FUSED_A: 16, W_UK: 0, W_UV: 0}
#: Schedule per (shape, MMA width): (cluster_k, tiles_per_cta, b_ring, l2_prefetch).
SCHEDULE_TABLE = {
    (O_PROJ, 8): (1, 1, True, False),
    (O_PROJ, 16): (1, 1, True, False),
    (Q_B_PROJ, 8): (4, 1, False, False),
    (Q_B_PROJ, 16): (4, 1, False, False),
    (Q_B_PROJ, 32): (4, 1, False, False),
    (Q_B_PROJ, 48): (4, 1, False, False),
    (FUSED_A, 8): (4, 1, False, False),
    (FUSED_A, 16): (4, 1, False, False),
}
#: Shapes whose stream form is bit for bit the built-in at every row they take (checked on eager calls; a mismatch
#: falls back to the built-in for that row count).
BITWISE = {O_PROJ, FUSED_A, W_UK, W_UV}
#: Eager calls per (shape, rows) compared with the built-in before a bitwise path is trusted for good.
VERIFY_CALLS = 3

_SCHEDULES: Dict[tuple, "_sg.Schedule"] = {}
_CLASSES: Dict[type, type] = {}
_LOGGED = set()
#: (shape, rows) -> eager calls found bit for bit the built-in, or False after a mismatch.
_VERIFY: Dict[tuple, object] = {}


def _served(shape, rows: int) -> bool:
    return ROW_MIN <= rows <= ROWS_MAX[shape] and (shape, _sg.n_mma_for(rows)) in SCHEDULE_TABLE


def schedule_for(shape, rows: int) -> "_sg.Schedule":
    n_mma = _sg.n_mma_for(rows)
    key = (shape, n_mma)
    sched = _SCHEDULES.get(key)
    if sched is None:
        c, t, ring, l2 = SCHEDULE_TABLE[key]
        if len(shape) == 3:
            heads, n, k = shape
            stages = _sg.max_stages(heads * n, k, n_mma, c, t, b_ring=ring)
        else:
            n, k = shape
            stages = _sg.max_stages(n, k, n_mma, c, t, b_ring=ring)
        assert stages > 0, f"no stream_gemm ring fits for {shape} at N = {n_mma}"
        sched = _sg.Schedule(c, t, stages, l2_prefetch=l2, b_ring=ring)
        _SCHEDULES[key] = sched
    return sched


def _needs_check(key) -> bool:
    state = _VERIFY.get(key, 0)
    return (
        state is not False and state < VERIFY_CALLS and not torch.cuda.is_current_stream_capturing()
    )


def _record_check(key, out: torch.Tensor, ref: torch.Tensor, what: str) -> bool:
    if torch.equal(out.view(torch.int16), ref.view(torch.int16)):
        _VERIFY[key] = _VERIFY.get(key, 0) + 1
        return True
    _VERIFY[key] = False
    logger.warning(
        f"modeling_v2 GLM-5.3 SM103 DP x TP4: {what} {key[0]} at {key[1]} rows differs from the built-in kernel; "
        "using the built-in for this row count"
    )
    return False


def _log_once(what, shape, rows):
    key = (what, shape, _sg.n_mma_for(rows))
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DP x TP4: {what} {shape} at {rows} rows, {schedule_for(shape, rows)}"
        )


class _StreamGemmLinearMixin:
    """``apply_linear`` of a TP4 attention projection on ``stream_gemm`` for decode calls within its row range; the
    built-in ``apply_linear`` otherwise (and for the bitwise reference of the first eager calls)."""

    _stream_shape: Tuple[int, int] = (0, 0)
    _stream_ok: Optional[bool] = None

    def _stream_ready(self) -> bool:
        # Static facts of the loaded module, read on the first call (the weights are meta tensors at adoption).
        if self._stream_ok is None:
            self._stream_ok = bool(
                not self.has_any_quant
                and self.bias is None
                and self.weight.dtype == torch.bfloat16
                and tuple(self.weight.shape) == self._stream_shape
                and self.weight.is_contiguous()
                and self.weight.data_ptr() % 16 == 0
                and getattr(self, "_locality_domain_weight_shards", None) is None
            )
        return self._stream_ok

    def stream_rows_max(self) -> int:
        return ROWS_MAX[self._stream_shape]

    def apply_linear(self, input, bias, lora_params=None, layer_idx=None):
        if (
            isinstance(input, torch.Tensor)
            and input.dim() == 2
            and _served(self._stream_shape, input.shape[0])
            and bias is None
            and not lora_params
            and input.dtype == torch.bfloat16
            and input.shape[1] == self._stream_shape[1]
            and input.stride(1) == 1
            and input.stride(0) % 8 == 0
            and input.data_ptr() % 16 == 0
            and not torch.compiler.is_compiling()
            and self._stream_ready()
        ):
            rows = input.shape[0]
            vkey = (self._stream_shape, rows)
            if _VERIFY.get(vkey) is not False:
                _log_once("stream_gemm", self._stream_shape, rows)
                out = _sg.stream_gemm(
                    input, self.weight, sched=schedule_for(self._stream_shape, rows)
                )
                if self._stream_shape not in BITWISE or not _needs_check(vkey):
                    return out
                ref = super().apply_linear(input, bias, lora_params, layer_idx)
                return out if _record_check(vkey, out, ref, "stream_gemm") else ref
        return super().apply_linear(input, bias, lora_params, layer_idx)


def _adopt(linear, shape) -> bool:
    if linear is None or getattr(linear, "lora", None) is not None:
        return False
    if (getattr(linear, "out_features", None), getattr(linear, "in_features", None)) != shape:
        return False
    base = type(linear)
    if issubclass(base, _StreamGemmLinearMixin):
        return True
    cls = _CLASSES.get(base)
    if cls is None:
        cls = type(f"StreamGemm{base.__name__}", (_StreamGemmLinearMixin, base), {})
        _CLASSES[base] = cls
    linear.__class__ = cls
    linear._stream_shape = shape
    return True


def _bmm_strides(mla, wshape) -> Tuple[int, int]:
    """(row stride, head stride) of the engine's w_uk / w_uv output views: fused_q [R, H, kv_lora + rope] and the
    attention output [R, H x v_head_dim]."""
    heads, n, _ = wshape
    if wshape == W_UK:
        width = mla.kv_lora_rank + mla.qk_rope_head_dim
        return heads * width, width
    return heads * n, n


def _make_bmm(mla, base_bmm):
    """``MLA._bmm_bf16_out`` with the head BMMs of calls within the row range on ``stream_bmm``."""
    strides = {W_UK: _bmm_strides(mla, W_UK), W_UV: _bmm_strides(mla, W_UV)}

    def _bmm_bf16_out(a, b_no_transpose, b_transposed, output, locality_domain_weight_shards=None):
        if b_no_transpose is getattr(mla, "k_b_proj_trans", None):
            wshape = W_UK
        elif b_no_transpose is getattr(mla, "v_b_proj", None):
            wshape = W_UV
        else:
            wshape = None
        if (
            wshape is not None
            and locality_domain_weight_shards is None
            and a.dim() == 3
            and _served(wshape, a.shape[1])
            and a.dtype == torch.bfloat16
            and a.stride(2) == 1
            and a.stride(1) % 8 == 0
            and a.stride(0) % 8 == 0
            and a.data_ptr() % 16 == 0
            and tuple(b_no_transpose.shape) == wshape
            and b_no_transpose.dtype == torch.bfloat16
            and b_no_transpose.is_contiguous()
            and output.dtype == torch.bfloat16
            and output.stride(2) == 1
            and (output.stride(1), output.stride(0)) == strides[wshape]
            and not torch.compiler.is_compiling()
        ):
            rows = a.shape[1]
            vkey = (wshape, rows)
            if _VERIFY.get(vkey) is not False:
                _log_once("stream_bmm", wshape, rows)
                _sg.stream_bmm(a, b_no_transpose, output, schedule_for(wshape, rows))
                if not _needs_check(vkey):
                    return
                ref = torch.empty_like(output)
                base_bmm(a, b_no_transpose, b_transposed, ref, locality_domain_weight_shards)
                if _record_check(vkey, output, ref, "stream_bmm"):
                    return
        base_bmm(a, b_no_transpose, b_transposed, output, locality_domain_weight_shards)

    return _bmm_bf16_out


def precompile(shapes, mla=None) -> int:
    """Compile every (shape, MMA width) served, so no first compile lands in a CUDA-graph capture."""
    use_pdl = _sg.pdl_enabled()
    count = 0
    for shape in shapes:
        widths = sorted({_sg.n_mma_for(r) for r in range(ROW_MIN, ROWS_MAX[shape] + 1)})
        for n_mma in widths:
            if (shape, n_mma) not in SCHEDULE_TABLE:
                continue
            sched = schedule_for(shape, n_mma)
            if len(shape) == 3:
                heads, n, k = shape
                ldy = _bmm_strides(mla, shape)[0]
                _sg._compiled(heads * n, k, n_mma, sched, ldy, use_pdl, False, batch_n=n)
            else:
                n, k = shape
                _sg._compiled(n, k, n_mma, sched, n, use_pdl, False)
            count += 1
    return count


def enable_attention_stream_gemm(model: torch.nn.Module) -> Dict[str, int]:
    """Re-class the TP4 ``o_proj`` / ``q_b_proj`` / fused-A projections and wrap the head BMMs of every MLA layer of
    ``model`` (draft layers included); returns the number adopted per kind (the kernels compile here, before any
    CUDA-graph capture)."""
    from tensorrt_llm._torch.attention.mla import MLA

    counts = {"o_proj": 0, "q_b_proj": 0, "fused_a": 0, "head_bmm": 0}
    bmm_mla = None
    for module in model.modules():
        if not isinstance(module, MLA):
            continue
        if (
            ROWS_MAX[W_UK] + ROWS_MAX[W_UV] > 0
            and getattr(module, "num_heads_tp_cp", None) == W_UK[0]
            and getattr(module, "kv_lora_rank", None) == W_UK[1]
            and getattr(module, "qk_nope_head_dim", None) == W_UK[2]
            and getattr(module, "v_head_dim", None) == W_UV[1]
            and getattr(module, "qk_rope_head_dim", None) is not None
            and not getattr(module, "use_cute_dsl_bf16_bmm", False)
            and not getattr(module, "_stream_bmm_on", False)
        ):
            module._bmm_bf16_out = _make_bmm(module, module._bmm_bf16_out)
            module._stream_bmm_on = True
            counts["head_bmm"] += 1
            bmm_mla = module
        counts["o_proj"] += int(_adopt(getattr(module, "o_proj", None), O_PROJ))
        if getattr(module, "is_lite", False):
            continue
        counts["q_b_proj"] += int(_adopt(getattr(module, "q_b_proj", None), Q_B_PROJ))
        if getattr(module, "fuse_qkv_a_proj", True):
            counts["fused_a"] += int(_adopt(getattr(module, "kv_a_proj_with_mqa", None), FUSED_A))
    shapes = [
        s
        for s, key in ((O_PROJ, "o_proj"), (Q_B_PROJ, "q_b_proj"), (FUSED_A, "fused_a"))
        if counts[key]
    ]
    if bmm_mla is not None:
        shapes += [W_UK, W_UV]
    if shapes and torch.cuda.is_available():
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DP x TP4: stream_gemm compiled {precompile(shapes, bmm_mla)} kernels"
        )
    return counts


__all__ = [
    "ROWS_MAX",
    "SCHEDULE_TABLE",
    "enable_attention_stream_gemm",
    "precompile",
    "schedule_for",
]
