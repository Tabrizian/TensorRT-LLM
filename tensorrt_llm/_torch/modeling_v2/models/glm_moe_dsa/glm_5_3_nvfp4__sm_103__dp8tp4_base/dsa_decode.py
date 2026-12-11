# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The DSA MLA projection of GLM-5.3 generation steps with the attention-side small kernels fused (SM103).

The built-in DSA projection (``dsa.module.forward_dsa_proj``) of a generation step runs, after ``fused_a``:
FlashInfer's ``RMSNormKernel`` on ``q_a`` (main stream) and on ``kv_a`` (aux stream, joined by an event), PyTorch's
``cat`` of the normalized ``kv_a`` with ``k_pe``, ``q_b``, and on a full-indexer layer the indexer projection. This
target's projection runs the same GEMMs and replaces the two norms and the ``cat`` by one kernel
(``mla_a_norm.mla_a_norm``), bit for bit their outputs, on one stream: one launch and one cross-stream join fewer per
layer, and the kernel releases ``q_b`` right after its PDL wait. Where cuBLAS runs the A projection as an equal-slice
split-K GEMM (17-32 rows), the projection runs as cuBLAS's strided-batched FP32 partials instead and that kernel sums
them in split order (``split_k_partials``), bit for bit the split-K output without its reduce launch. FA: at three
slices those partials come from ``stream_gemm`` on 64-row weight tiles (``attn_gemm.fused_a_partials``, 6.1 vs 7.3 us),
bit for bit the strided-batched ones (checked on eager calls). On a full-indexer layer it keeps the indexer's GEMMs and
key LayerNorm and replaces the rest of ``Indexer.pre_indexer_proj`` (FlashInfer RoPE on the query heads and the key,
``fused_cat_fp8`` on each on two streams, the inductor head-weight scaling) and ``Indexer._update_k_cache`` (the key's
K-cache scatter) by one kernel (``indexer_qk_quant.indexer_qk_quant``), bit for bit their outputs and cache bytes. Key
LayerNorm fold: where the eager checks find the process's inductor key LayerNorm reproduced bit for bit, that kernel
also takes the pre-norm key and normalizes it (``ln_tree``), so the LayerNorm launch goes (``_key_ln_tree``).

Where it applies (``_applies``): a pure generation batch (no context requests) outside ``torch.compile``, the module
running the DSA hooks' eager path, plain BF16 FlashInfer norms on ``q_a`` and ``kv_a`` (no fused NVFP4/FP8 output
quantization), a BF16 A-projection row of ``q_lora_rank + kv_lora_rank + qk_rope_head_dim``. Every other forward runs
the built-in projection. MTP draft layers are DSA MLA modules too and take the same path.
"""

import torch

from tensorrt_llm._torch.attention.backends.sparse.dsa.custom_ops import _extract_extra_attrs
from tensorrt_llm._torch.attention.backends.sparse.dsa.module import (
    DSAHooks,
    forward_generation_sparse_attn,
    forward_sparse_attn,
)
from tensorrt_llm._torch.flashinfer_utils import IS_FLASHINFER_AVAILABLE, get_env_enable_pdl
from tensorrt_llm._torch.modules.multi_stream_utils import (
    _record_stream,
    do_multi_stream,
    maybe_execute_in_parallel,
    private_stream,
    with_multi_stream,
)
from tensorrt_llm._torch.modules.rms_norm import RMSNorm
from tensorrt_llm._torch.pyexecutor.breakable_cuda_graph.breakable_cuda_graph import (
    _current_capture,
)
from tensorrt_llm._torch.utils import Fp4QuantizedTensor, is_torch_compiling
from tensorrt_llm.logger import logger

from .indexer_qk_quant import (
    HEAD_DIM,
    HEADS,
    LN_TREE_16,
    LN_TREE_64,
    LN_TREE_NONE,
    ROPE_DIM,
    indexer_qk_quant,
)
from .mla_a_norm import mla_a_norm, mla_a_norm_matches_flashinfer
from .mla_qrope import fork_kv_half
from .split_k_partials import SplitKPartials, strided_partials

#: Q4 / P4: set by the DP8xTP4 target when its q_a push is on (``qa_push.front``): (mla, pending) -> (qr, latent).
P4_FRONT = None


def _p4_refuse(mla) -> None:
    if mla.__dict__.pop("_p4_pending", None) is not None:
        raise RuntimeError(
            f"GLM-5.3 DSA projection at layer {mla.layer_idx}: the q_a push left rows for the fused projection, but "
            f"this forward runs the built-in one"
        )


_engaged = {"a_norm": 0, "indexer_qk": 0, "fused_a_partials": 0, "key_ln": 0, "kfork": 0}
#: K fork: on a full-indexer layer the indexer's wk | weights_proj GEMM (cuBLAS split-K + its reduce, ~5 us on the
#: chain in a DEP32 nsys capture) reads only the layer input, so it runs on the aux stream beside fused_a -> a_norm ->
#: q_b -> wq_b and joins before the Q/K kernel. Same kernels on the same data (stream placement only): bit for bit.
#: Microbenchmark (GB300): -4.0..-4.2 us per indexer layer at 6-16 rows, -3.0..-3.3 at 18-30.
_KFORK_ENABLED = True
_KFORK_MAX_ROWS = 32
#: IDX I-L1 (indexer gap; off by default): on full-indexer generation layers inside a multi-stream
#: CUDA-graph capture the indexer's whole projection branch -- wk | weights_proj (reads the layer input), then wq_b
#: (reads N1's q rows), the key LayerNorm decision and the Q/K kernel (IndexerQKQuant, with its K-cache write) -- runs
#: on a private stream beside fused_a -> N1 -> q_b -> w_uk -> RoPE, and the calling stream joins it right before the
#: indexer's scoring (``idx_aux_join`` in the decode top-k fill; again after the sparse attention for calls that never
#: score). Same kernels on the same data, stream placement only: bit for bit. Up to ``_IDX_AUX_MAX_ROWS`` rows (KF's
#: 32-row cap does not apply); serial (the built-in order) everywhere else.
_IDX_AUX = False
_IDX_AUX_MAX_ROWS = 64
#: IDXPROJ (indexer-projection fusion): measurement switches, never on in a counted run.
#: _IDXP_IO "dump": an eager run (NOGRAPH) saves the Q/K kernel's decode-scoring outputs (q_fp8, q_scale, weights) of
#:   each full-indexer generation call at that (rank, layer, rows) key's IDXP_DUMP_AFTER-th call (default 60: past
#:   warmup, inside the real decode) to $IDXP_DIR/rank{r}_L{layer}_R{rows}.pt.
#: _IDXP_ORACLE "proj" (removal oracle): on the target's full-indexer layers (layer_idx < _IDXP_LAYERS: not the MTP
#:   layer) a generation call whose key has a dump runs fused_a -> N1 -> q_b only and hands the scoring persistent
#:   device
#:   copies of the recorded (q_fp8, q_scale, weights), loaded at the first eager call: no wk | weights_proj GEMM, wq_b
#:   GEMM, key LayerNorm or Q/K kernel, and no indexer K-cache write (the step's new rows keep stale bytes; the logits
#:   read the same bytes). The scoring, convert and sparse MLA run the same kernels on a real step's indexer query.
#:   Outputs are wrong (finite): pair it with modeling._P3_MOE_INPUT replay (the routing control).
_IDXP_IO = ""
_IDXP_ORACLE = ""
_IDXP_LAYERS = 78
_idxp_state = {"calls": {}, "rec": None, "hits": set(), "dumped": 0}
#: F2 (indexer layers; off by default): the indexer's decode scoring ahead of the MLA query
#: chain on the target's full-indexer generation layers inside a multi-stream CUDA-graph capture (<= ``_F2_MAX_ROWS``
#: rows). The scoring needs only N1 -> wq_b -> the Q/K kernel (+ wk | weights_proj and the indexer K-cache write); the
#: query chain (q_b -> w_uk -> q pack / q RoPE, and on the built-in path the RoPE kernel's KV half) is read only by the
#: sparse MLA, which waits for the top-k anyway. So: wk | weights_proj on a private stream from the layer input (joined
#: before the Q/K kernel); on the calling stream fused_a -> N1 -> wq_b -> Q/K kernel -> the indexer's decode scoring
#: (``Indexer.forward_from_projected``: schedule, logits, top-k, the B5+ shard exchange), its result kept for the
#: attention call; the query chain on a second private stream from the Q/K kernel's end (q_b here, the rest inside
#: ``forward_absorption_generation``, whichever variant the module runs: built-in or Q-P2 qchain), joined right before
#: the attention call (``_attn_forward_gen``), which then runs on the calling stream and takes the kept top-k. Same
#: kernels on the same data, stream placement only: bit for bit.
_F2 = False
_F2_MAX_ROWS = 64
#: Where the query chain forks off: "qk" (after the Q/K kernel: wq_b and the Q/K kernel run alone after N1, the query
#: chain overlaps the scoring) or "n1" (right after N1: the query chain overlaps wq_b and the Q/K kernel too).
_F2_FORK = "qk"
_f2_logged = set()
#: F2 self-check (the bitwise gate; measurement only, never on in a counted run). With ``_F2`` and ``_F2_SELFCHECK``
#: every eager generation call of a target full-indexer layer runs F2 with the multi-stream forks a captured step has
#: (real streams, real concurrency) and a GPU spin delay (``_F2_DELAY_CYCLES``) on one stream, cycling per call: none,
#: K before wk | weights_proj, Q before q_b, the calling stream before N1 -- so a missing edge or a missing
#: record_stream would let a consumer read stale or reused memory. The layer is then recomputed in the stock order
#: (F2 off, single stream) on copies, and the decode top-k, the FP8 query pack and the attention output must be equal
#: bit for bit. stdout: ``[F2 CHECK]`` per mismatch and a summary every ``_F2_CHECK_EVERY`` checks per rank.
_F2_SELFCHECK = False
_F2_DELAY_CYCLES = 200000
_F2_CHECK_EVERY = 500
#: F3 (off by default; rides on F2's calls): wq_b and the indexer query quantization as one idxq launch
#: (dp8tp4 kernels/idxq: wq_b on a K-split weight-streaming GEMM, ``_F3_CLUSTER`` CTAs per head, with IndexerQKQuant's
#: query arithmetic in its epilogue) on the calling stream after N1; the key half of IndexerQKQuant (key LayerNorm fold,
#: RoPE, e4m3, the indexer K-cache write) runs key-only on F2's wk | weights_proj stream right after that GEMM. Not
#: bitwise (the K split). Served only at row counts whose first ``_F3_VERIFY_CALLS`` eager calls found idxq's query
#: outputs bit for bit IndexerQKQuant's on idxq's own BF16 GEMM output, and the key-only outputs bit for bit the full
#: kernel's; others keep F2's wq_b + IndexerQKQuant.
_F3 = False
_F3_CLUSTER = 4
_F3_VERIFY_CALLS = 2
_f3_state = {"checked": {}, "logged": set(), "zq": {}}
#: "f3": whether this check's real run took F3 (its stock reference then runs the same F3 kernels, serially); frozen per
#: check, since the reference's eager verify may finish a row count's verification between the two runs.
_f2_check = {
    "suspend": False,
    "ref": None,
    "mode": None,
    "issued": 0,
    "n": 0,
    "fail": 0,
    "by": {},
    "f3": None,
}


def _plain_norm(norm) -> bool:
    """Whether ``norm(x)`` runs FlashInfer's BF16 ``rmsnorm`` (``RMSNorm.forward`` without a residual)."""
    return (
        type(norm) is RMSNorm
        and IS_FLASHINFER_AVAILABLE
        and norm.nvfp4_scale is None
        and norm.fp8_scale is None
        and not norm.fp8_per_token_out
        and not norm.return_hp_output
        and not norm.use_cuda_tile
        and not norm.use_gemma
        and norm.weight.dtype == torch.bfloat16
        and norm.weight.is_contiguous()
    )


def _static_ok(mla) -> bool:
    ok = mla.__dict__.get("_d32a_a_norm_ok")
    if ok is None:
        q_norm = getattr(mla, "q_a_layernorm", None)
        kv_norm = getattr(mla, "kv_a_layernorm", None)
        ok = (
            not mla.is_lite
            and not mla.apply_rotary_emb  # RoPE in the cache-append kernel (k_pe read through the latent row)
            and mla.fuse_qkv_a_proj
            and q_norm is not None
            and kv_norm is not None
            and _plain_norm(q_norm)
            and _plain_norm(kv_norm)
            and tuple(q_norm.weight.shape) == (mla.q_lora_rank,)
            and tuple(kv_norm.weight.shape) == (mla.kv_lora_rank,)
            and mla.q_lora_rank % 256 == 0
            and mla.kv_lora_rank % 256 == 0
            and mla.qk_rope_head_dim % 8 == 0
            and mla_a_norm_matches_flashinfer(
                q_norm.weight.device.index, mla.q_lora_rank, mla.kv_lora_rank
            )
        )
        mla._d32a_a_norm_ok = ok
    return ok


def _applies(mla, attn_metadata) -> bool:
    return (
        _static_ok(mla)
        and not is_torch_compiling()
        and attn_metadata is not None
        and attn_metadata.num_contexts == 0
        and attn_metadata.num_generations > 0
        # A quantizing q_a norm (fused NVFP4 q_b input) is not the plain one.
        and mla._resolve_qa_fused_scale() is None
        and _plain_norm(mla.q_a_layernorm)
        and _plain_norm(mla.kv_a_layernorm)
    )


_FUSED_A_SPLITS = {}  # (N, K) -> SplitKPartials
_LEARN_CALLS = 3  # eager calls per row count that (re)check the split-K decision
#: FA: rows -> eager calls whose stream_gemm partials matched cuBLAS's strided-batched ones bit for bit, or False.
_FA_STREAM = {}
#: FA is off: in the DEP32 engine it measured +0.028..+0.066 ms per step at b3-b5 (two ABAB pairs vs the same code
#: with cuBLAS's strided-batched partials; microbenchmark -0.2..-0.8 us per call in the chain). The code stays.
_FA_ENABLED = False

# R2 c150stack: TLLM_D8_SWITCHES overrides of this module's constants above (unset = unchanged; logged).
from ..glm_5_3_nvfp4__sm_103__dp8tp4.d8_switches import apply as _d8_apply_switches  # noqa: E402

_d8_apply_switches(globals(), __name__)


def _partials(hidden_states, weight, slices):
    """The A projection's split-K partials: on ``stream_gemm``'s 64-row tiles where that is checked bit for bit
    cuBLAS's strided-batched partials (FA), else those."""
    from . import attn_gemm as _ag

    rows = hidden_states.shape[0]
    if (
        not _FA_ENABLED
        or slices != _ag.FA_SPLITS
        or tuple(weight.shape) != _ag.FUSED_A
        or not (_ag.FA_ROWS[0] <= rows <= _ag.FA_ROWS[1])
        or hidden_states.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return strided_partials(hidden_states, weight, slices)
    state = _FA_STREAM.get(rows, 0)
    if state is False:
        return strided_partials(hidden_states, weight, slices)
    if not torch.cuda.is_current_stream_capturing() and state < _LEARN_CALLS:
        stream = _ag.fused_a_partials(hidden_states, weight)
        ref = strided_partials(hidden_states, weight, slices)
        if torch.equal(stream.view(torch.int32), ref.view(torch.int32)):
            _FA_STREAM[rows] = state + 1
            if state == 0:
                logger.info(
                    f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: A projection split-K partials on stream_gemm "
                    f"64-row tiles at {rows} rows, schedule {_ag.fa_schedule(rows)}"
                )
            return stream
        _FA_STREAM[rows] = False
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: stream_gemm A-projection partials differ from cuBLAS's at "
            f"{rows} rows; using cuBLAS's"
        )
        return ref
    if state == 0:
        # Never checked (first seen inside a capture): cuBLAS's.
        return strided_partials(hidden_states, weight, slices)
    return _ag.fused_a_partials(hidden_states, weight)


def _fused_a(mla, hidden_states):
    """The A projection as ``(rows, None)`` (the module's own GEMM) or ``(None, partials)``: where cuBLAS runs it as
    an equal-slice split-K GEMM, its FP32 partials (``split_k_partials``), whose in-order sum the norm kernel rounds
    once, bit for bit the module's output without the split-K reduce launch."""
    proj = mla.kv_a_proj_with_mqa
    weight = getattr(proj, "weight", None)
    if (
        not isinstance(hidden_states, torch.Tensor)
        or weight is None
        or proj.tp_mode is not None
        or proj.bias is not None
        or proj.lora is not None
        or proj.has_any_quant
        or getattr(proj, "_locality_domain_weight_shards", None) is not None
        or hidden_states.shape[0] <= 16  # the dsv3 fused-A kernel, not cuBLAS
    ):
        _fa_path[0] = "module (<= 16 rows or not plain)"
        return proj(hidden_states), None
    from . import attn_gemm as _ag

    # 33-96 rows on the cluster split-K weight-streaming GEMM (not bitwise: numerics gate).
    wsg = _ag.wsg_fused_a(hidden_states, weight, proj)
    if wsg is not None:
        _fa_path[0] = "wsg_ck"
        return wsg, None
    split = _FUSED_A_SPLITS.get(tuple(weight.shape))
    if split is None:
        split = _FUSED_A_SPLITS[tuple(weight.shape)] = SplitKPartials(*weight.shape)
    if not split.eligible(hidden_states, weight):
        return proj(hidden_states), None
    rows = hidden_states.shape[0]
    if not torch.cuda.is_current_stream_capturing():
        calls = split.__dict__.setdefault("calls", {})
        calls[rows] = calls.get(rows, 0) + 1
        if calls[rows] <= _LEARN_CALLS:
            a = proj(hidden_states)
            if not split.learn(hidden_states, weight, a):
                return a, None
    slices = split.decided.get(rows, 0)
    if not slices:
        return proj(hidden_states), None
    _engaged["fused_a_partials"] += 1
    if _engaged["fused_a_partials"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: A projection as {slices} cuBLAS FP32 split-K partials for "
            f"{rows} rows, reduced in the norm kernel"
        )
    return None, _partials(hidden_states, weight, slices)


def _kfork_ok(indexer, hidden_states_bf) -> bool:
    """K fork: whether the indexer's wk | weights_proj GEMM runs on the aux stream beside the projection front."""
    return (
        _KFORK_ENABLED
        and isinstance(hidden_states_bf, torch.Tensor)
        and hidden_states_bf.dim() == 2
        and hidden_states_bf.shape[0] <= _KFORK_MAX_ROWS
        and getattr(indexer, "aux_stream", None) is not None
        and len(getattr(indexer, "ln_events", ())) == 2
    )


def _forward_dsa_proj_fused(mla, position_ids, hidden_states, attn_metadata):
    """``dsa.module.forward_dsa_proj`` with the q_a / kv_a norms and the latent ``cat`` in one kernel (fed the A
    projection's split-K partials where cuBLAS splits it), and on full-indexer layers the indexer Q/K preparation and
    K-cache write in one kernel. K fork: on full-indexer layers at <= 32 rows the indexer's wk | weights_proj GEMM
    (which reads only the layer input) runs on the aux stream beside fused_a -> a_norm -> q_b -> wq_b and joins before
    the Q/K kernel (``maybe_execute_in_parallel``; serial outside multi-stream captures)."""
    indexer = mla.mqa.indexer
    hidden_states_bf = hidden_states
    if isinstance(hidden_states, Fp4QuantizedTensor):
        hidden_states_bf = hidden_states.unquantized_hidden_states
    full = indexer is not None and _indexer_ok(indexer) and position_ids is not None
    if full and _IDXP_ORACLE == "proj" and int(indexer.layer_idx) < _IDXP_LAYERS:
        rec = _idxp_recorded(indexer.layer_idx, hidden_states_bf)
        if rec is not None:
            front, _ = _proj_front(mla, hidden_states, None, attn_metadata)
            q, compressed_kv, k_pe, latent_cache, _ = front
            q_fp8, q_scale, weights, k_fp8, k_scale = rec
            return [
                q,
                compressed_kv,
                k_pe,
                latent_cache,
                q_fp8,
                k_fp8,
                k_scale,
                weights,
                q_scale,
            ], True
    if full and _f2_ok(indexer, hidden_states_bf):
        return _forward_dsa_proj_f2(
            mla, indexer, position_ids, hidden_states, hidden_states_bf, attn_metadata
        )
    if full and _idx_aux_ok(indexer, hidden_states_bf):
        return _forward_dsa_proj_idx_aux(
            mla, indexer, position_ids, hidden_states, hidden_states_bf, attn_metadata
        )
    if full and _kfork_ok(indexer, hidden_states_bf):
        (front, iq), fused_out = maybe_execute_in_parallel(
            lambda: _proj_front(mla, hidden_states, indexer, attn_metadata),
            lambda: indexer._project_k_and_weights(hidden_states_bf),
            indexer.ln_events[0],
            indexer.ln_events[1],
            indexer.aux_stream,
        )
        if do_multi_stream():
            _engaged["kfork"] += 1
            if _engaged["kfork"] == 1:
                # warning level: the one line that shows the fork engaged in runs logging at WARNING
                logger.warning(
                    f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer wk | weights_proj on the aux stream beside "
                    f"fused_a / q_b / wq_b (LA5 KF) at layer {mla.layer_idx}, {hidden_states_bf.shape[0]} rows"
                )
    else:
        front, iq = _proj_front(mla, hidden_states, None, attn_metadata)
    q, compressed_kv, k_pe, latent_cache, qr = front
    if indexer is None:
        return [q, compressed_kv, k_pe, latent_cache], False
    if not full:
        return [
            q,
            compressed_kv,
            k_pe,
            latent_cache,
            *indexer.pre_indexer_proj(qr, hidden_states, position_ids),
        ], False
    # Indexer.pre_indexer_proj up to the key LayerNorm, unchanged (GEMMs, LayerNorm).
    if iq is None:
        fused_out = indexer._project_k_and_weights(hidden_states_bf)
    if _F3 and _F2 and int(indexer.layer_idx) < _IDXP_LAYERS and _f3_static_ok(indexer):
        _f3_verify(
            indexer, qr, fused_out, position_ids
        )  # eager calls only (warmup decides the row counts)
        if _f2_check["suspend"] and _f2_check.get("f3"):
            # F2 self-check reference of a real run that took F3: the same F3 kernels in the stock (serial,
            # single-stream) order.
            k_fp8, k_scale = _f3_key_only(indexer, fused_out, position_ids, attn_metadata)
            q_fp8, q_scale, w_out = _f3_query(indexer, qr, fused_out, position_ids)
            return [
                q,
                compressed_kv,
                k_pe,
                latent_cache,
                q_fp8,
                k_fp8,
                k_scale,
                w_out,
                q_scale,
            ], True
    return _indexer_qk(
        mla, indexer, qr, fused_out, iq, hidden_states_bf, position_ids, attn_metadata, front
    )


def _proj_front(mla, hidden_states, indexer, attn_metadata):
    """fused_a -> a_norm -> q_b (and the indexer's wq_b when ``indexer`` is given): (q, compressed_kv, k_pe,
    latent_cache, qr), plus wq_b's output or None."""
    qr, compressed_kv, k_pe, latent_cache = _proj_front_norm(mla, hidden_states, attn_metadata)
    q = mla.q_b_proj(qr)
    iq = indexer.wq_b(qr) if indexer is not None else None
    return (q, compressed_kv, k_pe, latent_cache, qr), iq


#: Q4: (rows, path) pairs already printed (the base fused-A path per group row count, on stdout for the run log).
_fa_path_printed = set()
_fa_path = [""]


def _a_side(mla, hidden_states, q_width, kv_width, rope_width):
    """fused_a -> N1: (qr, latent_cache)."""
    _fa_path[0] = "module"
    a, partials = _fused_a(mla, hidden_states)
    if partials is not None:
        _fa_path[0] = f"cublas split-K partials x{partials.shape[0]}"
    key = (
        int(hidden_states.shape[0]) if isinstance(hidden_states, torch.Tensor) else -1,
        _fa_path[0],
    )
    if key not in _fa_path_printed and torch.cuda.is_current_stream_capturing():
        _fa_path_printed.add(key)
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        if rank in (0, 1):
            print(f"[Q4-FA] rank {rank}: fused A at {key[0]} rows (captured): {key[1]}", flush=True)
    if a is not None and (
        a.dtype != torch.bfloat16
        or a.dim() != 2
        or a.shape[1] != q_width + kv_width + rope_width
        or a.stride(1) != 1
        or a.stride(0) % 8 != 0
        or a.data_ptr() % 16 != 0
    ):
        raise RuntimeError(
            f"GLM-5.3 DSA projection: fused A rows {a.dtype} {tuple(a.shape)} {a.stride()} are not BF16 rows of "
            f"{q_width + kv_width + rope_width}"
        )
    qr, latent_cache = mla_a_norm(
        a,
        mla.q_a_layernorm.weight,
        mla.kv_a_layernorm.weight,
        mla.q_a_layernorm.variance_epsilon,
        mla.kv_a_layernorm.variance_epsilon,
        rope_width,
        enable_pdl=get_env_enable_pdl(),
        partials=partials,
    )
    _engaged["a_norm"] += 1
    if _engaged["a_norm"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: q_a / kv_a RMSNorm + latent row in one kernel at layer "
            f"{mla.layer_idx}, {qr.shape[0]} rows"
        )
    return qr, latent_cache


def _proj_front_norm(mla, hidden_states, attn_metadata):
    """fused_a -> N1 (and the aux RoPE fork): (qr, compressed_kv, k_pe, latent_cache). R2 c150stack merge: P4's own-row
    front (``P4_FRONT``) replaces fused_a -> N1 when the previous MoE layer left rows pending; every caller of the
    norm front (``_proj_front``, I-L1's aux branch, F2's fork) takes it."""
    q_width, kv_width, rope_width = mla.q_lora_rank, mla.kv_lora_rank, mla.qk_rope_head_dim
    # Q4 / P4 (dp8tp4 qa_push.py): the previous row-slice MoE layer left this rank's own rows for the A projection
    # with the group all-gather pushed from its epilogue, and the norm polls the gathered rows (``hidden_states``
    # is then a placeholder that nothing reads).
    pending = mla.__dict__.pop("_p4_pending", None)
    if pending is not None:
        qr, latent_cache = P4_FRONT(mla, pending)
    else:
        qr, latent_cache = _a_side(mla, hidden_states, q_width, kv_width, rope_width)
    compressed_kv = latent_cache[:, :kv_width]
    # Generation reads k_pe only through the latent row (RoPE happens in the cache-append kernel); the view has the
    # same values as the A projection's k_pe columns.
    k_pe = latent_cache[:, kv_width:]
    # The MLA RoPE's KV half (cache append, bmm scales) on the aux stream now, beside q_b (mla_qrope.py).
    fork_kv_half(mla, latent_cache, attn_metadata)
    return qr, compressed_kv, k_pe, latent_cache


def _idx_aux_ok(indexer, hidden_states_bf) -> bool:
    """IDX I-L1: whether this full-indexer call runs the indexer projection branch on its private stream."""
    return (
        _IDX_AUX
        and do_multi_stream()
        and torch.cuda.is_current_stream_capturing()
        and isinstance(hidden_states_bf, torch.Tensor)
        and hidden_states_bf.dim() == 2
        and hidden_states_bf.shape[0] <= _IDX_AUX_MAX_ROWS
    )


def idx_aux_join(indexer) -> None:
    """IDX I-L1: the calling stream waits for the indexer projection branch of this layer (no-op when none is
    pending). Called before the indexer's scoring and, for calls that never score, after the sparse attention."""
    if indexer is None:
        return
    ev = indexer.__dict__.pop("_idx_aux_join", None)
    if ev is not None:
        ev.wait()


def _forward_dsa_proj_idx_aux(
    mla, indexer, position_ids, hidden_states, hidden_states_bf, attn_metadata
):
    """IDX I-L1: ``_forward_dsa_proj_fused``'s full-indexer path with the indexer branch on a private stream: the
    same kernels in the same per-stream order, the join deferred to the scoring (``idx_aux_join``)."""
    main = torch.cuda.current_stream()
    aux = private_stream(hidden_states_bf.device.index, "glm53_d8_idx_proj")
    ev_start, ev_qr, ev_done = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()
    ev_start.record(main)
    with torch.cuda.stream(aux):
        ev_start.wait(aux)
        fused_out = indexer._project_k_and_weights(hidden_states_bf)
    _record_stream(hidden_states_bf, aux)
    qr, compressed_kv, k_pe, latent_cache = _proj_front_norm(mla, hidden_states, attn_metadata)
    ev_qr.record(main)
    q = mla.q_b_proj(qr)
    front = (q, compressed_kv, k_pe, latent_cache, qr)
    with torch.cuda.stream(aux):
        ev_qr.wait(aux)
        iq = indexer.wq_b(qr)
        outs, _ = _indexer_qk(
            mla, indexer, qr, fused_out, iq, hidden_states_bf, position_ids, attn_metadata, front
        )
        ev_done.record(aux)
    _record_stream(qr, aux)
    _record_stream(outs[4:], main)
    indexer._idx_aux_join = ev_done
    _engaged["idx_aux"] = _engaged.get("idx_aux", 0) + 1
    if _engaged["idx_aux"] == 1:
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: IDX I-L1 indexer projection branch (wk | weights_proj, wq_b, "
            f"Q/K kernel) on a private stream, joined at the scoring, at layer {mla.layer_idx}, "
            f"{hidden_states_bf.shape[0]} rows"
        )
    return outs, True


def _f2_ok(indexer, hidden_states_bf) -> bool:
    """F2: whether this full-indexer call runs its decode scoring ahead of the MLA query chain (captured
    multi-stream calls; eager calls too under the self-check, which forces the multi-stream forks on)."""
    return (
        _F2
        and not _f2_check["suspend"]
        and do_multi_stream()
        and (torch.cuda.is_current_stream_capturing() or _F2_SELFCHECK)
        and int(indexer.layer_idx) < _IDXP_LAYERS  # the target's layers (not the MTP layer)
        and isinstance(hidden_states_bf, torch.Tensor)
        and hidden_states_bf.dim() == 2
        and hidden_states_bf.shape[0] <= _F2_MAX_ROWS
    )


def _f2_check_call(mla) -> bool:
    """F2 self-check: whether this (eager) call of a target full-indexer layer is checked."""
    indexer = getattr(mla.mqa, "indexer", None)
    return (
        _F2
        and _F2_SELFCHECK
        and not _f2_check["suspend"]
        and indexer is not None
        and int(indexer.layer_idx) < _IDXP_LAYERS
        and not torch.cuda.is_current_stream_capturing()
    )


def _f2_delay(where, state, stream=None) -> None:
    """F2 self-check: a GPU spin on ``stream`` (default: the current one) when this call's delay site is ``where``."""
    if state is not None and state["delay"] == where:
        if stream is None:
            torch.cuda._sleep(_F2_DELAY_CYCLES)
        else:
            with torch.cuda.stream(stream):
                torch.cuda._sleep(_F2_DELAY_CYCLES)


#: Delay sites the self-check cycles through per checked call; "control" runs the stock order as the real run too
#: (stock vs stock: any mismatch there is kernel nondeterminism, not F2).
_F2_CHECK_MODES = ("none", "k", "q", "m", "control")


def _f2_install_capture(indexer) -> None:
    if "forward_from_projected" not in indexer.__dict__:
        import types

        indexer.forward_from_projected = types.MethodType(_f2_forward_from_projected, indexer)


def _f2_stock_run(mla, position_ids, hidden_states, attn_metadata, out, cap) -> None:
    """F2 self-check: the layer in the stock order (F2 off, single stream) into ``out``, capturing its decode top-k and
    FP8 query pack into ``cap``."""
    prev = mla.__dict__.get("_attn_forward_gen")

    def capture_attention(*args, **kwargs):
        qq = kwargs.get("quant_q_buffer")
        if qq is not None:
            cap["quant_q"] = qq.clone()
        if prev is not None:
            return prev(*args, **kwargs)
        return type(mla)._attn_forward_gen(mla, *args, **kwargs)

    _f2_install_capture(mla.mqa.indexer)
    _f2_check["suspend"] = True
    _f2_check["ref"] = cap
    mla._attn_forward_gen = capture_attention
    try:
        mla.mqa.prepare_sparse_write(attn_metadata)
        proj_outputs, written = _forward_dsa_proj_fused(
            mla, position_ids, hidden_states, attn_metadata
        )
        q, compressed_kv, k_pe, latent_cache = proj_outputs[:4]
        _forward_dsa_attn_generation(
            mla, q, compressed_kv, k_pe, latent_cache, proj_outputs[4:], position_ids, attn_metadata, out, written,
        )  # fmt: skip
    finally:
        if prev is None:
            mla.__dict__.pop("_attn_forward_gen", None)
        else:
            mla._attn_forward_gen = prev
        _f2_check["suspend"] = False
        _f2_check["ref"] = None


def _f2_gvr_prior(mla, attn_metadata):
    """The (view, snapshot) of this layer's GVR prior rows when its top-k reads them, else None."""
    indexer = mla.mqa.indexer
    if not getattr(indexer.top_k, "needs_gvr_prior", False):
        return None
    prior = getattr(attn_metadata, "gvr_prior_indices", None)
    if prior is None:
        return None
    dst = prior[attn_metadata.kv_cache_manager.layer_offsets[indexer.layer_idx]]
    return dst, dst.clone()


def _f2_selfcheck_call(hooks, mla, position_ids, hidden_states, attn_metadata, attn_output) -> None:
    """F2 self-check of one eager call: the real run (F2 with the captured step's multi-stream forks and this call's
    delay site, or the stock order for "control"), then the stock order on copies; top-k, FP8 query pack and attention
    output compared bit for bit."""
    _f2_check["issued"] += 1
    _f2_check["f3"] = None
    mode = _F2_CHECK_MODES[_f2_check["issued"] % len(_F2_CHECK_MODES)]
    prior = _f2_gvr_prior(mla, attn_metadata)
    real_out = attn_output[0]
    if mode == "control":
        state = {"delay": mode}
        # Stock vs stock: both runs take F3 or neither (decided once, before either run's eager verify).
        _f2_check["f3"] = _f3_ok(mla.mqa.indexer, int(attn_metadata.num_tokens))
        _f2_stock_run(mla, position_ids, hidden_states, attn_metadata, real_out, state)
    else:
        _f2_check["mode"] = mode
        try:
            with with_multi_stream(True):
                hooks._forward(mla, position_ids, hidden_states, attn_metadata, attn_output)
        finally:
            _f2_check["mode"] = None
        state = mla.__dict__.pop("_f2_check", None)
        if state is None:
            return  # F2 did not take this call (rows / layer): nothing to compare
        _f2_check["f3"] = bool(state.get("f3"))
    f3 = bool(_f2_check["f3"])
    n = attn_metadata.num_tokens
    torch.cuda.synchronize()
    real = real_out[:n].clone()
    if prior is not None:
        prior[0].copy_(prior[1])  # the GVR prior as the real run's scoring saw it
    ref_out = torch.empty_like(real_out)
    ref = {}
    _f2_stock_run(mla, position_ids, hidden_states, attn_metadata, ref_out, ref)
    torch.cuda.synchronize()
    _f2_check["f3"] = None

    def same(a, b):
        if a is None or b is None or a.shape != b.shape:
            return None
        return bool(torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)))

    comp = {
        "topk": same(state.get("topk"), ref.get("topk")),
        "quant_q": same(state.get("quant_q"), ref.get("quant_q")),
        "out": same(real, ref_out[:n]),
    }
    ok = comp["out"] is True and comp["topk"] is True and comp["quant_q"] is True
    layer = int(mla.mqa.indexer.layer_idx)
    by = _f2_check["by"].setdefault((int(n), mode + ("+F3" if f3 else "")), [0, 0])
    by[0] += 1
    _f2_check["n"] += 1
    if not ok:
        by[1] += 1
        _f2_check["fail"] += 1
        print(
            f"[F2 CHECK] rank {_idxp_rank()}: MISMATCH layer {layer} rows {n} mode {mode}{' F3' if f3 else ''}: "
            f"bit-identical top-k {comp['topk']} query pack {comp['quant_q']} attention output {comp['out']}",
            flush=True,
        )
    if _f2_check["n"] % _F2_CHECK_EVERY == 1 or not ok:
        summary = " ".join(
            f"r{r}/{d}:{c}-{f}" for (r, d), (c, f) in sorted(_f2_check["by"].items())
        )
        print(
            f"[F2 CHECK] rank {_idxp_rank()}: {_f2_check['n']} checks, {_f2_check['fail']} mismatches "
            f"(rows/mode:checks-mismatches {summary})",
            flush=True,
        )


def _f2_forward_from_projected(
    self, metadata, hidden_states, indexer_intermediates, is_generation=None
):
    """F2: ``Indexer.forward_from_projected`` that returns the decode top-k the projection already computed for this
    call (kept in ``_f2_topk``), else the built-in method."""
    topk = self.__dict__.pop("_f2_topk", None)
    if topk is None:
        out = type(self).forward_from_projected(
            self, metadata, hidden_states, indexer_intermediates, is_generation
        )
        ref = _f2_check["ref"]
        if ref is not None and is_generation:
            ref["topk"] = out.clone()  # the self-check's stock-order top-k
        return out
    if not is_generation or topk.shape[0] != hidden_states.shape[0]:
        raise RuntimeError(
            f"F2: the kept decode top-k {tuple(topk.shape)} does not match this prediction call "
            f"(generation {is_generation}, {hidden_states.shape[0]} rows)"
        )
    return topk


def _f3_static_ok(indexer) -> bool:
    ok = indexer.__dict__.get("_f3_ok")
    if ok is None:
        w = getattr(indexer.wq_b, "weight", None)
        ok = (
            w is not None
            and w.dtype == torch.bfloat16
            and w.is_contiguous()
            and tuple(w.shape) == (HEADS * HEAD_DIM, 2048)
            and not getattr(indexer.wq_b, "has_any_quant", False)
            and getattr(indexer.wq_b, "bias", None) is None
        )
        indexer._f3_ok = ok
    return ok


def _f3_placeholders(device, rows):
    """Unread query / head-weight operands of the key-only IndexerQKQuant launch (made outside any capture)."""
    zq = _f3_state["zq"].get(device)
    if zq is None:
        zq = _f3_state["zq"][device] = (
            torch.zeros((64, HEADS * HEAD_DIM), dtype=torch.bfloat16, device=device),
            torch.zeros((64, HEADS), dtype=torch.bfloat16, device=device),
        )
    return zq[0][:rows], zq[1][:rows]


def _f3_key_inputs(indexer, fused_out):
    """The key operand and LayerNorm fold of IndexerQKQuant for this call (as ``_indexer_qk_impl`` decides it)."""
    indexer_k = fused_out[:, : indexer.head_dim]
    ln_tree = _key_ln_tree(indexer, indexer_k)
    if ln_tree:
        ln_w, ln_b = _key_ln_params(indexer.k_norm)
        return indexer_k, ln_tree, ln_w, ln_b
    return indexer.k_norm(indexer_k), LN_TREE_NONE, None, None


def _f3_key_only(indexer, fused_out, position_ids, attn_metadata):
    """F3: the key half of IndexerQKQuant (LayerNorm fold, RoPE, e4m3, the indexer K-cache write): (k_fp8, k_scale)."""
    ik, ln_tree, ln_w, ln_b = _f3_key_inputs(indexer, fused_out)
    k_cache, slots, slots_scale, cache_rows = None, None, None, 0
    if attn_metadata.kv_cache_manager is not None and attn_metadata.slot_mapping_fp8 is not None:
        k_cache = attn_metadata.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx)
        slots, slots_scale = attn_metadata.slot_mapping_fp8, attn_metadata.slot_mapping_scale
        cache_rows = attn_metadata.num_tokens
    rope = indexer.rotary_emb
    zq, zw = _f3_placeholders(fused_out.device, fused_out.shape[0])
    _, _, _, k_fp8, k_scale = indexer_qk_quant(
        zq,
        ik,
        zw,
        position_ids.view(-1),
        rope.rotary_cos_sin.view(rope.max_positions, -1),
        indexer.weight_scale_factor,
        indexer.scale_fmt == "ue8m0",
        k_cache=k_cache,
        slot_mapping_fp8=slots,
        slot_mapping_scale=slots_scale,
        cache_rows=cache_rows,
        enable_pdl=get_env_enable_pdl(),
        ln_tree=ln_tree,
        k_norm_weight=ln_w,
        k_norm_bias=ln_b,
        key_only=True,
    )
    return k_fp8, k_scale


def _f3_query(indexer, qr, fused_out, position_ids, q_bf16=None, use_pdl=None):
    """F3: idxq (wq_b + the query quantization): (q_fp8, q_scale, weights)."""
    from ..glm_5_3_nvfp4__sm_103__dp8tp4.kernels.idxq import idx_q

    rope = indexer.rotary_emb
    return idx_q(
        qr,
        indexer.wq_b.weight,
        fused_out[:, indexer.head_dim : indexer.head_dim + indexer.n_heads],
        position_ids.view(-1),
        rope.rotary_cos_sin.view(rope.max_positions, -1),
        indexer.weight_scale_factor,
        indexer.scale_fmt == "ue8m0",
        cluster_k=_F3_CLUSTER,
        q_bf16=q_bf16,
        use_pdl=get_env_enable_pdl() if use_pdl is None else use_pdl,
    )


def _f3_verify(indexer, qr, fused_out, position_ids) -> None:
    """F3: on an eager call, idxq's query outputs vs IndexerQKQuant on idxq's own BF16 GEMM output, and the key-only
    launch vs the full one (no cache write), bit for bit, plus the variants a capture launches (PDL, no BF16 output)
    equal to those, so they are compiled outside any capture; records the row count's verdict."""
    rows = int(qr.shape[0])
    state = _f3_state["checked"].get(rows, 0)
    if state is False or state >= _F3_VERIFY_CALLS or torch.cuda.is_current_stream_capturing():
        return
    from ..glm_5_3_nvfp4__sm_103__dp8tp4.kernels.idxq import MAX_ROWS as _IDXQ_ROWS

    if rows > _IDXQ_ROWS or qr.stride(0) % 8 != 0 or qr.data_ptr() % 16 != 0:
        _f3_state["checked"][rows] = False
        return
    qb = torch.empty((rows, HEADS * HEAD_DIM), dtype=torch.bfloat16, device=qr.device)
    f8, fs, fw = _f3_query(indexer, qr, fused_out, position_ids, q_bf16=qb, use_pdl=False)
    # The captured variant (the run's PDL setting, no BF16 output): compiled here, outside any capture; same outputs.
    p8, ps, pw = _f3_query(indexer, qr, fused_out, position_ids)
    ik, ln_tree, ln_w, ln_b = _f3_key_inputs(indexer, fused_out)
    rope = indexer.rotary_emb
    args = (
        position_ids.view(-1),
        rope.rotary_cos_sin.view(rope.max_positions, -1),
        indexer.weight_scale_factor,
        indexer.scale_fmt == "ue8m0",
    )
    kw = dict(enable_pdl=False, ln_tree=ln_tree, k_norm_weight=ln_w, k_norm_bias=ln_b)
    ref = indexer_qk_quant(qb, ik, fused_out[:, indexer.head_dim :], *args, **kw)
    zq, zw = _f3_placeholders(qr.device, rows)
    key = indexer_qk_quant(zq, ik, zw, *args, key_only=True, **kw)
    # The captured key-only variant (the run's PDL setting; the K-cache operands are runtime arguments, not part of the
    # compiled variant), compiled here too; no cache write.
    kwp = dict(kw, enable_pdl=get_env_enable_pdl())
    keyp = indexer_qk_quant(zq, ik, zw, *args, key_only=True, **kwp)

    def same(a, b):
        return bool(torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)))

    pairs = (
        (f8, ref[0]), (fs, ref[1]), (fw, ref[2]), (key[3], ref[3]), (key[4], ref[4]),
        (p8, f8), (ps, fs), (pw, fw), (keyp[3], key[3]), (keyp[4], key[4]),
    )  # fmt: skip
    ok = all(same(a, b) for a, b in pairs)
    _f3_state["checked"][rows] = state + 1 if ok else False
    if rows not in _f3_state["logged"] or not ok:
        _f3_state["logged"].add(rows)
        print(
            f"[F3] rank {_idxp_rank()}: idxq at {rows} rows (C{_F3_CLUSTER}): query outputs vs IndexerQKQuant "
            f"on its own GEMM output, key-only vs full and the captured variants "
            f"{'bit for bit' if ok else 'DIFFER: F3 off at this row count'}",
            flush=True,
        )


def _f3_ok(indexer, rows) -> bool:
    return (
        _F3
        and _f3_static_ok(indexer)
        and isinstance(_f3_state["checked"].get(rows, 0), int)
        and _f3_state["checked"].get(rows, 0) >= _F3_VERIFY_CALLS
    )


def _forward_dsa_proj_f2(
    mla, indexer, position_ids, hidden_states, hidden_states_bf, attn_metadata
):
    """F2: ``_forward_dsa_proj_fused``'s full-indexer path with the decode scoring issued ahead of the MLA query
    chain; the query chain's q_b goes to a private stream (``mla._f2_qstream``), whose remainder
    ``_forward_dsa_attn_generation`` runs there too (``_f2_attention``)."""
    dev = hidden_states_bf.device.index
    main = torch.cuda.current_stream()
    kstream = private_stream(dev, "glm53_d8_f2_k")
    qstream = private_stream(dev, "glm53_d8_f2_q")
    ev_start, ev_k, ev_qk = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()
    check = None
    if not torch.cuda.is_current_stream_capturing():
        # F2 self-check call (eager): this call's delay site (_f2_selfcheck_call picked it).
        check = {"delay": _f2_check.get("mode") or "none"}
    f3 = _f3_ok(indexer, int(hidden_states_bf.shape[0]))
    if check is not None:
        check["f3"] = f3  # the self-check's stock reference takes F3 exactly when this run did
    ev_kc = torch.cuda.Event() if f3 else None
    # Edge F2-1 (ev_start): wk | weights_proj reads the layer input the calling stream gathered.
    ev_start.record(main)
    with torch.cuda.stream(kstream):
        ev_start.wait(kstream)
        _f2_delay("k", check)
        fused_out = indexer._project_k_and_weights(hidden_states_bf)
        ev_k.record(kstream)
        if f3:
            # Edge F3-1 (K stream order): the key half reads wk | weights_proj's key columns, writes the K-cache rows.
            kq = _f3_key_only(indexer, fused_out, position_ids, attn_metadata)
            ev_kc.record(kstream)
    _record_stream((hidden_states_bf, position_ids), kstream)
    _f2_delay("m", check)  # delays N1 (the q rows q_b reads)
    qr, compressed_kv, k_pe, latent_cache = _proj_front_norm(mla, hidden_states, attn_metadata)
    q = None
    if _F2_FORK == "n1":
        # Edge F2-3' (ev_n1, fork "n1"): q_b reads N1's q rows.
        ev_n1 = torch.cuda.Event()
        ev_n1.record(main)
        with torch.cuda.stream(qstream):
            ev_n1.wait(qstream)
            _f2_delay("q", check)
            q = mla.q_b_proj(qr)
    if f3:
        # Edge F3-2 (ev_k): idxq's epilogue reads the head weights from wk | weights_proj's output.
        ev_k.wait(main)
        _record_stream(fused_out, main)
        q_fp8, q_scale, w_out = _f3_query(indexer, qr, fused_out, position_ids)
        # Edge F3-3 (ev_kc): the scoring's logits read this step's indexer K-cache rows (key-only launch on K).
        ev_kc.wait(main)
        k_fp8, k_scale = kq
        _record_stream((k_fp8, k_scale), main)
        outs = [None, compressed_kv, k_pe, latent_cache, q_fp8, k_fp8, k_scale, w_out, q_scale]
        written = True
        _engaged["f3"] = _engaged.get("f3", 0) + 1
        rows = int(hidden_states_bf.shape[0])
        if ("cap", rows) not in _f3_state["logged"] and torch.cuda.is_current_stream_capturing():
            _f3_state["logged"].add(("cap", rows))
            print(
                f"[F3] rank {_idxp_rank()}: idxq (wq_b + query quantization, C{_F3_CLUSTER}) and the key-only "
                f"launch on the K stream at layer {mla.layer_idx}, {rows} rows",
                flush=True,
            )
    else:
        iq = indexer.wq_b(qr)
        # Edge F2-2 (ev_k): the Q/K kernel (or the key LayerNorm) reads the key and the head weights.
        ev_k.wait(main)
        _record_stream(fused_out, main)
        outs, written = _indexer_qk(
            mla,
            indexer,
            qr,
            fused_out,
            iq,
            hidden_states_bf,
            position_ids,
            attn_metadata,
            (None, compressed_kv, k_pe, latent_cache, qr),
        )
    # Edge F2-3 (ev_qk, fork "qk"): the query chain starts after the Q/K kernel, so wq_b and the Q/K kernel run alone
    # after N1.
    if q is None:
        ev_qk.record(main)
        with torch.cuda.stream(qstream):
            ev_qk.wait(qstream)
            _f2_delay("q", check)
            q = mla.q_b_proj(qr)
    # qr (q_b's input) and the latent rows (the built-in RoPE kernel's KV half, on qstream) are the calling stream's.
    _record_stream((qr, latent_cache), qstream)
    # The decode scoring now, on the calling stream; the attention call takes its result (_f2_forward_from_projected).
    num_tokens = attn_metadata.num_tokens
    inter = [t[:num_tokens] for t in outs[4:]]
    _f2_install_capture(indexer)
    indexer._f2_topk = type(indexer).forward_from_projected(
        indexer, attn_metadata, inter[0], inter, is_generation=True
    )
    if check is not None:
        check["topk"] = (
            indexer._f2_topk.clone()
        )  # the shared top-k buffer is rewritten by the stock recompute
        mla._f2_check = check
    mla._f2_qstream = qstream
    outs[0] = q
    rows = int(hidden_states_bf.shape[0])
    _engaged["f2"] = _engaged.get("f2", 0) + 1
    if rows not in _f2_logged:
        _f2_logged.add(rows)
        fag = mla.__dict__.get("forward_absorption_generation")
        chain = (
            getattr(getattr(fag, "__func__", fag), "__name__", "built-in")
            if fag is not None
            else "built-in"
        )
        print(
            f"[F2] rank {_idxp_rank()}: decode scoring ahead of the MLA query chain at layer {mla.layer_idx}, "
            f"{rows} rows (query chain {chain} on a private stream, joined at the attention call)",
            flush=True,
        )
    return outs, written


def _f2_attention(mla, qstream, run):
    """F2: ``run()`` (the module's ``forward_generation_sparse_attn``) with its query chain on ``qstream`` and its
    attention call (``_attn_forward_gen``: the top-k convert and the sparse MLA) back on the calling stream after
    joining ``qstream``; the code after the attention call (w_uv) stays on the calling stream."""
    main = torch.cuda.current_stream()
    ev_q = torch.cuda.Event()
    joined = [False]
    prev = mla.__dict__.get("_attn_forward_gen")

    def attn_forward_gen(*args, **kwargs):
        # Edge F2-4 (ev_q): the attention reads the query chain's FP8 query, bmm scales and offsets, and the KV row
        # its RoPE kernel appended (built-in path); Q-P2's KV half reached qstream through its own join (evs[1]).
        ev_q.record(qstream)
        _record_stream((args, kwargs), main)
        torch.cuda.set_stream(main)
        ev_q.wait(main)
        joined[0] = True
        check = mla.__dict__.get("_f2_check")
        if check is not None and kwargs.get("quant_q_buffer") is not None:
            check["quant_q"] = kwargs[
                "quant_q_buffer"
            ].clone()  # after the join: what the sparse MLA reads
        if prev is not None:
            return prev(*args, **kwargs)
        return type(mla)._attn_forward_gen(mla, *args, **kwargs)

    mla._attn_forward_gen = attn_forward_gen
    torch.cuda.set_stream(qstream)
    try:
        run()
    finally:
        if prev is None:
            mla.__dict__.pop("_attn_forward_gen", None)
        else:
            mla._attn_forward_gen = prev
        if not joined[0]:
            # Edge F2-5 (fallback): no attention call ran; join qstream before anything else on the calling stream.
            ev_end = torch.cuda.Event()
            ev_end.record(qstream)
            torch.cuda.set_stream(main)
            ev_end.wait(main)
        torch.cuda.set_stream(main)


def _idxp_rank() -> int:
    import os

    return int(os.environ.get("SLURM_PROCID", os.environ.get("RANK", "0")))


def _idxp_recorded(layer_idx, hidden_states_bf):
    """IDXPROJ oracle "proj": the persistent recorded (q_fp8, q_scale, weights, k_fp8, k_scale) of (this rank,
    ``layer_idx``, rows), or None (that key keeps the real projection). Every dump of this rank is loaded at the
    first call, which must be eager; k_fp8 / k_scale are zeros (a decode step never reads them: the K-cache write is
    skipped and the scoring reads q_fp8 and weights only)."""
    import os
    from pathlib import Path

    if not isinstance(hidden_states_bf, torch.Tensor) or hidden_states_bf.dim() != 2:
        return None
    rec = _idxp_state["rec"]
    if rec is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "IDXPROJ oracle: the recorded indexer outputs were not loaded before CUDA-graph capture"
            )
        directory = os.environ.get("IDXP_DIR", "")
        if not directory:
            raise RuntimeError("IDXPROJ oracle: _IDXP_ORACLE is set but IDXP_DIR is not")
        dev = hidden_states_bf.device
        rec = {}
        for f in sorted(Path(directory).glob(f"rank{_idxp_rank()}_L*_R*.pt")):
            layer, nrows = f.stem.split("_")[1:]
            d = torch.load(f, map_location="cpu")
            rows = int(nrows[1:])
            rec[(int(layer[1:]), rows)] = (
                d["q_fp8"].to(dev).view(torch.float8_e4m3fn).contiguous(),
                d["q_scale"].to(dev).contiguous(),
                d["weights"].to(dev).contiguous(),
                torch.zeros((rows, HEAD_DIM), dtype=torch.float8_e4m3fn, device=dev),
                torch.zeros((rows, 1), dtype=torch.float32, device=dev),
            )
        _idxp_state["rec"] = rec
        print(
            f"[IDXP ORACLE] rank {_idxp_rank()}: loaded {len(rec)} recorded indexer keys from {directory}",
            flush=True,
        )
    key = (int(layer_idx), int(hidden_states_bf.shape[0]))
    got = rec.get(key)
    if got is not None and key not in _idxp_state["hits"]:
        _idxp_state["hits"].add(key)
        print(
            f"[IDXP ORACLE] rank {_idxp_rank()}: projection removed at layer {key[0]}, {key[1]} rows "
            f"(key {len(_idxp_state['hits'])}, capturing={torch.cuda.is_current_stream_capturing()})",
            flush=True,
        )
    return got


def _idxp_dump(layer_idx, outs) -> None:
    """IDXPROJ ``_IDXP_IO == "dump"``: save this call's (q_fp8, q_scale, weights) at its key's IDXP_DUMP_AFTER-th
    eager call."""
    import os
    from pathlib import Path

    if torch.cuda.is_current_stream_capturing():
        return
    q_fp8, q_scale, weights = outs[4], outs[8], outs[7]
    key = (int(layer_idx), int(q_fp8.shape[0]))
    n = _idxp_state["calls"][key] = _idxp_state["calls"].get(key, 0) + 1
    if n != int(os.environ.get("IDXP_DUMP_AFTER", "60")):
        return
    directory = Path(os.environ["IDXP_DIR"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"rank{_idxp_rank()}_L{key[0]}_R{key[1]}.pt"
    torch.save(
        {
            "q_fp8": q_fp8.detach().view(torch.uint8).contiguous().cpu(),
            "q_scale": q_scale.detach().contiguous().cpu(),
            "weights": weights.detach().contiguous().cpu(),
        },
        str(path) + ".tmp",
    )
    os.replace(str(path) + ".tmp", path)
    _idxp_state["dumped"] += 1
    if _idxp_state["dumped"] == 1:
        print(
            f"[IDXP ORACLE] rank {_idxp_rank()}: dumping indexer decode outputs to {directory} (first {path.name})",
            flush=True,
        )


def _indexer_qk(
    mla, indexer, qr, fused_out, iq, hidden_states_bf, position_ids, attn_metadata, front
):
    """The indexer's key LayerNorm decision, wq_b (unless already run) and the Q/K kernel; the projection's outputs."""
    outs, written = _indexer_qk_impl(
        mla, indexer, qr, fused_out, iq, hidden_states_bf, position_ids, attn_metadata, front
    )
    if _IDXP_IO == "dump" and int(indexer.layer_idx) < _IDXP_LAYERS:
        _idxp_dump(indexer.layer_idx, outs)
    return outs, written


def _indexer_qk_impl(
    mla, indexer, qr, fused_out, iq, hidden_states_bf, position_ids, attn_metadata, front
):
    """The indexer's key LayerNorm decision, wq_b (unless already run) and the Q/K kernel; the projection's outputs."""
    q, compressed_kv, k_pe, latent_cache, _ = front
    indexer_k, weights = fused_out.split([indexer.head_dim, indexer.n_heads], dim=-1)
    indexer_k = indexer_k.to(hidden_states_bf.dtype)
    if weights.dtype != torch.bfloat16 or indexer_k.dtype != torch.bfloat16:
        raise RuntimeError(f"GLM-5.3 DSA indexer: BF16 projection expected, got {fused_out.dtype}")
    ln_tree = _key_ln_tree(indexer, indexer_k)
    if iq is None:
        iq = indexer.wq_b(qr)
    if ln_tree:
        # Key LayerNorm fold: the key LayerNorm runs inside the Q/K kernel (same bits as the process's inductor kernel).
        ik = indexer_k
        ln_w, ln_b = _key_ln_params(indexer.k_norm)
    else:
        ik = indexer.k_norm(indexer_k)
        ln_w = ln_b = None
    # RoPE + FP8 Q/K + head weights + the key's K-cache write in one kernel.
    k_cache, slots, slots_scale, cache_rows = None, None, None, 0
    if attn_metadata.kv_cache_manager is not None and attn_metadata.slot_mapping_fp8 is not None:
        k_cache = attn_metadata.kv_cache_manager.get_indexer_k_cache_buffers(indexer.layer_idx)
        slots, slots_scale = attn_metadata.slot_mapping_fp8, attn_metadata.slot_mapping_scale
        cache_rows = attn_metadata.num_tokens
    rope = indexer.rotary_emb
    q_fp8, q_scale, weights, k_fp8, k_scale = indexer_qk_quant(
        iq,
        ik,
        weights,
        position_ids.view(-1),
        rope.rotary_cos_sin.view(rope.max_positions, -1),
        indexer.weight_scale_factor,
        indexer.scale_fmt == "ue8m0",
        k_cache=k_cache,
        slot_mapping_fp8=slots,
        slot_mapping_scale=slots_scale,
        cache_rows=cache_rows,
        enable_pdl=get_env_enable_pdl(),
        ln_tree=ln_tree,
        k_norm_weight=ln_w,
        k_norm_bias=ln_b,
    )
    _engaged["indexer_qk"] += 1
    if ln_tree:
        _engaged["key_ln"] += 1
        if _engaged["key_ln"] == 1:
            logger.info(
                f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer key LayerNorm folded into the Q/K kernel at layer "
                f"{indexer.layer_idx}, {iq.shape[0]} rows (inductor tree {ln_tree})"
            )
    if _engaged["indexer_qk"] == 1:
        logger.info(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer RoPE + FP8 Q/K + head weights + K-cache write in one "
            f"kernel at layer {indexer.layer_idx}, {iq.shape[0]} rows ({cache_rows} written)"
        )
    return [q, compressed_kv, k_pe, latent_cache, q_fp8, k_fp8, k_scale, weights, q_scale], True


# Key LayerNorm fold: rows -> [tree, eager calls checked] (tree False: the fold differs, keep the LayerNorm).
_KEY_LN = {}
#: Synthetic wide-exponent key batches at the first check per row count (same shape and strides as the call). The trees
#: differ in ~1 % of such rows (microbenchmark), so 32 batches catch a wrong tree with high probability even at 6 rows;
#: the kept inductor config decides the tree, this is the check on it.
_KEY_LN_SYNTHETIC = 32
#: 2 ** e for e in [-20, 20] (the synthetic keys' exponents), built on the host: the check must not run a jiterator op
#: (``torch.exp2`` NVRTC-compiles at its first call, ~100+ ms with PyTorch's kernel cache unwritable).
_POW2 = {}


def _pow2(device):
    t = _POW2.get(device)
    if t is None:
        t = _POW2[device] = torch.tensor([2.0**i for i in range(-20, 21)], dtype=torch.float32).to(
            device
        )
    return t


def _ln_checks_allowed() -> bool:
    """The fold's eager checks (and the inductor scan, LayerNorm and Q/K calls they make) run only inside the
    engine's warmup: a served step never checks or compiles. A row count first seen outside warmup keeps the
    LayerNorm launch (the built-in path, no check)."""
    try:
        from tensorrt_llm._torch.moe.fused_moe.moe_comm_timeout_guard import _DEFAULT_GUARD
    except (
        Exception
    ):  # pragma: no cover - older trees without the guard: never check after the first capture
        return not _KEY_LN_CAPTURED
    return bool(_DEFAULT_GUARD.in_warmup)


#: Set at the first capture that asks for a tree (only consulted where the warmup flag is unavailable).
_KEY_LN_CAPTURED = False


def _key_ln_static_ok(norm) -> bool:
    ok = norm.__dict__.get("_la4_key_ln_ok")
    if ok is None:
        from tensorrt_llm._torch.modules.layer_norm import LayerNorm

        weight, bias = getattr(norm, "weight", None), getattr(norm, "bias", None)
        ok = (
            type(norm) is LayerNorm
            and weight is not None
            and bias is not None
            and tuple(weight.shape) == (HEAD_DIM,)
            and tuple(bias.shape) == (HEAD_DIM,)
            and weight.dtype in (torch.float32, torch.bfloat16)
            and bias.dtype in (torch.float32, torch.bfloat16)
            and float(norm.variance_epsilon) == 1e-6
        )
        norm._la4_key_ln_ok = ok
    return ok


def _key_ln_params(norm):
    """The LayerNorm's weight / bias as contiguous FP32 (the inductor kernel converts them the same, exactly)."""
    p = norm.__dict__.get("_la4_key_ln_params")
    if p is None:
        p = (
            norm.weight.detach().to(torch.float32).contiguous(),
            norm.bias.detach().to(torch.float32).contiguous(),
        )
        norm.__dict__["_la4_key_ln_params"] = p
    return p


def _inductor_ln_trees(rows: int):
    """The reduction trees of the inductor LayerNorm(128) kernels this process kept: the static one-row graph's for
    ``rows == 1``, else the dynamic graphs' (XBLOCK 1 -> 64-thread tree, 8 / 32 -> 16-thread tree, 2 warps)."""
    try:
        from torch._inductor.codecache import PyCodeCache
        from torch._inductor.runtime.triton_heuristics import CachingAutotuner
    except Exception:
        return set(), "inductor runtime unavailable"
    trees, seen = set(), []
    for mod in list(PyCodeCache.modules):
        for name, obj in list(vars(mod).items()):
            if (
                not isinstance(obj, CachingAutotuner)
                or "native_layer_norm" not in name
                or "backward" in name
            ):
                continue
            hints = obj.size_hints or {}
            if hints.get("r0_") != HEAD_DIM or (hints.get("x", 1) == 1) != (rows == 1):
                continue
            if len(obj.launchers) != 1:
                continue
            cfg = obj.launchers[0].config
            xb, nw = cfg.kwargs.get("XBLOCK"), cfg.num_warps
            seen.append(f"XB{xb}/w{nw}")
            if nw == 2 and xb == 1:
                trees.add(LN_TREE_64)
            elif nw == 2 and xb in (8, 32):
                trees.add(LN_TREE_16)
            else:
                trees.add(None)
    return trees, ",".join(seen) or "none"


def _key_ln_tree(indexer, indexer_k) -> int:
    """The LayerNorm tree under which the Q/K kernel may normalize ``indexer_k`` itself at this row count, or 0.

    Decided on the first eager calls per row count: the kept inductor kernel's config (one tree, from its
    autotuner), then the folded key equal bit for bit to ``indexer.k_norm`` on this call's key and on synthetic
    wide-exponent keys of the same shape and strides. A row count first seen inside a capture keeps the LayerNorm.
    """
    norm = indexer.k_norm
    if (
        not _key_ln_static_ok(norm)
        or indexer_k.dtype != torch.bfloat16
        or indexer_k.dim() != 2
        or indexer_k.shape[1] != HEAD_DIM
        or indexer_k.stride(1) != 1
        or indexer_k.stride(0) % 4 != 0
        or indexer_k.data_ptr() % 8 != 0
    ):
        return LN_TREE_NONE
    rows = indexer_k.shape[0]
    state = _KEY_LN.get(rows)
    if torch.cuda.is_current_stream_capturing():
        global _KEY_LN_CAPTURED
        _KEY_LN_CAPTURED = True
        return state[0] if state and state[0] else LN_TREE_NONE
    if state is not None and (state[0] is False or state[1] >= _LEARN_CALLS):
        return state[0] or LN_TREE_NONE
    if not _ln_checks_allowed():
        # Served step: no check, no compile. A row count checked in warmup keeps its tree; any other keeps the
        # LayerNorm launch.
        return state[0] if state is not None and state[0] and state[1] > 0 else LN_TREE_NONE
    ref = norm(indexer_k)
    if state is None:
        trees, seen = _inductor_ln_trees(rows)
        if len(trees) != 1 or None in trees:
            _KEY_LN[rows] = [False, 0]
            logger.warning(
                f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer key LayerNorm at {rows} rows runs inductor "
                f"config(s) {seen}: not one known reduction tree; keeping the LayerNorm launch"
            )
            return LN_TREE_NONE
        state = _KEY_LN[rows] = [trees.pop(), 0]
        state.append(seen)
    tree = state[0]
    w32, b32 = _key_ln_params(norm)
    ok = _key_ln_same(indexer, indexer_k, ref, tree, w32, b32)
    if ok and state[1] == 0:
        gen = torch.Generator(device=indexer_k.device).manual_seed(1234 + rows + 7 * state[1])
        scratch = torch.empty(
            (rows, indexer_k.stride(0)), dtype=torch.bfloat16, device=indexer_k.device
        )
        for _ in range(_KEY_LN_SYNTHETIC):
            x = torch.randn(scratch.shape, device=scratch.device, generator=gen)
            e = torch.randint(0, 41, scratch.shape, device=scratch.device, generator=gen)
            scratch.copy_(x * _pow2(scratch.device)[e])
            k = scratch[:, :HEAD_DIM]
            if not _key_ln_same(indexer, k, norm(k), tree, w32, b32):
                ok = False
                break
    if not ok:
        _KEY_LN[rows] = [False, 0]
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: folded indexer key LayerNorm (tree {tree}, inductor "
            f"{state[2] if len(state) > 2 else '?'}) differs from the module at {rows} rows; keeping the LayerNorm"
        )
        return LN_TREE_NONE
    if state[1] == 0:
        # warning level: the one line per row count that shows the fold engaged in runs logging at WARNING
        logger.warning(
            f"modeling_v2 GLM-5.3 SM103 DEP16 MegaMoE: indexer key LayerNorm at {rows} rows = inductor "
            f"{state[2] if len(state) > 2 else '?'} -> folded with reduction tree {tree}"
        )
    state[1] += 1
    return tree


def _key_ln_same(indexer, k, ref, tree, w32, b32) -> bool:
    """Whether the Q/K kernel's in-kernel LayerNorm of ``k`` equals ``ref`` (the module's output) bit for bit."""
    rows = k.shape[0]
    key_out = torch.empty((rows, HEAD_DIM), dtype=torch.bfloat16, device=k.device)
    dummy_q = torch.zeros((rows, HEADS * HEAD_DIM), dtype=torch.bfloat16, device=k.device)
    dummy_w = torch.zeros((rows, HEADS), dtype=torch.bfloat16, device=k.device)
    dummy_pos = torch.zeros((rows,), dtype=torch.int32, device=k.device)
    rope = indexer.rotary_emb
    indexer_qk_quant(
        dummy_q,
        k,
        dummy_w,
        dummy_pos,
        rope.rotary_cos_sin.view(rope.max_positions, -1),
        1.0,
        True,
        enable_pdl=False,
        ln_tree=tree,
        k_norm_weight=w32,
        k_norm_bias=b32,
        key_out=key_out,
    )
    return torch.equal(key_out.view(torch.int16), ref.contiguous().view(torch.int16))


def _indexer_ok(indexer) -> bool:
    ok = indexer.__dict__.get("_d32a_qk_ok")
    if ok is None:
        rope = indexer.rotary_emb
        ok = (
            not indexer.projection_free
            and not indexer.use_fp4
            # BF16 wk | weights_proj GEMM (TRTLLM_DSA_INDEXER_BF16): the head weights reach the scaling as BF16.
            and getattr(indexer, "_indexer_bf16", False)
            and not getattr(indexer, "_deterministic_projection", False)
            and indexer.head_dim == HEAD_DIM
            and indexer.n_heads == HEADS
            and indexer.rope_dim == ROPE_DIM
            and rope is not None
            and IS_FLASHINFER_AVAILABLE  # the built-in RoPE is FlashInfer's two-target in-place kernel
            and not rope.is_neox  # interleaved rotary pairs
            and not rope.inverse
            and rope.head_dim == ROPE_DIM
            and rope.rotary_cos_sin.dtype == torch.float32
            and rope.rotary_cos_sin.is_contiguous()
            and indexer.k_norm is not None
            and indexer.wq_b is not None
        )
        indexer._d32a_qk_ok = ok
    return ok


def _forward_dsa_attn_generation(
    mla,
    q,
    compressed_kv,
    k_pe,
    latent_cache,
    indexer_intermediates,
    position_ids,
    attn_metadata,
    output,
    k_cache_written,
):
    """``dsa.module._forward_dsa_attn`` for a pure generation batch; skips the indexer K-cache scatter when the
    projection already wrote it (``k_cache_written``)."""
    mla.mqa.prepare_sparse_write(attn_metadata)
    num_tokens = attn_metadata.num_tokens
    q = q[:num_tokens, ...]
    compressed_kv = compressed_kv[:num_tokens, ...]
    k_pe = k_pe[:num_tokens, ...]
    latent_cache = latent_cache[:num_tokens, ...]
    if position_ids is not None:
        position_ids = position_ids[..., :num_tokens]
    indexer = mla.mqa.indexer
    if indexer is not None:
        q_fp8, k_fp8, k_scale, weights, q_scale = indexer_intermediates
        indexer_intermediates = [
            q_fp8[:num_tokens, ...],
            k_fp8[:num_tokens, ...],
            k_scale[:num_tokens, ...],
            weights[:num_tokens, ...],
            q_scale[:num_tokens, ...],
        ]
        if not k_cache_written:
            indexer._update_k_cache(
                indexer_intermediates[1], indexer_intermediates[2], attn_metadata
            )
    else:
        indexer_intermediates = None
    if mla.apply_rotary_emb:
        assert position_ids is not None
        k_pe = mla.apply_rope(q, k_pe, position_ids)

    def _attn():
        forward_generation_sparse_attn(
            mla,
            q,
            compressed_kv,
            k_pe,
            attn_metadata,
            output[:num_tokens, :],
            latent_cache=latent_cache,
            position_ids=position_ids,
            indexer_intermediates=indexer_intermediates,
        )

    qstream = mla.__dict__.pop("_f2_qstream", None)
    if qstream is None:
        _attn()
    else:
        _f2_attention(mla, qstream, _attn)
    if indexer is not None:
        if indexer.__dict__.pop("_f2_topk", None) is not None:
            raise RuntimeError(
                f"F2: layer {indexer.layer_idx}'s kept decode top-k was not taken by its attention call"
            )
        idx_aux_join(indexer)
        indexer.maybe_join_prev_topk_copy()
    mla.mqa.prefetch_next_sparse_history(attn_metadata)


class FusedProjectionDSAHooks(DSAHooks):
    """``DSAHooks`` whose generation-step forward fuses the attention-side small kernels where exact.

    Model layers register with the model config, so ``MLA.forward`` dispatches through ``forward_custom_op``
    (``trtllm::mla_dsa_proj`` + ``mla_dsa_attn_inplace``, the split ``torch.compile`` needs). Outside
    ``torch.compile`` and a breakable CUDA-graph capture those ops only call ``forward_dsa_proj`` and
    ``_forward_dsa_attn``, so where the fused path applies this runs it directly instead.
    """

    def forward_custom_op(
        self, mla, hidden_states, position_ids, attn_output, latent_cache_gen
    ) -> bool:
        if not is_torch_compiling() and _current_capture.get() is None:
            attn_metadata, _ = _extract_extra_attrs(mla.layer_idx_str)
            if _applies(mla, attn_metadata):
                self.forward(mla, position_ids, hidden_states, attn_metadata, attn_output)
                return True
        _p4_refuse(mla)
        return super().forward_custom_op(
            mla, hidden_states, position_ids, attn_output, latent_cache_gen
        )

    def forward(self, mla, position_ids, hidden_states, attn_metadata, attn_output) -> None:
        if not _applies(mla, attn_metadata):
            _p4_refuse(mla)
            forward_sparse_attn(mla, position_ids, hidden_states, attn_metadata, attn_output)
            return
        if _f2_check_call(mla):
            # F2 self-check: this eager call takes F2 with the multi-stream forks a captured step has (or the stock
            # order: control), then the layer is recomputed in the stock order on copies and compared.
            _f2_selfcheck_call(self, mla, position_ids, hidden_states, attn_metadata, attn_output)
            return
        self._forward(mla, position_ids, hidden_states, attn_metadata, attn_output)

    def _forward(self, mla, position_ids, hidden_states, attn_metadata, attn_output) -> None:
        mla.mqa.prepare_sparse_write(attn_metadata)
        proj_outputs, k_cache_written = _forward_dsa_proj_fused(
            mla, position_ids, hidden_states, attn_metadata
        )
        q, compressed_kv, k_pe, latent_cache = proj_outputs[:4]
        _forward_dsa_attn_generation(
            mla,
            q,
            compressed_kv,
            k_pe,
            latent_cache,
            proj_outputs[4:],
            position_ids,
            attn_metadata,
            attn_output[0],
            k_cache_written,
        )


def enable_fused_dsa_projection(model: torch.nn.Module) -> int:
    """Switch every DSA MLA module of ``model`` (MTP layers included) to ``FusedProjectionDSAHooks``; returns how
    many modules were switched. The static checks (``_static_ok``) run at the first forward, once weights are on the
    device."""
    count = 0
    for module in model.modules():
        hooks = getattr(module, "sparse_attn_hooks", None)
        if type(hooks) is not DSAHooks:
            continue
        hooks.__class__ = FusedProjectionDSAHooks
        count += 1
    return count


__all__ = ["FusedProjectionDSAHooks", "enable_fused_dsa_projection"]
