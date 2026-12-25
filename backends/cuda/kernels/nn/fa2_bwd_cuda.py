"""Native SM80/SM89 FlashAttention-2 D=128 backward CUDA kernel & eager D=128 launcher.

Single-pass 5-GEMM Tensor-Core (`mma.sync.aligned.m16n8k16`) backward for
BF16/FP16 D=128 attention (causal & non-causal, square & rectangular, MHA & GQA,
arbitrary BHSD/BSHD layouts on Q/K/V/O/dO/dQ/dK/dV without extra layout copies).

Architecture (BM=64, BN=64, D=128, 8 warps = 256 threads, 96.5 KB dynamic SMEM):
- SMEM layout (98,816 B <= 101,376 B on SM86/SM89, <= 166,912 B on SM80):
    sK (16 KB) | sV (16 KB) | sQ (16 KB) | sdO (16 KB) |
    sDQ (32 KB = sP (8 KB) | sdS (8 KB) | sExtra (16 KB)) |
    sLse (256 B) | sDelta (256 B).
- GEMM 1 (S = Q @ K^T) & GEMM 2 (dP = dO @ V^T) use 4x2 warps (16x32 per warp)
  with zero inter-GEMM barrier because sQ and sdO are jointly prefetched behind
  the prior tile's GEMM 5 + sDQ staging (including across GQA heads).
- GEMM 3 (dV += P^T @ dO), GEMM 4 (dK += dS^T @ Q), GEMM 5 (dQ = dS @ K) use
  2x4 warps (32x32 per warp), holding dK and dV accumulators in FP32 registers.
- Previous tile's staged FP32 sDQ is unit-stride coalesced drained via
  `red.relaxed.gpu.global.add.f32` overlapped across GEMM 1 (rows 0..31,
  clearing sP+sdS), GEMM 3 (rows 32..47), and GEMM 4 (rows 48..63).
- GQA/small-grid strategy:
  - Large-CTA GQA (`B*Hkv*ceil(Skv/64) >= 128`): loops over query heads per KV
    head inside each CTA (`SPLIT_HEAD=false`, zero extra VRAM, zero reduction).
  - MHA (`Hq == Hkv`) with sufficient CTAs: `SPLIT_HEAD=true, SPLIT_M=1,
    REDUCE_DKV=false` (direct write, zero extra VRAM).
  - Small-CTA grids (`B*Hq*ceil(Skv/64) <= 128` and `ceil(Sq/64) >= 4`):
    `SPLIT_HEAD=true, SPLIT_M=2, REDUCE_DKV=true` splits the M-loop across 2
    CTAs for causal load balancing and fuses partial reduction into convert.
- Eager launch (`fa2_d128_eager.cu`): when all inputs are finished, zero-offset,
  contiguous CUDA tensors on the active device and no graph/step capture or
  custom user stream / side-stream join is active, both D=128 BF16 forward and
  D=128 BF16/FP16 backward launch directly on `cudaStreamPerThread` using pooled
  `_cuda_fast_empty` buffers, falling back seamlessly to `jt.code` otherwise.
"""

import fcntl
import functools
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import threading

import jittor as jt


_HERE = Path(__file__).resolve().parent
_BWD_KERNELS_CUH = _HERE / "fa2_d128_bwd_kernels.cuh"
_EAGER_SOURCE_CU = _HERE / "fa2_d128_eager.cu"

_F32_NS = jt.NanoString("float32")
_BF16_NS = jt.NanoString("bfloat16")
_JT_VAR_TYPE = jt.Var
_JT_FLAGS = jt.flags
_CUDA_FAST_EMPTY = getattr(jt.core, "_cuda_fast_empty", None)
_GRAPH_CAP_ACTIVE = jt.core.graph_capture_active
_STATE_CAP_ACTIVE = jt.core._state_capture_active
_STEP_CAPTURE_MOD = [None]
_FRONTEND_TYPE_CACHE = {}

_FA2_D128_BWD_HEADER_CACHE = [None]
_FA2_D128_PLAN_CACHE = {}

_EAGER_LOCK = threading.Lock()
_EAGER_MOD_STATE = [False, None]  # [initialized, module_or_None]
_EAGER_LAUNCH_FWD = [None]
_EAGER_LAUNCH_BWD = [None]


def _bwd_header():
    hdr = _FA2_D128_BWD_HEADER_CACHE[0]
    if hdr is None:
        hdr = _BWD_KERNELS_CUH.read_text(encoding="utf-8")
        _FA2_D128_BWD_HEADER_CACHE[0] = hdr
    return hdr


def _plain_tensor_type(tensor):
    """Return the plain frontend tensor class (`jt.Var` or `torch.Tensor`), never `Parameter`."""
    cls = type(tensor)
    if cls is _JT_VAR_TYPE:
        return _JT_VAR_TYPE
    cached = _FRONTEND_TYPE_CACHE.get(cls)
    if cached is not None:
        return cached
    # Walk MRO to find the direct subclass of jt.Var (e.g. torch.Tensor),
    # skipping higher subclasses like torch.nn.Parameter.
    out = _JT_VAR_TYPE
    mro = cls.__mro__
    for idx in range(len(mro) - 1):
        if mro[idx + 1] is _JT_VAR_TYPE:
            out = mro[idx]
            break
    if len(_FRONTEND_TYPE_CACHE) < 32:
        _FRONTEND_TYPE_CACHE[cls] = out
    return out


def _eager_include_and_lib_dirs(compiler):
    inc_dirs = [str(_HERE), sysconfig.get_path("include")]
    if getattr(compiler, "cuda_wheel_stack", None) is not None:
        inc_dirs.extend(compiler.cuda_wheel_stack.include_dirs())
    cuda_inc = getattr(compiler, "cuda_include", "")
    if cuda_inc:
        inc_dirs.append(cuda_inc)
        inc_dirs.append(os.path.join(cuda_inc, "..", "targets", "x86_64-linux", "include"))
    inc_dirs = list(dict.fromkeys(d for d in inc_dirs if d and os.path.isdir(d)))

    lib_dirs = []
    if getattr(compiler, "cuda_lib_dirs", None):
        lib_dirs.extend(compiler.cuda_lib_dirs)
    ws = getattr(compiler, "cuda_wheel_stack", None)
    if ws is not None and callable(getattr(ws, "lib_dirs", None)):
        lib_dirs.extend(ws.lib_dirs())
    rt_lib = getattr(compiler, "cuda_runtime_lib", "")
    if rt_lib:
        lib_dirs.append(os.path.dirname(rt_lib))
    cuda_lib = getattr(compiler, "cuda_lib", "")
    if cuda_lib:
        lib_dirs.append(cuda_lib)
    lib_dirs = list(dict.fromkeys(d for d in lib_dirs if d and os.path.isdir(d)))
    return inc_dirs, lib_dirs


def _load_eager_module():
    """Compile once into `jt.flags.cache_path` and load `_jt_fa2_d128_eager`."""
    if _EAGER_MOD_STATE[0]:
        return _EAGER_MOD_STATE[1]
    with _EAGER_LOCK:
        if _EAGER_MOD_STATE[0]:
            return _EAGER_MOD_STATE[1]
        if os.name != "posix" or not _EAGER_SOURCE_CU.is_file() or not _BWD_KERNELS_CUH.is_file():
            _EAGER_MOD_STATE[0] = True
            _EAGER_MOD_STATE[1] = None
            return None
        raw_archs = getattr(_JT_FLAGS, "cuda_archs", None)
        archs = tuple(sorted({int(a) for a in raw_archs if 80 <= int(a) < 90})) if raw_archs else ()
        if not archs:
            _EAGER_MOD_STATE[0] = True
            _EAGER_MOD_STATE[1] = None
            return None
        from jittor.build import compiler
        nvcc = getattr(compiler, "nvcc_path", "")
        cc = getattr(compiler, "cc_path", "")
        if not nvcc or not os.path.exists(nvcc) or not cc:
            _EAGER_MOD_STATE[0] = True
            _EAGER_MOD_STATE[1] = None
            return None
        inc_dirs, lib_dirs = _eager_include_and_lib_dirs(compiler)
        digest = hashlib.sha256()
        digest.update(_EAGER_SOURCE_CU.read_bytes())
        digest.update(_BWD_KERNELS_CUH.read_bytes())
        digest.update(repr((nvcc, cc, archs, sys.version_info[:2], inc_dirs, lib_dirs)).encode())
        build_dir = Path(_JT_FLAGS.cache_path) / "fa2_d128_eager"
        build_dir.mkdir(parents=True, exist_ok=True)
        target = build_dir / ("_jt_fa2_d128_eager_%s.so" % digest.hexdigest()[:16])
        if not target.is_file():
            with (build_dir / "build.lock").open("a+") as lock_f:
                fcntl.flock(lock_f, fcntl.LOCK_EX)
                if not target.is_file():
                    tmp = build_dir / ("_jt_fa2_d128_eager_%s.%d.tmp.so" % (digest.hexdigest()[:16], os.getpid()))
                    cmd = [
                        nvcc, "-std=c++17", "-O3", "-shared",
                        "--cudart=shared", "--default-stream", "per-thread",
                        "--compiler-bindir", cc,
                        "-Xcompiler", "-fPIC,-Wall,-Wextra",
                    ]
                    for arch in archs:
                        cmd += ["-gencode", "arch=compute_%d,code=sm_%d" % (arch, arch)]
                    for d in inc_dirs:
                        cmd.append("-I" + d)
                    for d in lib_dirs:
                        cmd.append("-L" + d)
                        cmd += ["-Xlinker", "-rpath," + d]
                    cmd += [str(_EAGER_SOURCE_CU), "-o", str(tmp), "-ldl"]
                    done = subprocess.run(cmd, capture_output=True, text=True)
                    if done.returncode != 0:
                        if tmp.exists():
                            tmp.unlink()
                        raise RuntimeError(
                            "building fa2_d128_eager failed:\n%s\n%s"
                            % (" ".join(cmd), done.stderr[-8000:])
                        )
                    os.replace(str(tmp), str(target))
        spec = importlib.util.spec_from_file_location("_jt_fa2_d128_eager", str(target))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not mod.stream_hooks_ready():
            _EAGER_MOD_STATE[0] = True
            _EAGER_MOD_STATE[1] = None
            return None
        _EAGER_LAUNCH_FWD[0] = mod.launch_fwd_bf16
        _EAGER_LAUNCH_BWD[0] = mod.launch_bwd_d128
        _EAGER_MOD_STATE[1] = mod
        _EAGER_MOD_STATE[0] = True
        return mod


def fa2_d128_eager_fwd_bf16(query, key, value, scale, is_causal,
                            q_seq, k_seq, v_seq, out_seq, return_stats,
                            out_type, dims):
    """Launch SM80/SM89 BF16 D=128 FA2 forward eagerly on `cudaStreamPerThread`,
    or return None to fall back to the lazy `jt.code` path.
    """
    if (_CUDA_FAST_EMPTY is None or _JT_FLAGS.keep_graph
            or _GRAPH_CAP_ACTIVE() or _STATE_CAP_ACTIVE()):
        return None
    sc = _STEP_CAPTURE_MOD[0]
    if sc is None:
        from jittor._runtime import step_capture as sc
        _STEP_CAPTURE_MOD[0] = sc
    if sc._ACTIVE is not None:
        return None
    if not (query.is_finished and key.is_finished and value.is_finished):
        return None
    if (query._storage_offset() or key._storage_offset() or value._storage_offset()
            or not (query._storage_is_contiguous() and key._storage_is_contiguous()
                    and value._storage_is_contiguous())):
        return None
    dev = query.device_id
    if dev < 0 or key.device_id != dev or value.device_id != dev:
        return None
    q_ptr = query._mem_ptr_now
    k_ptr = key._mem_ptr_now
    v_ptr = value._mem_ptr_now
    if not (q_ptr and k_ptr and v_ptr):
        return None
    launch = _EAGER_LAUNCH_FWD[0]
    if launch is None:
        if _load_eager_module() is None:
            return None
        launch = _EAGER_LAUNCH_FWD[0]
    b, h, lq, hkv, lk = dims
    out_shape = (b, lq, h, 128) if out_seq else (b, h, lq, 128)
    out = _CUDA_FAST_EMPTY(out_shape, "bfloat16", out_type, dev)
    if out is None:
        return None
    if return_stats:
        stats = _CUDA_FAST_EMPTY((b, h, lq, 1), "float32", _JT_VAR_TYPE, dev)
        if stats is None:
            return None
        lse_ptr = stats._mem_ptr_now
        if not lse_ptr:
            return None
    else:
        stats = None
        lse_ptr = 0
    o_ptr = out._mem_ptr_now
    if not o_ptr:
        return None
    ok = launch(
        q_ptr, k_ptr, v_ptr, o_ptr, lse_ptr,
        b, h, hkv, lq, lk,
        q_seq, k_seq, v_seq, out_seq, is_causal,
        scale * 1.4426950408889634, dev,
    )
    if not ok:
        return None
    return out, stats


@functools.lru_cache(maxsize=128)
def _fa2_d128_bwd_source(scale, causal, q_seq, k_seq, v_seq, do_seq, split_head, reduce_dkv, split_m):
    q_s = "in0->shape[1]" if q_seq else "in0->shape[2]"
    q_h = "in0->shape[2]" if q_seq else "in0->shape[1]"
    k_s = "in1->shape[1]" if k_seq else "in1->shape[2]"
    k_h = "in1->shape[2]" if k_seq else "in1->shape[1]"
    q_strides = (
        "int64_t q_ss = (int64_t)Hq * 128LL, q_sh = 128LL, q_sb = (int64_t)Sq * q_ss;"
        if q_seq else
        "int64_t q_ss = 128LL, q_sh = (int64_t)Sq * 128LL, q_sb = (int64_t)Hq * q_sh;"
    )
    k_strides = (
        "int64_t k_ss = (int64_t)Hkv * 128LL, k_sh = 128LL, k_sb = (int64_t)Skv * k_ss;"
        if k_seq else
        "int64_t k_ss = 128LL, k_sh = (int64_t)Skv * 128LL, k_sb = (int64_t)Hkv * k_sh;"
    )
    v_strides = (
        "int64_t v_ss = (int64_t)Hkv * 128LL, v_sh = 128LL, v_sb = (int64_t)Skv * v_ss;"
        if v_seq else
        "int64_t v_ss = 128LL, v_sh = (int64_t)Skv * 128LL, v_sb = (int64_t)Hkv * v_sh;"
    )
    do_strides = (
        "int64_t do_ss = (int64_t)Hq * 128LL, do_sh = 128LL, do_sb = (int64_t)Sq * do_ss;"
        if do_seq else
        "int64_t do_ss = 128LL, do_sh = (int64_t)Sq * 128LL, do_sb = (int64_t)Hq * do_sh;"
    )
    if reduce_dkv:
        main_dk = "out5_p"
        main_dv = "out6_p"
        main_dk_st = "p_sb, p_sh, p_ss"
        main_dv_st = "p_sb, p_sh, p_ss"
        conv_dkp = "out5_p"
        conv_dvp = "out6_p"
        conv_s = "max(Sq, Skv)"
        part_decls = (
            "int64_t p_ss = 128LL, p_sh = (int64_t)Skv * 128LL, p_sb = (int64_t)Hq * p_sh;\n"
            "int64_t split_stride = (int64_t)B * p_sb;"
        )
    else:
        main_dk = "out1_p"
        main_dv = "out2_p"
        main_dk_st = "k_sb, k_sh, k_ss"
        main_dv_st = "v_sb, v_sh, v_ss"
        conv_dkp = "nullptr"
        conv_dvp = "nullptr"
        conv_s = "Sq"
        part_decls = "int64_t split_stride = 0LL;"
    grid_x = "B * Hq" if split_head else "B * Hkv"
    causal_c = "true" if causal else "false"
    split_c = "true" if split_head else "false"
    reduce_c = "true" if reduce_dkv else "false"
    return f"""
int B = (int)in0->shape[0];
int Sq = (int){q_s};
int Hq = (int){q_h};
int Skv = (int){k_s};
int Hkv = (int){k_h};
constexpr bool CAUSAL_VAL = {causal_c};
constexpr bool SPLIT_HEAD_VAL = {split_c};
constexpr bool REDUCE_DKV_VAL = {reduce_c};
constexpr int SPLIT_M_VAL = {int(split_m)};
float scale_val = {float(scale)!r}f;
{q_strides}
{k_strides}
{v_strides}
{do_strides}
{part_decls}
if (B > 0 && Hq > 0 && Hkv > 0 && Sq > 0 && Skv > 0) {{
    constexpr size_t SMEM_BYTES = (4 * 64 * 128) * sizeof(in0_type) + (64 * 128) * sizeof(float) + 128 * sizeof(float);
    static uint64_t jt_fa2_d128_smem_mask = 0;
    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) == cudaSuccess) {{
        bool need_cfg = (cur_dev < 0 || cur_dev >= 64)
            || ((jt_fa2_d128_smem_mask & (1ULL << cur_dev)) == 0);
        if (need_cfg) {{
            CHECK(cudaFuncSetAttribute(
                jittor::jt_fa2_bwd_d128_kernel<in0_type, CAUSAL_VAL, SPLIT_HEAD_VAL, SPLIT_M_VAL>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                (int)SMEM_BYTES) == cudaSuccess);
            if (cur_dev >= 0 && cur_dev < 64)
                jt_fa2_d128_smem_mask |= (1ULL << cur_dev);
        }}
    }}
    unsigned grid_h = (unsigned)(Hq < 65535 ? Hq : 65535);
    unsigned grid_b = (unsigned)(B < 65535 ? B : 65535);
    dim3 pre_grid((unsigned)((Sq + 15) / 16), grid_h, grid_b);
    jittor::jt_fa2_bwd_preprocess_d128<in0_type><<<pre_grid, 256>>>(
        in3_p, in4_p, out3_p, out4_p,
        B, Hq, Sq,
        q_sb, q_sh, q_ss, do_sb, do_sh, do_ss);
    int n_tiles = (Skv + 63) / 64;
    jittor::jt_fa2_bwd_d128_kernel<in0_type, CAUSAL_VAL, SPLIT_HEAD_VAL, SPLIT_M_VAL>
        <<<dim3((unsigned)({grid_x}), (unsigned)n_tiles, (unsigned)SPLIT_M_VAL), 256, SMEM_BYTES>>>(
        in0_p, in1_p, in2_p, in4_p, in5_p, out3_p,
        out4_p, {main_dk}, {main_dv},
        B, Hq, Hkv, Sq, Skv,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        do_sb, do_sh, do_ss,
        {main_dk_st},
        {main_dv_st},
        split_stride,
        scale_val);
    int conv_s_max = {conv_s};
    dim3 conv_grid((unsigned)((conv_s_max + 15) / 16), grid_h, grid_b);
    jittor::jt_fa2_bwd_convert_d128<in0_type, REDUCE_DKV_VAL, SPLIT_M_VAL><<<conv_grid, 256>>>(
        out4_p, {conv_dkp}, {conv_dvp},
        out0_p, out1_p, out2_p,
        B, Hq, Hkv, Sq, Skv,
        q_sb, q_sh, q_ss,
        k_sb, k_sh, k_ss,
        v_sb, v_sh, v_ss,
        split_stride,
        scale_val);
}}
CHECK(cudaGetLastError() == cudaSuccess);
"""


def fa2_d128_backward(query, key, value, out, grad_out, stats, scale, causal,
                      q_seq, k_seq, v_seq, do_seq, *, split_head=None, dims=None):
    """Run native SM80/SM89 FA2 D=128 backward on aligned physical tensors."""
    if dims is not None:
        b, hq, sq, hkv, skv = dims
    else:
        q_shape = query.shape
        k_shape = key.shape
        if q_seq:
            b, sq, hq, _ = q_shape
        else:
            b, hq, sq, _ = q_shape
        if k_seq:
            _, skv, hkv, _ = k_shape
        else:
            _, hkv, skv, _ = k_shape
    dt = query.dtype
    is_bf16 = (dt is _BF16_NS or dt == _BF16_NS)
    scale_f = float(scale)
    pkey = (b, hq, sq, hkv, skv, scale_f, bool(causal),
            bool(q_seq), bool(k_seq), bool(v_seq), bool(do_seq), split_head,
            is_bf16)
    plan = _FA2_D128_PLAN_CACHE.get(pkey)
    if plan is None:
        n_tiles = (skv + 63) // 64
        m_tiles = (sq + 63) // 64
        if split_head is None:
            if hq == hkv:
                sh = True
            else:
                sh = (b * hkv * n_tiles < 128)
        else:
            sh = bool(split_head)
        split_m = 2 if (sh and b * hq * n_tiles <= 128 and m_tiles >= 4) else 1
        reduce_dkv = (split_m > 1) or (sh and (hq > hkv))
        q_sh_t = (b, sq, hq, 128) if q_seq else (b, hq, sq, 128)
        k_sh_t = (b, skv, hkv, 128) if k_seq else (b, hkv, skv, 128)
        v_sh_t = (b, skv, hkv, 128) if v_seq else (b, hkv, skv, 128)
        delta_bytes = ((b * hq * sq * 4) + 255) & ~255
        dq_acc_bytes = ((b * hq * sq * 512) + 255) & ~255
        part_bytes = (((split_m * b * hq * skv * 256) + 255) & ~255) if reduce_dkv else 0
        ws_bytes = delta_bytes + dq_acc_bytes + 2 * part_bytes
        dt_str = "bfloat16" if is_bf16 else "float16"
        if reduce_dkv:
            part_sh = (split_m, b, hq, skv, 128) if split_m > 1 else (b, hq, skv, 128)
            shapes = [
                q_sh_t, k_sh_t, v_sh_t,
                (b, hq, sq), (b, hq, sq, 128),
                part_sh, part_sh,
            ]
            dtypes = [dt, dt, dt, _F32_NS, _F32_NS, dt, dt]
        else:
            shapes = [
                q_sh_t, k_sh_t, v_sh_t,
                (b, hq, sq), (b, hq, sq, 128),
            ]
            dtypes = [dt, dt, dt, _F32_NS, _F32_NS]
        plan = (shapes, dtypes, sh, split_m, reduce_dkv, q_sh_t, k_sh_t, v_sh_t, ws_bytes, dt_str, None)
        if len(_FA2_D128_PLAN_CACHE) < 256:
            _FA2_D128_PLAN_CACHE[pkey] = plan
    shapes, dtypes, sh, split_m, reduce_dkv, q_sh_t, k_sh_t, v_sh_t, ws_bytes, dt_str, src = plan

    # Fast eager path: launch directly on cudaStreamPerThread when all 6 inputs
    # are already finished zero-offset contiguous CUDA tensors and no capture
    # or custom stream is active.
    if (_CUDA_FAST_EMPTY is not None and not _JT_FLAGS.keep_graph
            and not _GRAPH_CAP_ACTIVE() and not _STATE_CAP_ACTIVE()):
        sc = _STEP_CAPTURE_MOD[0]
        if sc is None:
            from jittor._runtime import step_capture as sc
            _STEP_CAPTURE_MOD[0] = sc
        if (sc._ACTIVE is None
                and query.is_finished and key.is_finished and value.is_finished
                and out.is_finished and grad_out.is_finished and stats.is_finished
                and not query._storage_offset() and not key._storage_offset()
                and not value._storage_offset() and not out._storage_offset()
                and not grad_out._storage_offset() and not stats._storage_offset()
                and query._storage_is_contiguous() and key._storage_is_contiguous()
                and value._storage_is_contiguous() and out._storage_is_contiguous()
                and grad_out._storage_is_contiguous() and stats._storage_is_contiguous()):
            dev = query.device_id
            if (dev >= 0 and key.device_id == dev and value.device_id == dev
                    and out.device_id == dev and grad_out.device_id == dev
                    and stats.device_id == dev):
                q_ptr = query._mem_ptr_now
                k_ptr = key._mem_ptr_now
                v_ptr = value._mem_ptr_now
                o_ptr = out._mem_ptr_now
                do_ptr = grad_out._mem_ptr_now
                lse_ptr = stats._mem_ptr_now
                if q_ptr and k_ptr and v_ptr and o_ptr and do_ptr and lse_ptr:
                    launch = _EAGER_LAUNCH_BWD[0]
                    if launch is None and _load_eager_module() is not None:
                        launch = _EAGER_LAUNCH_BWD[0]
                    if launch is not None:
                        out_type = _plain_tensor_type(query)
                        dq = _CUDA_FAST_EMPTY(q_sh_t, dt_str, out_type, dev)
                        dk = _CUDA_FAST_EMPTY(k_sh_t, dt_str, out_type, dev)
                        dv = _CUDA_FAST_EMPTY(v_sh_t, dt_str, out_type, dev)
                        ws = _CUDA_FAST_EMPTY((ws_bytes,), "uint8", _JT_VAR_TYPE, dev)
                        if (dq is not None and dk is not None
                                and dv is not None and ws is not None):
                            dq_ptr = dq._mem_ptr_now
                            dk_ptr = dk._mem_ptr_now
                            dv_ptr = dv._mem_ptr_now
                            ws_ptr = ws._mem_ptr_now
                            if dq_ptr and dk_ptr and dv_ptr and ws_ptr:
                                ok = launch(
                                    q_ptr, k_ptr, v_ptr, o_ptr, do_ptr, lse_ptr,
                                    dq_ptr, dk_ptr, dv_ptr, ws_ptr, ws_bytes,
                                    b, hq, hkv, sq, skv,
                                    q_seq, k_seq, v_seq, do_seq,
                                    causal, is_bf16, sh, split_m, reduce_dkv,
                                    scale_f, dev,
                                )
                                if ok:
                                    return dq, dk, dv

    if src is None:
        src = _fa2_d128_bwd_source(
            scale_f, bool(causal), bool(q_seq), bool(k_seq), bool(v_seq),
            bool(do_seq), sh, reduce_dkv, split_m)
        if pkey in _FA2_D128_PLAN_CACHE:
            _FA2_D128_PLAN_CACHE[pkey] = (
                shapes, dtypes, sh, split_m, reduce_dkv, q_sh_t, k_sh_t, v_sh_t, ws_bytes, dt_str, src
            )
    outs = jt.code(
        shapes,
        dtypes,
        [query, key, value, out, grad_out, stats],
        cuda_header=_bwd_header(),
        cuda_src=src,
    )
    return outs[0], outs[1], outs[2]
