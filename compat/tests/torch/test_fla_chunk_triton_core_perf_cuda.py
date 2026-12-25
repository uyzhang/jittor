"""Regression tests for generic Triton C FastPlan, torch.autograd.Function, and empty_like optimizations.

Covers:
- C-level FastPlan execution for Triton Autotuner (static & callable grids) and
  Heuristics -> JITFunction direct launches (`_jt_c_plans`), verifying JSON-clean
  `triton.Config.__dict__`, config mutation invalidation (kwargs, num_warps/stages,
  ir_override, pre_hook, all_kwargs, signed zero +0.0/-0.0, int/bool/float types),
  runtime guards (JITTOR_TRITON_FASTLAUNCH=0, swapped kwargs, warmup, zero grid,
  unfinished lazy CUDA inputs, alignment changes, int32/int64/div16 bounds,
  Tensor subclass, cache clear, refcount stability).
- `torch.autograd.Function` fast paths (custom `apply`, direct finished caller inputs
  on Triton Functions, identity/view/mark_non_differentiable safety, enable_grad inside
  forward, double backward via save_for_backward and custom ctx attrs, inplace version
  guard, setup_context, no_grad needs_input_grad, __call__ override, keep_graph=1).
- `factories.py` fast `empty_like`/`zeros_like` canonical-stride, meta, and fallback edges.
"""
import contextlib
import importlib.util
import json
import os
import sys
import unittest

import numpy as np
import torch
import jittor as jt

from _helpers import capability
from jittor._runtime.fallback import forbid_backend_fallbacks


def _cuda_ready():
    return capability.check_accelerator("cuda", backend=jt).enabled


def _triton_ready():
    return _cuda_ready() and importlib.util.find_spec("triton") is not None


class _TensorSub(torch.Tensor):
    pass


@unittest.skipUnless(_triton_ready(), "needs CUDA and Triton")
class TestTritonCFastPlanCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.addCleanup(self.scope.close)

    def test_autotuner_c_fastplan_static_and_callable_grid_and_config_guards(self):
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        from jittor.compat.triton import backend as tb

        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 64, "SCALE": 2.0}, num_warps=2, num_stages=2),
                triton.Config({"BLOCK": 128, "SCALE": 2.0}, num_warps=4, num_stages=2),
            ],
            key=["n"],
        )
        @triton.jit
        def _scale_kernel(x_ptr, y_ptr, n, bias, BLOCK: tl.constexpr, SCALE: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            val = tl.load(x_ptr + offs, mask=mask, other=0.0)
            tl.store(y_ptr + offs, val * SCALE + bias, mask=mask)

        x = torch.arange(128, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        x.sync()

        def _grid(meta):
            return (triton.cdiv(128, meta["BLOCK"]),)

        # Warm up + populate C FastPlan (callable grid)
        for _ in range(3):
            _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=1.5)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(128, dtype=np.float32) * 2.0 + 1.5)

        cplans = getattr(_scale_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY)
        self.assertIsNotNone(cplans)
        self.assertGreaterEqual(len(cplans), 1)
        self.assertEqual(type(cplans[0]).__name__, "FastPlan")

        # triton.Config.__dict__ must remain 100% JSON-serializable.
        cfg = _scale_kernel.best_config
        self.assertIsNotNone(cfg)
        self.assertIsInstance(json.dumps(cfg.__dict__), str)
        self.assertFalse(any(k.startswith("_jt") for k in cfg.__dict__))

        # Refcount stability across 500 C FastPlan invocations.
        rc_x = sys.getrefcount(x)
        rc_y = sys.getrefcount(y)
        rc_cfg = sys.getrefcount(cfg)
        for _ in range(500):
            _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=1.5)
        jt.sync_all(True)
        self.assertEqual(sys.getrefcount(x), rc_x)
        self.assertEqual(sys.getrefcount(y), rc_y)
        self.assertEqual(sys.getrefcount(cfg), rc_cfg)

        # Static tuple grid also works and populates a second C FastPlan.
        y.zero_()
        for _ in range(3):
            _scale_kernel[(2,)](x_ptr=x, y_ptr=y, n=128, bias=-0.5)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(128, dtype=np.float32) * 2.0 - 0.5)
        self.assertGreaterEqual(len(_scale_kernel._jt_fused_plans[jt_triton._C_PLANS_KEY]), 2)

        # Zero grid is a clean no-op.
        y_keep = torch.full((128,), 7.0, device="cuda", dtype=torch.float32)
        y_keep.sync()
        _scale_kernel[(0,)](x_ptr=x, y_ptr=y_keep, n=128, bias=99.0)
        jt.sync_all(True)
        np.testing.assert_allclose(y_keep.cpu().numpy(), np.full(128, 7.0, dtype=np.float32))

        # Unfinished lazy CUDA input syncs cleanly inside C FastPlan.
        x_lazy = x + 1.0
        self.assertFalse(x_lazy.is_finished)
        y_lazy = torch.empty_like(x)
        _scale_kernel[_grid](x_ptr=x_lazy, y_ptr=y_lazy, n=128, bias=0.25)
        jt.sync_all(True)
        np.testing.assert_allclose(
            y_lazy.cpu().numpy(), (np.arange(128, dtype=np.float32) + 1.0) * 2.0 + 0.25
        )

        # warmup=True must bypass C FastPlan and NOT launch/overwrite y.
        y_warm = torch.full((128,), -9.0, device="cuda", dtype=torch.float32)
        y_warm.sync()
        compiled_k = _scale_kernel.run(grid=_grid, warmup=True, x_ptr=x, y_ptr=y_warm, n=128, bias=1.5)
        jt.sync_all(True)
        self.assertIsNotNone(compiled_k)
        np.testing.assert_allclose(y_warm.cpu().numpy(), np.full(128, -9.0, dtype=np.float32))

        # Config mutation: mutating cfg.kwargs must invalidate C FastPlan immediately.
        cfg.kwargs["SCALE"] = 3.0
        _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=1.0)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(128, dtype=np.float32) * 3.0 + 1.0)

        # Config mutation: num_warps change invalidates cleanly.
        cfg.num_warps = 2 if cfg.num_warps == 4 else 4
        _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=2.0)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(128, dtype=np.float32) * 3.0 + 2.0)

        # Config mutation: pre_hook must run (not bypassed by C FastPlan).
        hook_calls = []
        cfg.pre_hook = lambda nargs: hook_calls.append(True)
        try:
            _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
            jt.sync_all(True)
            self.assertEqual(hook_calls, [True])
        finally:
            cfg.pre_hook = None

        # Config mutation: instance all_kwargs override must invalidate C FastPlan.
        ak_calls = []
        orig_bound_ak = cfg.all_kwargs
        def _inst_ak():
            ak_calls.append(True)
            out = orig_bound_ak()
            out["SCALE"] = 4.0
            return out
        cfg.all_kwargs = _inst_ak
        try:
            _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
            jt.sync_all(True)
            self.assertGreaterEqual(len(ak_calls), 1)
            np.testing.assert_allclose(y.cpu().numpy(), np.arange(128, dtype=np.float32) * 4.0)
        finally:
            del cfg.all_kwargs

        # Config mutation: ir_override attribute must invalidate C FastPlan (checked before launch).
        cfg.ir_override = "dummy_ir_override"
        try:
            # Must NOT silently hit C FastPlan (which would compute with stale plan without seeing ir_override).
            with self.assertRaises(Exception):
                _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
        finally:
            cfg.ir_override = None

        # Config mutation: swapping a key in cfg.kwargs (keeping len(cfg.kwargs) identical) invalidates C FastPlan.
        saved_scale = cfg.kwargs.pop("SCALE")
        cfg.kwargs["EXTRA_UNUSED"] = 1.0
        try:
            with self.assertRaises(Exception):
                _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=0.0)
        finally:
            cfg.kwargs.pop("EXTRA_UNUSED", None)
            cfg.kwargs["SCALE"] = saved_scale

        # JITTOR_TRITON_FASTLAUNCH=0 opt-out must bypass C FastPlan and still compute accurately.
        prev_fl = os.environ.get("JITTOR_TRITON_FASTLAUNCH")
        os.environ["JITTOR_TRITON_FASTLAUNCH"] = "0"
        try:
            y2 = torch.empty_like(x)
            _scale_kernel[_grid](x_ptr=x, y_ptr=y2, n=128, bias=4.0)
            jt.sync_all(True)
            np.testing.assert_allclose(y2.cpu().numpy(), np.arange(128, dtype=np.float32) * 3.0 + 4.0)
        finally:
            if prev_fl is None:
                os.environ.pop("JITTOR_TRITON_FASTLAUNCH", None)
            else:
                os.environ["JITTOR_TRITON_FASTLAUNCH"] = prev_fl

        # Cache invalidation: clearing autotuner cache + swapping configs must not reuse stale C FastPlan.
        for c in _scale_kernel.configs:
            c.kwargs["SCALE"] = 5.0
        _scale_kernel.cache.clear()
        _scale_kernel[_grid](x_ptr=x, y_ptr=y, n=128, bias=5.0)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(128, dtype=np.float32) * 5.0 + 5.0)

        # Tensor subclass must miss exact-type C FastPlan and still execute via fallback.
        xs = x.clone().as_subclass(_TensorSub)
        ys = torch.empty_like(x)
        _scale_kernel[_grid](x_ptr=xs, y_ptr=ys, n=128, bias=0.0)
        jt.sync_all(True)
        np.testing.assert_allclose(ys.cpu().numpy(), np.arange(128, dtype=np.float32) * 5.0)

        # CPU tensor passed to warmed CUDA C FastPlan must miss cleanly and stage via fallback.
        x_cpu = torch.arange(128, device="cpu", dtype=torch.float32)
        y_cpu = torch.empty_like(x_cpu)
        _scale_kernel[_grid](x_ptr=x_cpu, y_ptr=y_cpu, n=128, bias=0.0)
        jt.sync_all(True)
        np.testing.assert_allclose(y_cpu.numpy(), np.arange(128, dtype=np.float32) * 5.0)

        # Signed-zero (+0.0 vs -0.0) and int/bool/float (1 vs True vs 1.0) const distinction in C FastPlan.
        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 64}, num_warps=2),
                triton.Config({"BLOCK": 64}, num_warps=4),
            ],
            key=["n"],
        )
        @triton.jit
        def _signed_zero_kernel(out_ptr, n, C: tl.constexpr, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            tl.store(out_ptr + offs, tl.full([BLOCK], C, tl.float32), mask=mask)

        out_p = torch.empty((64,), device="cuda", dtype=torch.float32)
        out_m = torch.empty((64,), device="cuda", dtype=torch.float32)
        for _ in range(3):
            _signed_zero_kernel[(1,)](out_ptr=out_p, n=64, C=0.0)
        for _ in range(3):
            _signed_zero_kernel[(1,)](out_ptr=out_m, n=64, C=-0.0)
        jt.sync_all(True)
        self.assertGreaterEqual(len(getattr(_signed_zero_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY, [])), 2)
        self.assertFalse(bool(np.signbit(out_p.cpu().numpy()[0])))
        self.assertTrue(bool(np.signbit(out_m.cpu().numpy()[0])))

        # int vs bool vs float constexpr distinction (1 vs True vs 1.0).
        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 64}, num_warps=2),
                triton.Config({"BLOCK": 64}, num_warps=4),
            ],
            key=["n"],
        )
        @triton.jit
        def _type_tag_kernel(out_ptr, n, FLAG: tl.constexpr, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            # Emit distinct values for bool vs int vs float constexprs.
            if FLAG is True:
                val = 10.0
            elif isinstance(FLAG, float):
                val = 20.0
            else:
                val = 30.0
            tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=mask)

        out_t = torch.empty((64,), device="cuda", dtype=torch.float32)
        for flag_v, exp_v in ((True, 10.0), (1.0, 20.0), (1, 30.0)):
            for _ in range(3):
                _type_tag_kernel[(1,)](out_ptr=out_t, n=64, FLAG=flag_v)
            jt.sync_all(True)
            np.testing.assert_allclose(out_t.cpu().numpy(), np.full(64, exp_v, dtype=np.float32))
        self.assertGreaterEqual(len(getattr(_type_tag_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY, [])), 3)
        # Cyclic GC verification: dropping an Autotuner WITHOUT clearing _jt_fused_plans must collect FastPlan & Config.
        import gc, weakref
        def _make_ephemeral():
            @triton.autotune(
                configs=[
                    triton.Config({"BLOCK": 64}, num_warps=2),
                    triton.Config({"BLOCK": 128}, num_warps=4),
                ],
                key=["n"],
            )
            @triton.jit
            def _ephem_k(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
                offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
                m = offs < n
                tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) + 1.0, mask=m)
            for _ in range(3):
                _ephem_k[(2,)](x_ptr=x, y_ptr=y, n=128)
            jt.sync_all(True)
            cpls = _ephem_k._jt_fused_plans[jt_triton._C_PLANS_KEY]
            return weakref.ref(_ephem_k.best_config), weakref.ref(_ephem_k)
        cfg_wr, at_wr = _make_ephemeral()
        gc.collect()
        self.assertIsNone(at_wr())
        self.assertIsNone(cfg_wr())

        # Ensure fast launcher remained intact
        self.assertIsNotNone(tb._fast_launcher())

    def test_heuristics_direct_c_fastplan_variants_alignment_and_scalar_bounds(self):
        import triton
        import triton.language as tl

        @triton.heuristics({
            "USE_BIAS": lambda args: args["b_ptr"] is not None,
        })
        @triton.jit(do_not_specialize=["n"])
        def _heur_kernel(x_ptr, b_ptr, y_ptr, n, scale, BLOCK: tl.constexpr, USE_BIAS: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            v = tl.load(x_ptr + offs, mask=mask, other=0.0) * scale
            if USE_BIAS:
                v = v + tl.load(b_ptr + offs, mask=mask, other=0.0)
            tl.store(y_ptr + offs, v, mask=mask)

        x = torch.arange(64, device="cuda", dtype=torch.float32)
        b = torch.full((64,), 10.0, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        x.sync(); b.sync()

        # Populate both USE_BIAS=True and USE_BIAS=False C FastPlans on Heuristics.
        for _ in range(3):
            _heur_kernel[(1,)](x_ptr=x, b_ptr=b, y_ptr=y, n=64, scale=2.0, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(64, dtype=np.float32) * 2.0 + 10.0)

        for _ in range(3):
            _heur_kernel[(1,)](x_ptr=x, b_ptr=None, y_ptr=y, n=64, scale=3.0, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(64, dtype=np.float32) * 3.0)

        import jittor.compat.triton as jt_triton
        cplans = getattr(_heur_kernel, "_jt_heur_fused", {}).get(jt_triton._C_PLANS_KEY)
        self.assertIsNotNone(cplans)
        self.assertEqual(len(cplans), 2)

        # Alternating calls exercise MRU promotion without cross-contamination.
        _heur_kernel[(1,)](x_ptr=x, b_ptr=b, y_ptr=y, n=64, scale=1.0, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(64, dtype=np.float32) + 10.0)

        # Unaligned slice pointer (offset 4 bytes -> not 16-byte aligned) must invalidate
        # the aligned C FastPlan and produce exact results.
        x_unaligned = x[1:61]
        y_unaligned = torch.empty_like(x_unaligned)
        _heur_kernel[(1,)](x_ptr=x_unaligned, b_ptr=None, y_ptr=y_unaligned, n=60, scale=2.0, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_allclose(y_unaligned.cpu().numpy(), np.arange(1, 61, dtype=np.float32) * 2.0)

        # Scalar boundary / div16 change (64 -> 63, non-div16) must work accurately.
        y63 = torch.empty((63,), device="cuda", dtype=torch.float32)
        _heur_kernel[(1,)](x_ptr=x[:63], b_ptr=None, y_ptr=y63, n=63, scale=4.0, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_allclose(y63.cpu().numpy(), np.arange(63, dtype=np.float32) * 4.0)

    def test_c_fastplan_i64_and_u64_scalar_bounds_and_excl_fallback(self):
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton

        # 1. Annotated tl.int64 in Autotuner must build and hit C FastPlan cleanly (no OverflowError).
        @triton.autotune(
            configs=[
                triton.Config({"BLOCK": 32}, num_warps=2),
                triton.Config({"BLOCK": 64}, num_warps=4),
            ],
            key=["n"],
        )
        @triton.jit(do_not_specialize=["val"])
        def _ann_i64_kernel(out_ptr, n, val: tl.int64, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.int64), mask=mask)

        out = torch.empty((64,), device="cuda", dtype=torch.int64)
        for v in ((1 << 35) + 7, -(1 << 63), (1 << 63) - 1, 0, -1234567890123):
            for _ in range(3):
                _ann_i64_kernel[(2,)](out_ptr=out, n=64, val=v)
            jt.sync_all(True)
            np.testing.assert_array_equal(out.cpu().numpy(), np.full(64, v, dtype=np.int64))
        cplans = getattr(_ann_i64_kernel, "_jt_fused_plans", {}).get(jt_triton._C_PLANS_KEY)
        self.assertIsNotNone(cplans)
        self.assertGreaterEqual(len(cplans), 1)

        # 2. Unannotated i64 / i32 excl_lo..excl_hi fallback / u64 in Heuristics.
        @triton.heuristics({"IS_BIG": lambda args: True})
        @triton.jit(do_not_specialize=["val"])
        def _unann_int_kernel(out_ptr, n, val, BLOCK: tl.constexpr, IS_BIG: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            v64 = val.to(tl.int64)
            tl.store(out_ptr + offs, tl.full([BLOCK], v64, tl.int64), mask=mask)

        # Warm up unannotated i64 (populates i64 C FastPlan with excl_lo=-(1<<31), excl_hi=(1<<31)).
        for v in ((1 << 35) + 7, -(1 << 63), (1 << 63) - 1):
            for _ in range(3):
                _unann_int_kernel[(1,)](out_ptr=out, n=64, val=v, BLOCK=64)
            jt.sync_all(True)
            np.testing.assert_array_equal(out.cpu().numpy(), np.full(64, v, dtype=np.int64))

        # Passing an i32 value (42) must miss i64 excl range cleanly and run i32 kernel accurately.
        for _ in range(3):
            _unann_int_kernel[(1,)](out_ptr=out, n=64, val=42, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_array_equal(out.cpu().numpy(), np.full(64, 42, dtype=np.int64))

        # Passing u64 values (>= 1<<63) must compile & run u64 C FastPlan cleanly (bit-exact in int64 view).
        for uv in ((1 << 63) + 17, (1 << 64) - 1):
            for _ in range(3):
                _unann_int_kernel[(1,)](out_ptr=out, n=64, val=uv, BLOCK=64)
            jt.sync_all(True)
            exp_i64 = np.int64(np.uint64(uv).view(np.int64))
            np.testing.assert_array_equal(out.cpu().numpy(), np.full(64, exp_i64, dtype=np.int64))

        hcplans = getattr(_unann_int_kernel, "_jt_heur_fused", {}).get(jt_triton._C_PLANS_KEY)
        self.assertIsNotNone(hcplans)
        self.assertGreaterEqual(len(hcplans), 3)

    def test_dispatch_plans_shrinking_cplans_in_grid_callback_and_make_plan_guards(self):
        import triton
        import triton.language as tl
        import jittor.compat.triton as jt_triton
        from jittor.compat.triton import backend as tb

        # 1. Shrinking cplans inside a callable grid must NEVER segfault dispatch_plans.
        @triton.heuristics({"ADD_ONE": lambda args: args["tag"] == 2})
        @triton.jit
        def _shrink_kernel(out_ptr, n, tag: tl.constexpr, BLOCK: tl.constexpr, ADD_ONE: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            val = float(tag) + (1.0 if ADD_ONE else 0.0)
            tl.store(out_ptr + offs, tl.full([BLOCK], val, tl.float32), mask=mask)

        out = torch.empty((64,), device="cuda", dtype=torch.float32)
        def _ok_grid(meta):
            return (1,)

        for tag in (1, 2):
            for _ in range(3):
                _shrink_kernel[_ok_grid](out_ptr=out, n=64, tag=tag, BLOCK=64)
        jt.sync_all(True)
        cplans = _shrink_kernel._jt_heur_fused[jt_triton._C_PLANS_KEY]
        self.assertEqual(len(cplans), 2)

        # Callback clears cplans AND returns [1] (list -> miss rc == 0 on plan 0 while len becomes 0!).
        def _clearing_miss_grid(meta):
            cplans.clear()
            return [1]

        out.zero_()
        _shrink_kernel[_clearing_miss_grid](out_ptr=out, n=64, tag=2, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_allclose(out.cpu().numpy(), np.full(64, 3.0, dtype=np.float32))

        # Re-populate 2 plans, then clear cplans on a HIT path (returning valid tuple (1,)).
        for tag in (1, 2):
            for _ in range(3):
                _shrink_kernel[_ok_grid](out_ptr=out, n=64, tag=tag, BLOCK=64)
        cplans = _shrink_kernel._jt_heur_fused[jt_triton._C_PLANS_KEY]
        self.assertGreaterEqual(len(cplans), 2)

        def _clearing_hit_grid(meta):
            cplans.clear()
            return (1,)

        out.zero_()
        _shrink_kernel[_clearing_hit_grid](out_ptr=out, n=64, tag=2, BLOCK=64)
        jt.sync_all(True)
        np.testing.assert_allclose(out.cpu().numpy(), np.full(64, 3.0, dtype=np.float32))

        # 2. make_plan sequence validation rejects non-list/tuple AT fields cleanly (never crashes).
        fm = tb._fast_launcher()
        self.assertIsNotNone(fm)
        base_spec = {
            "mode": 0,
            "n_pos": 0,
            "n_kw": 1,
            "has_warmup_kw": False,
            "is_callable_grid": False,
            "bmod_dict": {},
            "env_data": None,
            "bscope": object(),
            "cs": object(),
            "gcap": lambda: False,
            "scap": lambda: False,
            "jt_cur_dev": lambda: 0,
            "sync_fn": lambda *a: None,
            "preserve_fn": lambda *a: None,
            "jt_flags": jt.flags,
            "def_compile": None,
            "def_drv": None,
            "def_guard": None,
            "def_stats": None,
            "jitfn": _shrink_kernel.fn,
            "owner_cls": type(_shrink_kernel),
            "compile_cache": {},
            "compile_key": ("k",),
            "info": None,
            "driver_insts": {},
            "drv": None,
            "params_ref": None,
            "sig_ref": None,
            "launch_dev": 0,
            "err_cls": RuntimeError,
            "func_val": 1,
            "bx": 64,
            "shared": 0,
            "stream": 0,
            "total_slots": 0,
            "n_null_scratch": 0,
            "const_checks": [],
            "var_specs": [],
            "scalar_specs": [],
            "extra_kw_keys": [],
            "dyn_meta": [],
            "exp_cfg": triton.Config({}),
            "exp_cfg_cls": triton.Config,
            "orig_all_kw": triton.Config.all_kwargs,
            "exp_ckw": {},
            "cfg_attrs": [],
            "cfg_kw_checks": [],
            "extra_at": [],
            "static_at_key": None,
            "at_key_elems": [],
        }
        for bad_field in ("cfg_attrs", "cfg_kw_checks", "extra_at", "at_key_elems"):
            bad = dict(base_spec)
            bad[bad_field] = 12345
            with self.assertRaises((ValueError, TypeError)):
                fm.make_plan(bad)

        # 3. Dynamic class mutation (installing a data descriptor on a Config subclass) invalidates tp_version_tag.
        class _DynCfg(triton.Config):
            pass

        @triton.autotune(
            configs=[
                _DynCfg({"BLOCK": 64, "MUL": 2.0}, num_warps=2),
                _DynCfg({"BLOCK": 128, "MUL": 2.0}, num_warps=4),
            ],
            key=["n"],
        )
        @triton.jit
        def _dyn_cfg_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr, MUL: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            mask = offs < n
            tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=mask, other=0.0) * MUL, mask=mask)

        x = torch.arange(64, device="cuda", dtype=torch.float32)
        y = torch.empty_like(x)
        x.sync()
        for _ in range(3):
            _dyn_cfg_kernel[(1,)](x_ptr=x, y_ptr=y, n=64)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(64, dtype=np.float32) * 2.0)
        self.assertGreaterEqual(len(_dyn_cfg_kernel._jt_fused_plans[jt_triton._C_PLANS_KEY]), 1)

        # Mutate _DynCfg class (bumps tp_version_tag) with a data descriptor returning a new kwargs dict.
        _DynCfg.kwargs = property(lambda self: {"BLOCK": 64, "MUL": 7.0})
        _dyn_cfg_kernel[(1,)](x_ptr=x, y_ptr=y, n=64)
        jt.sync_all(True)
        np.testing.assert_allclose(y.cpu().numpy(), np.arange(64, dtype=np.float32) * 7.0)


@unittest.skipUnless(_triton_ready(), "needs CUDA and Triton")
class TestAutogradTritonAndFactoriesFastPathsCuda(unittest.TestCase):
    def setUp(self):
        self.scope = contextlib.ExitStack()
        self.scope.enter_context(jt.flag_scope(use_cuda=1, amp_reg=0))
        self.addCleanup(self.scope.close)

    def test_triton_autograd_function_direct_caller_edge_cases(self):
        import triton
        import triton.language as tl

        @triton.jit
        def _mul2_kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
            offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
            m = offs < n
            tl.store(y_ptr + offs, tl.load(x_ptr + offs, mask=m) * 2.0, mask=m)

        # 1. Normal Triton autograd.Function: direct finished caller Var path + double bwd + inplace guard.
        class _TritonMul2(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, scale_val):
                y = torch.empty_like(x)
                _mul2_kernel[(1,)](x, y, x.numel(), BLOCK=64)
                ctx.save_for_backward(x, None, y)
                ctx.scale_val = scale_val
                ctx.raw_x = x
                return y * scale_val

            @staticmethod
            def backward(ctx, go):
                x, none_v, _y = ctx.saved_tensors
                assert none_v is None
                # Use both saved_tensors and custom attribute ctx.raw_x for double-backward check.
                return go * (2.0 * ctx.scale_val) + 0.0 * (x + ctx.raw_x), None

        x = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32, requires_grad=True)
        x.sync()
        with forbid_backend_fallbacks():
            for _ in range(3):
                y = _TritonMul2.apply(x, 3.0)
                (gx,) = torch.autograd.grad(y.sum(), (x,))
                np.testing.assert_allclose(y.detach().cpu().numpy(), np.array([6., 12., 18., 24.], dtype=np.float32))
                np.testing.assert_allclose(gx.cpu().numpy(), np.full(4, 6.0, dtype=np.float32))
        self.assertTrue(getattr(_TritonMul2, "_jt_uses_triton", False))
        self.assertTrue(x.requires_grad)

        # 2. Inplace mutation of saved tensor after forward must STILL raise RuntimeError in backward.
        x_mut = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32, requires_grad=True)
        x_mut.sync()
        y_mut = _TritonMul2.apply(x_mut, 1.0)
        with torch.no_grad():
            x_mut.add_(1.0)
        with self.assertRaises(RuntimeError):
            torch.autograd.grad(y_mut.sum(), (x_mut,))

        # 3. Identity return and view return on Triton Function must NOT clear caller requires_grad.
        class _TritonIdentityAndView(torch.autograd.Function):
            @staticmethod
            def forward(ctx, a, b):
                tmp = torch.empty_like(a)
                _mul2_kernel[(1,)](a, tmp, a.numel(), BLOCK=64)
                ctx.mark_non_differentiable(b)
                return a, a.view(2, 2), b

            @staticmethod
            def backward(ctx, ga, gv, gb):
                return ga * 5.0 + gv.reshape(-1) * 7.0, None

        a = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", dtype=torch.float32, requires_grad=True)
        b = torch.tensor([5.0, 6.0, 7.0, 8.0], device="cuda", dtype=torch.float32, requires_grad=True)
        a.sync(); b.sync()
        for _ in range(3):
            o1, o2, o3 = _TritonIdentityAndView.apply(a, b)
            self.assertTrue(a.requires_grad)
            self.assertTrue(b.requires_grad)
            self.assertTrue(o1.requires_grad)
            self.assertTrue(o2.requires_grad)
            self.assertFalse(o3.requires_grad)
            (ga,) = torch.autograd.grad(o1.sum() + o2.sum(), (a,))
            np.testing.assert_allclose(ga.cpu().numpy(), np.full(4, 12.0, dtype=np.float32))

        # 4. enable_grad inside Triton Function.forward still routes backward solely through Function.backward.
        class _TritonEnableGradInside(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                tmp = torch.empty_like(inp)
                _mul2_kernel[(1,)](inp, tmp, inp.numel(), BLOCK=64)
                with torch.enable_grad():
                    out = inp * 2.0
                ctx.save_for_backward(inp)
                return out

            @staticmethod
            def backward(ctx, go):
                return go * 11.0

        for _ in range(3):
            out_eg = _TritonEnableGradInside.apply(a)
            (g_eg,) = torch.autograd.grad(out_eg.sum(), (a,))
            np.testing.assert_allclose(g_eg.cpu().numpy(), np.full(4, 11.0, dtype=np.float32))
            self.assertTrue(a.requires_grad)

        # 5. Double backward (create_graph=True) through Triton Function.
        class _TritonCube(torch.autograd.Function):
            @staticmethod
            def forward(ctx, inp):
                tmp = torch.empty_like(inp)
                _mul2_kernel[(1,)](inp, tmp, inp.numel(), BLOCK=64)
                ctx.save_for_backward(inp)
                return inp * inp * inp

            @staticmethod
            def backward(ctx, go):
                (inp,) = ctx.saved_tensors
                return go * (3.0 * inp * inp)

        for _ in range(3):
            yc = _TritonCube.apply(a)
            (g1,) = torch.autograd.grad(yc.sum(), (a,), create_graph=True)
            (g2,) = torch.autograd.grad(g1.sum(), (a,))
            np.testing.assert_allclose(g1.detach().cpu().numpy(), np.array([3., 12., 27., 48.], dtype=np.float32))
            np.testing.assert_allclose(g2.cpu().numpy(), np.array([6., 12., 18., 24.], dtype=np.float32))

        # 6. Mixed finished + pending lazy input tensor + keep_graph=1 + no_grad + __call__ override.
        a_pending = a + 1.0
        self.assertFalse(a_pending.is_finished)
        yp = _TritonMul2.apply(a_pending, 2.0)
        (gp,) = torch.autograd.grad(yp.sum(), (a,))
        np.testing.assert_allclose(gp.cpu().numpy(), np.full(4, 4.0, dtype=np.float32))

        with jt.flag_scope(keep_graph=1):
            yk = _TritonMul2.apply(a, 2.0)
            (gk,) = torch.autograd.grad(yk.sum(), (a,))
            np.testing.assert_allclose(gk.cpu().numpy(), np.full(4, 4.0, dtype=np.float32))

        seen_ng = []
        class _NeedsGradCheck(torch.autograd.Function):
            @staticmethod
            def forward(ctx, u, v):
                seen_ng.append(ctx.needs_input_grad)
                return u + v
            @staticmethod
            def backward(ctx, g):
                return g, g

        c_nograd = torch.tensor([1.0, 2.0, 3.0, 4.0], device="cuda", requires_grad=False)
        with torch.no_grad():
            ong = _NeedsGradCheck.apply(a, c_nograd)
        self.assertEqual(seen_ng, [(True, False)])
        self.assertFalse(ong.requires_grad)

        override_hit = []
        class _CustomCallOverride(torch.autograd.Function):
            def __call__(self, *args, **kw):
                override_hit.append(True)
                return super().__call__(*args, **kw)
            @staticmethod
            def forward(ctx, u):
                return u * 3.0
            @staticmethod
            def backward(ctx, g):
                return g * 3.0

        ov_out = _CustomCallOverride.apply(a)
        self.assertEqual(override_hit, [True])
        (gov,) = torch.autograd.grad(ov_out.sum(), (a,))
        np.testing.assert_allclose(gov.cpu().numpy(), np.full(4, 3.0, dtype=np.float32))

        # 7. Generic (non-Triton) Function syncing input and returning it directly must not segfault Tapes.
        class _SyncedIdentity(torch.autograd.Function):
            @staticmethod
            def forward(ctx, u):
                u.sync()
                return u
            @staticmethod
            def backward(ctx, g):
                return g * 9.0

        id_out = _SyncedIdentity.apply(a)
        self.assertTrue(a.requires_grad)
        self.assertTrue(id_out.requires_grad)
        (gid,) = torch.autograd.grad(id_out.sum(), (a,))
        np.testing.assert_allclose(gid.cpu().numpy(), np.full(4, 9.0, dtype=np.float32))

    def test_empty_like_fast_path_canonical_meta_and_preserve_format(self):
        x = torch.randn((2, 65, 2, 64), device="cuda", dtype=torch.bfloat16)
        x.sync()
        y = torch.empty_like(x)
        self.assertTrue(y.is_finished)
        self.assertEqual(y.location(), "device")
        self.assertEqual(tuple(y.shape), (2, 65, 2, 64))
        self.assertEqual(y.dtype, torch.bfloat16)
        self.assertFalse(y.requires_grad)

        # Non-canonical singleton-axis strides preserve_format must fall back properly (no kwargs & dtype kwarg).
        xt = torch.ones((2, 1, 3), device="cuda", dtype=torch.float32).transpose(0, 1)
        self.assertEqual(tuple(xt.stride()), (3, 3, 1))
        yp = torch.empty_like(xt)
        self.assertEqual(tuple(yp.stride()), (3, 3, 1))
        yp16 = torch.empty_like(xt, dtype=torch.float16)
        self.assertEqual(tuple(yp16.stride()), (3, 3, 1))
        self.assertEqual(yp16.dtype, torch.float16)

        # Meta tensor must stay meta (never hit CUDA fast path).
        xm = torch.empty((4, 8), device="meta", dtype=torch.float32)
        ym = torch.empty_like(xm)
        self.assertEqual(ym.device.type, "meta")
        self.assertEqual(tuple(ym.shape), (4, 8))

        # requires_grad=True must fall back and set requires_grad=True.
        yr = torch.empty_like(x, requires_grad=True)
        self.assertTrue(yr.requires_grad)


if __name__ == "__main__":
    unittest.main()
