"""Regression tests for native SM80/SM89 FA2 D=128 backward and SDPA fast-dispatch paths."""

import gc
import math
import os
import unittest

import numpy as np
import pytest

import jittor as jt
import torch
import torch.nn.functional as F


def _cuda_ready():
    return bool(jt.compiler.has_cuda and jt.flags.use_cuda and torch.cuda.is_available())


def _sm_arch():
    if not _cuda_ready():
        return 0
    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor


def _fp64_sdpa_fwd_bwd(q, k, v, do, is_causal, scale=None, attn_mask=None):
    qn = q.detach().cpu().float().numpy().astype(np.float64)
    kn = k.detach().cpu().float().numpy().astype(np.float64)
    vn = v.detach().cpu().float().numpy().astype(np.float64)
    don = do.detach().cpu().float().numpy().astype(np.float64)
    b, hq, sq, d = qn.shape
    _, hkv, skv, _ = kn.shape
    g = hq // hkv
    ke = np.repeat(kn, g, axis=1)
    ve = np.repeat(vn, g, axis=1)
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = np.einsum("bhqd,bhkd->bhqk", qn, ke) * sc
    if is_causal:
        causal_mask = np.triu(np.ones((sq, skv), dtype=bool), k=1)
        scores = np.where(causal_mask[None, None, :, :], -np.inf, scores)
    if attn_mask is not None:
        mn = attn_mask.detach().cpu().numpy()
        if mn.dtype == np.bool_:
            scores = np.where(mn, scores, -np.inf)
        else:
            scores = scores + mn.astype(np.float64)
    row_max = np.max(scores, axis=-1, keepdims=True)
    all_masked = ~np.isfinite(row_max)
    safe_scores = np.where(all_masked, 0.0, scores - np.where(all_masked, 0.0, row_max))
    p = np.where(all_masked, 0.0, np.exp(safe_scores))
    denom = p.sum(axis=-1, keepdims=True)
    p = np.where(denom > 0.0, p / np.where(denom > 0.0, denom, 1.0), 0.0)
    o = np.einsum("bhqk,bhkd->bhqd", p, ve)
    dp = np.einsum("bhqd,bhkd->bhqk", don, ve)
    delta = (o * don).sum(axis=-1, keepdims=True)
    ds = p * (dp - delta) * sc
    dq = np.einsum("bhqk,bhkd->bhqd", ds, ke)
    dk = np.einsum("bhqk,bhqd->bhkd", ds, qn).reshape(b, hkv, g, skv, d).sum(axis=2)
    dv = np.einsum("bhqk,bhqd->bhkd", p, don).reshape(b, hkv, g, skv, d).sum(axis=2)
    return o, dq, dk, dv


def _rel_err(actual, ref):
    arr = actual.detach().cpu().float().numpy().astype(np.float64)
    return float(np.linalg.norm(arr - ref) / (np.linalg.norm(ref) + 1e-12))


def _make_qkv(b, hq, hkv, sq, skv, d, dtype, q_bshd, k_bshd, v_bshd, requires_grad=True):
    def _mk(h, s, bshd):
        if bshd:
            base = (torch.randn(b, s, h, d, device="cuda", dtype=dtype) * 0.5).detach()
            if requires_grad:
                base.requires_grad_(True)
            return base.transpose(1, 2)
        t = (torch.randn(b, h, s, d, device="cuda", dtype=dtype) * 0.5).detach()
        if requires_grad:
            t.requires_grad_(True)
        return t

    return _mk(hq, sq, q_bshd), _mk(hkv, skv, k_bshd), _mk(hkv, skv, v_bshd)


@unittest.skipUnless(_cuda_ready(), "CUDA required")
class TestSdpaBwdAndSmallPerfCuda(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1234)

    def tearDown(self):
        from jittor.backends.cuda.kernels.nn import cudnn_attention_cuda as ca
        ca._MASK_TERMS.clear()

    def _assert_fwd_bwd_parity(
        self, b, hq, hkv, sq, skv, dtype, is_causal,
        q_bshd=True, k_bshd=True, v_bshd=True, do_bshd=False,
        scale=None,
    ):
        q, k, v = _make_qkv(b, hq, hkv, sq, skv, 128, dtype, q_bshd, k_bshd, v_bshd, True)
        if do_bshd:
            do = (torch.randn(b, sq, hq, 128, device="cuda", dtype=dtype) * 0.5).transpose(1, 2)
        else:
            do = torch.randn(b, hq, sq, 128, device="cuda", dtype=dtype) * 0.5
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, scale=scale, enable_gqa=(hq != hkv)
        )
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), do)
        jt.sync_all(True)

        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, is_causal, scale=scale)
        tol = 0.025 if dtype == torch.bfloat16 else 0.006
        for label, actual, ref in (("out", out, ro), ("dq", dq, rdq), ("dk", dk, rdk), ("dv", dv, rdv)):
            err = _rel_err(actual, ref)
            self.assertLess(
                err, tol,
                f"{label} rel_err={err:.5f} >= {tol} for "
                f"(B={b}, Hq={hq}, Hkv={hkv}, Sq={sq}, Skv={skv}, dtype={dtype}, "
                f"causal={is_causal}, layouts={(q_bshd, k_bshd, v_bshd, do_bshd)}, scale={scale})"
            )
        if q_bshd and hq > 1 and sq > 1:
            self.assertTrue(out.transpose(1, 2).is_contiguous())

    def test_d128_gqa_and_mha_bf16_causal_and_noncausal_paths(self):
        # Covers both GQA_LOOP (large CTA grid), MHA direct, and SPLIT_HEAD + SPLIT_M=2 (small grid).
        configs = [
            (1, 16, 8, 512, 512, True),     # smallbw: SPLIT_HEAD + SPLIT_M=2 + REDUCE_DKV
            (1, 16, 16, 512, 512, True),    # small MHA: SPLIT_HEAD + SPLIT_M=2 + REDUCE_DKV (group=1)
            (1, 16, 8, 512, 512, False),    # small non-causal + SPLIT_M=2
            (1, 16, 8, 1024, 1024, True),   # GQA_LOOP causal
            (1, 16, 8, 1024, 1024, False),  # GQA_LOOP non-causal
            (1, 16, 16, 1024, 1024, True),  # MHA causal (SPLIT_HEAD, SPLIT_M=1)
            (2, 8, 2, 256, 256, True),      # multi-batch group=4
            (1, 4, 1, 320, 320, True),      # MQA (Hkv=1)
        ]
        for b, hq, hkv, sq, skv, causal in configs:
            self._assert_fwd_bwd_parity(b, hq, hkv, sq, skv, torch.bfloat16, causal)

    def test_d128_fp16_rectangular_and_non_multiple_of_64(self):
        configs = [
            (1, 8, 2, 320, 320, torch.float16, True, 0.11),
            (2, 4, 4, 193, 193, torch.float16, False, None),
            (1, 8, 4, 257, 131, torch.bfloat16, True, None),
            (1, 8, 4, 129, 260, torch.bfloat16, True, None),
            (1, 4, 2, 260, 300, torch.bfloat16, True, None),   # SPLIT_M=2 with empty causal tail CTAs
            (2, 4, 1, 65, 13, torch.bfloat16, True, None),
            (1, 8, 4, 261, 259, torch.bfloat16, True, None),
            (1, 4, 2, 128, 128, torch.bfloat16, False, 0.0),   # zero scale
            (1, 4, 2, 128, 128, torch.bfloat16, True, -0.05),  # negative scale
        ]
        for b, hq, hkv, sq, skv, dt, causal, scale in configs:
            self._assert_fwd_bwd_parity(b, hq, hkv, sq, skv, dt, causal, scale=scale)

    def test_d128_all_16_bhsd_bshd_layout_combinations(self):
        for mask in range(16):
            q_bshd = bool(mask & 1)
            k_bshd = bool(mask & 2)
            v_bshd = bool(mask & 4)
            do_bshd = bool(mask & 8)
            self._assert_fwd_bwd_parity(
                1, 8, 4, 256, 256, torch.bfloat16, True,
                q_bshd=q_bshd, k_bshd=k_bshd, v_bshd=v_bshd, do_bshd=do_bshd,
            )

    def test_views_offsets_slices_double_transpose_and_detached_inputs(self):
        # 1) Detached transpose view (non-live transpose view must never throw in fast resolver)
        q_det = (torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5).transpose(1, 2).detach().requires_grad_(True)
        k_det = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).transpose(1, 2).detach().requires_grad_(True)
        v_det = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).transpose(1, 2).detach().requires_grad_(True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        for _ in range(3):
            o = F.scaled_dot_product_attention(q_det, k_det, v_det, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q_det, k_det, v_det), do)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q_det, k_det, v_det, do, True)
        self.assertLess(_rel_err(o, ro), 0.025)
        self.assertLess(_rel_err(dq, rdq), 0.025)
        self.assertLess(_rel_err(dk, rdk), 0.025)
        self.assertLess(_rel_err(dv, rdv), 0.025)

        # 2) Sliced non-zero offset + transpose view in both no_grad and training
        big_q = torch.randn(1, 640, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        big_k = torch.randn(1, 640, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        big_v = torch.randn(1, 640, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        qs = big_q[:, 17:529, :, :].transpose(1, 2)
        ks = big_k[:, 19:531, :, :].transpose(1, 2)
        vs = big_v[:, 21:533, :, :].transpose(1, 2)
        with torch.no_grad():
            for _ in range(3):
                os_inf = F.scaled_dot_product_attention(qs, ks, vs, is_causal=True, enable_gqa=True)
        jt.sync_all(True)
        ro_s, _, _, _ = _fp64_sdpa_fwd_bwd(qs, ks, vs, do, True)
        self.assertLess(_rel_err(os_inf, ro_s), 0.025)

        # 3) Double-transposed tensor (contiguous again!) and reshape+transpose trick
        b_q = torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        q_tricky = b_q.reshape(1, 16, 512, 128).transpose(1, 2).transpose(1, 2)
        b_k = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k_tricky = b_k.reshape(1, 8, 512, 128).transpose(1, 2).transpose(1, 2)
        v_tricky = b_k.reshape(1, 8, 512, 128).transpose(1, 2).transpose(1, 2)
        with torch.no_grad():
            for _ in range(3):
                ot = F.scaled_dot_product_attention(q_tricky, k_tricky, v_tricky, is_causal=True, enable_gqa=True)
        jt.sync_all(True)
        ro_t, _, _, _ = _fp64_sdpa_fwd_bwd(q_tricky, k_tricky, v_tricky, do, True)
        self.assertLess(_rel_err(ot, ro_t), 0.025)

    def test_inplace_mutation_and_rebind_invalidation_on_fast_view_path(self):
        q0 = torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k0 = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        v0 = torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        q, k, v = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
        jt.sync_all(True)
        with torch.no_grad():
            # Warm _ROUTES and _WIDE_FAST_CACHE
            o1 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            # In-place mutation through base tensor
            v0.mul_(2.0)
            o2 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            diff_mul = (o2.float() - 2.0 * o1.float()).abs().max().item()
            self.assertLess(diff_mul, 0.05)

            # In-place setitem through transpose view
            v[:, :, :, :] = 0.0
            o3 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            self.assertEqual(o3.float().abs().max().item(), 0.0)

            # Rebind base.data: view q/v must stay attached to old buffer, not new data
            v0.data = torch.ones(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16)
            o4 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True).clone()
            jt.sync_all(True)
            self.assertEqual(o4.float().abs().max().item(), 0.0)

    def test_autograd_partial_requires_grad_hooks_and_retains_grad(self):
        # Partial requires_grad (only K requires grad)
        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, True, True, True, False)
        k = k.detach().requires_grad_(True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        (dk,) = torch.autograd.grad(o, (k,), do)
        jt.sync_all(True)
        _, _, rdk, _ = _fp64_sdpa_fwd_bwd(q, k, v, do, True)
        self.assertLess(_rel_err(dk, rdk), 0.025)

        # Gradient hook + retains_grad on view tensors must still fire on warm route
        q0 = (torch.randn(1, 512, 16, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        k0 = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        v0 = (torch.randn(1, 512, 8, 128, device="cuda", dtype=torch.bfloat16) * 0.5).requires_grad_(True)
        qh, kh, vh = q0.transpose(1, 2), k0.transpose(1, 2), v0.transpose(1, 2)
        qh.retain_grad()
        hook_calls = []
        qh.register_hook(lambda g: (hook_calls.append(tuple(g.shape)), g * 2.0)[1])
        o2 = F.scaled_dot_product_attention(qh, kh, vh, is_causal=True, enable_gqa=True)
        o2.backward(do)
        jt.sync_all(True)
        self.assertEqual(hook_calls, [(1, 16, 512, 128)])
        self.assertIsNotNone(qh.grad)
        self.assertIsNotNone(q0.grad)

    def test_masks_dropout_fp32_and_route_invalidation_toggles(self):
        # 1) Explicit bool mask & additive float mask (including a fully masked row)
        q, k, v = _make_qkv(1, 8, 4, 128, 128, 128, torch.bfloat16, True, True, True, True)
        do = torch.randn(1, 8, 128, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        bmask = torch.tril(torch.ones(128, 128, device="cuda", dtype=torch.bool))
        o_bm = F.scaled_dot_product_attention(q, k, v, attn_mask=bmask, enable_gqa=True)
        dq_bm, dk_bm, dv_bm = torch.autograd.grad(o_bm, (q, k, v), do)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, False, attn_mask=bmask)
        self.assertLess(_rel_err(o_bm, ro), 0.03)
        self.assertLess(_rel_err(dq_bm, rdq), 0.03)

        amask = torch.zeros(1, 1, 128, 128, device="cuda", dtype=torch.bfloat16)
        amask[:, :, :, 64:] = -1.5
        o_am = F.scaled_dot_product_attention(q, k, v, attn_mask=amask, enable_gqa=True)
        dq_am, _, _ = torch.autograd.grad(o_am, (q, k, v), do)
        jt.sync_all(True)
        ro_a, rdq_a, _, _ = _fp64_sdpa_fwd_bwd(q, k, v, do, False, attn_mask=amask)
        self.assertLess(_rel_err(o_am, ro_a), 0.03)
        self.assertLess(_rel_err(dq_am, rdq_a), 0.03)

        # 2) Dropout > 0 runs cleanly without hitting no-dropout fast path
        o_dp = F.scaled_dot_product_attention(q, k, v, dropout_p=0.1, is_causal=True, enable_gqa=True)
        dq_dp, dk_dp, dv_dp = torch.autograd.grad(o_dp, (q, k, v), do)
        jt.sync_all(True)
        self.assertTrue(torch.isfinite(o_dp).all().item())
        self.assertTrue(torch.isfinite(dq_dp).all().item())

        # 3) FP32 fallback numerical parity
        qf, kf, vf = _make_qkv(1, 4, 2, 128, 128, 128, torch.float32, True, True, True, True)
        dof = torch.randn(1, 4, 128, 128, device="cuda", dtype=torch.float32) * 0.5
        of = F.scaled_dot_product_attention(qf, kf, vf, is_causal=True, enable_gqa=True)
        dqf, dkf, dvf = torch.autograd.grad(of, (qf, kf, vf), dof)
        jt.sync_all(True)
        rof, rdqf, rdkf, rdvf = _fp64_sdpa_fwd_bwd(qf, kf, vf, dof, True)
        self.assertLess(_rel_err(of, rof), 1e-4)
        self.assertLess(_rel_err(dqf, rdqf), 1e-4)
        self.assertLess(_rel_err(dkf, rdkf), 1e-4)
        self.assertLess(_rel_err(dvf, rdvf), 1e-4)

        # 4) Deterministic algorithms toggle invalidates fast training route cleanly
        q2, k2, v2 = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, True, True, True, True)
        do2 = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        o_warm = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
        torch.autograd.grad(o_warm, (q2, k2, v2), do2)
        jt.sync_all(True)
        prev_det = torch.are_deterministic_algorithms_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            o_d1 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
            g1 = torch.autograd.grad(o_d1, (q2, k2, v2), do2)
            o_d2 = F.scaled_dot_product_attention(q2, k2, v2, is_causal=True, enable_gqa=True)
            g2 = torch.autograd.grad(o_d2, (q2, k2, v2), do2)
            jt.sync_all(True)
            self.assertEqual((o_d1 - o_d2).abs().max().item(), 0.0)
            for a, b_g in zip(g1, g2):
                self.assertEqual((a - b_g).abs().max().item(), 0.0)
        finally:
            torch.use_deterministic_algorithms(prev_det)

        # 5) training_min_scores env cache invalidation
        from jittor.compat.shim.backends import flash_attention as fa_loader
        prev_env = os.environ.get("JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES")
        try:
            os.environ["JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES"] = "12345"
            self.assertEqual(fa_loader.training_min_scores(), 12345)
            os.environ["JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES"] = "0"
            self.assertEqual(fa_loader.training_min_scores(), 0)
        finally:
            if prev_env is None:
                os.environ.pop("JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES", None)
            else:
                os.environ["JITTOR_FLASH_ATTN_TRAINING_MIN_SCORES"] = prev_env

    def test_step_capture_and_zero_vram_leak(self):
        # Verify StepCapture replays cleanly with guarded async flush skipped inside capture
        from jittor._runtime import step_capture
        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, True, True, True, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        def _step():
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
            return o, dq, dk, dv

        cap = step_capture.StepCapture(_step)
        r0 = cap()
        r1 = cap()
        r2 = cap()
        jt.sync_all(True)
        for a, b_r in zip(r0, r1):
            self.assertLess((a.float() - b_r.float()).abs().max().item(), 0.02)
        for a, b_r in zip(r0, r2):
            self.assertLess((a.float() - b_r.float()).abs().max().item(), 0.02)
        del cap, r0, r1, r2

        # Verify zero VRAM & hold-var leak across repeated warm fwd+bwd steps
        gc.collect()
        jt.gc()
        jt.sync_all(True)
        base_mem = torch.cuda.memory_allocated()
        for _ in range(15):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)
            del o, dq, dk, dv
        gc.collect()
        jt.gc()
        jt.sync_all(True)
        end_mem = torch.cuda.memory_allocated()
        self.assertEqual(end_mem - base_mem, 0)


    def test_eager_fa2_d128_direct_hits_parameter_and_backward_dot_api(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        mod = fb._load_eager_module()
        self.assertIsNotNone(mod)
        self.assertTrue(mod.stream_hooks_ready())

        # Warm routes first so _ROUTES fast path is active
        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        for _ in range(2):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)

        fwd_hits = [0]
        bwd_hits = [0]
        orig_fwd = fb._EAGER_LAUNCH_FWD[0]
        orig_bwd = fb._EAGER_LAUNCH_BWD[0]

        def _wrap_fwd(*a):
            res = orig_fwd(*a)
            if res:
                fwd_hits[0] += 1
            return res

        def _wrap_bwd(*a):
            res = orig_bwd(*a)
            if res:
                bwd_hits[0] += 1
            return res

        try:
            fb._EAGER_LAUNCH_FWD[0] = _wrap_fwd
            fb._EAGER_LAUNCH_BWD[0] = _wrap_bwd

            # 1) Training eager fwd + bwd (SPLIT_M=2 GQA causal, BHSD)
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)
            self.assertGreaterEqual(fwd_hits[0], 1)
            self.assertGreaterEqual(bwd_hits[0], 1)
            self.assertIs(type(o), torch.Tensor)
            self.assertIs(type(dq), torch.Tensor)
            ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)
            for actual, ref in ((o, ro), (dq, rdq), (dk, rdk), (dv, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)

            # 2) Inference eager fwd (return_stats=False, BSHD & BHSD)
            fwd_before = fwd_hits[0]
            with torch.no_grad():
                qi, ki, vi = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, False)
                jt.sync_all(True)
                for _ in range(2):
                    oi = F.scaled_dot_product_attention(qi, ki, vi, is_causal=True, enable_gqa=True)
                jt.sync_all(True)
            self.assertGreater(fwd_hits[0], fwd_before)
            self.assertIs(type(oi), torch.Tensor)
            roi, _, _, _ = _fp64_sdpa_fwd_bwd(qi, ki, vi, do, True)
            self.assertLess(_rel_err(oi, roi), 0.025)

            # 3) torch.nn.Parameter inputs + .backward() API -> outputs must be plain torch.Tensor
            qp = torch.nn.Parameter((torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5).detach())
            kp = torch.nn.Parameter((torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5).detach())
            vp = torch.nn.Parameter((torch.randn(1, 8, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5).detach())
            jt.sync_all(True)
            op = F.scaled_dot_product_attention(qp, kp, vp, is_causal=True, enable_gqa=True)
            self.assertIs(type(op), torch.Tensor)
            self.assertNotIsInstance(op, torch.nn.Parameter)
            (op * do).sum().backward()
            jt.sync_all(True)
            self.assertIs(type(qp.grad), torch.Tensor)
            rop, rdqp, rdkp, rdvp = _fp64_sdpa_fwd_bwd(qp, kp, vp, do, True)
            self.assertLess(_rel_err(op, rop), 0.025)
            self.assertLess(_rel_err(qp.grad, rdqp), 0.025)
            self.assertLess(_rel_err(kp.grad, rdkp), 0.025)
            self.assertLess(_rel_err(vp.grad, rdvp), 0.025)

            # 4) Partial requires_grad (only Q requires grad; K/V frozen)
            kf = kp.detach()
            vf = vp.detach()
            qp.grad = None
            jt.sync_all(True)
            op_part = F.scaled_dot_product_attention(qp, kf, vf, is_causal=True, enable_gqa=True)
            self.assertTrue(op_part.requires_grad)
            (dq_only,) = torch.autograd.grad(op_part, (qp,), do)
            jt.sync_all(True)
            self.assertLess(_rel_err(dq_only, rdqp), 0.025)
        finally:
            fb._EAGER_LAUNCH_FWD[0] = orig_fwd
            fb._EAGER_LAUNCH_BWD[0] = orig_bwd

    def test_eager_fallback_on_unfinished_inputs_offset_keep_graph_and_user_stream(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        from jittor.backends.cuda.kernels.nn import fa2_bwd_cuda as fb

        # Warm eager module
        self.assertIsNotNone(fb._load_eager_module())

        q0, k0, v0 = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)

        # 1) Unfinished lazy inputs fall back cleanly to jt.code with exact parity
        q_lazy = (q0 + 0.0).detach().requires_grad_(True)
        k_lazy = (k0 + 0.0).detach().requires_grad_(True)
        v_lazy = (v0 + 0.0).detach().requires_grad_(True)
        o_lazy = F.scaled_dot_product_attention(q_lazy, k_lazy, v_lazy, is_causal=True, enable_gqa=True)
        dq_l, dk_l, dv_l = torch.autograd.grad(o_lazy, (q_lazy, k_lazy, v_lazy), do)
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q0, k0, v0, do, True)
        for actual, ref in ((o_lazy, ro), (dq_l, rdq), (dk_l, rdk), (dv_l, rdv)):
            self.assertLess(_rel_err(actual, ref), 0.025)

        # 2) Non-zero storage offset slice falls back cleanly
        q_big = torch.randn(1, 16, 544, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        k_big = torch.randn(1, 8, 544, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        v_big = torch.randn(1, 8, 544, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        q_off = q_big[:, :, 16:528, :].detach().requires_grad_(True)
        k_off = k_big[:, :, 16:528, :].detach().requires_grad_(True)
        v_off = v_big[:, :, 16:528, :].detach().requires_grad_(True)
        o_off = F.scaled_dot_product_attention(q_off, k_off, v_off, is_causal=True, enable_gqa=True)
        dq_o, dk_o, dv_o = torch.autograd.grad(o_off, (q_off, k_off, v_off), do)
        jt.sync_all(True)
        ro2, rdq2, rdk2, rdv2 = _fp64_sdpa_fwd_bwd(q_off, k_off, v_off, do, True)
        for actual, ref in ((o_off, ro2), (dq_o, rdq2), (dk_o, rdk2), (dv_o, rdv2)):
            self.assertLess(_rel_err(actual, ref), 0.025)

        # 3) Custom user torch.cuda.Stream bypasses eager launch safely (enter_eager_stream returns False)
        orig_fwd = fb._EAGER_LAUNCH_FWD[0]
        orig_bwd = fb._EAGER_LAUNCH_BWD[0]
        stream_eager_ok = [0]

        def _chk_fwd(*a):
            r = orig_fwd(*a)
            if r:
                stream_eager_ok[0] += 1
            return r

        def _chk_bwd(*a):
            r = orig_bwd(*a)
            if r:
                stream_eager_ok[0] += 1
            return r

        try:
            fb._EAGER_LAUNCH_FWD[0] = _chk_fwd
            fb._EAGER_LAUNCH_BWD[0] = _chk_bwd
            user_stream = torch.cuda.Stream()
            with torch.cuda.stream(user_stream):
                o_s = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True, enable_gqa=True)
                dq_s, dk_s, dv_s = torch.autograd.grad(o_s, (q0, k0, v0), do)
            user_stream.synchronize()
            jt.sync_all(True)
            self.assertEqual(stream_eager_ok[0], 0)
            for actual, ref in ((o_s, ro), (dq_s, rdq), (dk_s, rdk), (dv_s, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)

            # 4) keep_graph=1 bypasses eager launch cleanly
            with jt.flag_scope(keep_graph=1):
                o_kg = F.scaled_dot_product_attention(q0, k0, v0, is_causal=True, enable_gqa=True)
                dq_kg, dk_kg, dv_kg = torch.autograd.grad(o_kg, (q0, k0, v0), do)
                jt.sync_all(True)
            self.assertEqual(stream_eager_ok[0], 0)
            for actual, ref in ((o_kg, ro), (dq_kg, rdq), (dk_kg, rdk), (dv_kg, rdv)):
                self.assertLess(_rel_err(actual, ref), 0.025)
        finally:
            fb._EAGER_LAUNCH_FWD[0] = orig_fwd
            fb._EAGER_LAUNCH_BWD[0] = orig_bwd

    def test_eager_cross_thread_and_empty_cache_safety(self):
        if not (80 <= _sm_arch() < 90):
            self.skipTest("SM80/SM89 required for native eager FA2 D=128")
        import threading

        q, k, v = _make_qkv(1, 16, 8, 512, 512, 128, torch.bfloat16, False, False, False, True)
        do = torch.randn(1, 16, 512, 128, device="cuda", dtype=torch.bfloat16) * 0.5
        jt.sync_all(True)
        ro, rdq, rdk, rdv = _fp64_sdpa_fwd_bwd(q, k, v, do, True)

        # Warm on main thread
        o0 = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        torch.autograd.grad(o0, (q, k, v), do)
        jt.sync_all(True)

        # Run on a worker thread (verifies backend_compute_stream_acquire/release handoff)
        box = {}
        def _worker():
            try:
                ow = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
                dqw, dkw, dvw = torch.autograd.grad(ow, (q, k, v), do)
                jt.sync_all(True)
                box["res"] = (ow, dqw, dkw, dvw)
            except BaseException as exc:
                box["err"] = exc

        th = threading.Thread(target=_worker)
        th.start()
        th.join()
        if "err" in box:
            raise box["err"]
        for actual, ref in zip(box["res"], (ro, rdq, rdk, rdv)):
            self.assertLess(_rel_err(actual, ref), 0.025)
        del box, o0

        # Repeated eager steps + torch.cuda.empty_cache() leaves 0 B leaked
        gc.collect()
        jt.gc()
        torch.cuda.empty_cache()
        jt.sync_all(True)
        base_alloc = torch.cuda.memory_allocated()
        for _ in range(25):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            dq, dk, dv = torch.autograd.grad(o, (q, k, v), do)
            jt.sync_all(True)
            del o, dq, dk, dv
        gc.collect()
        jt.gc()
        torch.cuda.empty_cache()
        jt.sync_all(True)
        self.assertEqual(torch.cuda.memory_allocated() - base_alloc, 0)

if __name__ == "__main__":
    unittest.main()
