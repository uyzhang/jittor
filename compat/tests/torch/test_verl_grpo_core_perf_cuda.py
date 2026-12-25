"""Regression and semantic-parity tests for generic CUDA fast paths used by verl GRPO."""
from __future__ import annotations

import gc
import math
from collections import defaultdict

import numpy as np
import pytest
import jittor as jt
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for verl GRPO core perf tests"
)


def _cuda_f32(arr, *, requires_grad: bool = False):
    x = torch.tensor(np.asarray(arr, dtype=np.float32), device="cuda", dtype=torch.float32)
    return x.requires_grad_(True) if requires_grad else x


class TestScalarZeroDimViews:
    """Zero-op 0-D shared-storage views from fast_getitem."""

    def test_0d_view_metadata_offset_and_aliasing(self):
        with torch.no_grad():
            x = _cuda_f32([10.0, 20.0, 30.0, 40.0])
            jt.sync_all(True)
            v0 = x[0]
            v2 = x[2]
            vm1 = x[-1]
            assert v0.is_finished and v2.is_finished and vm1.is_finished
            assert tuple(v0.shape) == () and v0.ndim == 0 and v0.numel() == 1
            assert tuple(v2.stride()) == () and v2.is_contiguous()
            assert v0.storage_offset() == 0
            assert v2.storage_offset() == 2
            assert vm1.storage_offset() == 3
            assert v2.data_ptr() == x.data_ptr() + 2 * 4
            assert v0._base is x and v2._base is x
            assert math.isclose(v2.item(), 30.0, rel_tol=0, abs_tol=1e-6)
            assert math.isclose(vm1.item(), 40.0, rel_tol=0, abs_tol=1e-6)

            # Mutating base propagates to live 0-D view.
            x[2] = 99.5
            assert math.isclose(v2.item(), 99.5, rel_tol=0, abs_tol=1e-6)

            # Mutating 0-D view propagates back to base.
            v0.fill_(77.25)
            assert math.isclose(x[0].item(), 77.25, rel_tol=0, abs_tol=1e-6)
            v2.copy_(_cuda_f32(12.5))
            assert math.isclose(x[2].item(), 12.5, rel_tol=0, abs_tol=1e-6)

    def test_0d_view_outlives_base_tensor_no_uaf(self):
        with torch.no_grad():
            x = _cuda_f32([1.25, 2.5, 3.75, 5.0])
            jt.sync_all(True)
            v = x[2]
            del x
            gc.collect()
            assert math.isclose(v.item(), 3.75, rel_tol=0, abs_tol=1e-6)

    def test_0d_view_multidim_strided_and_oob(self):
        rng = np.random.default_rng(7)
        arr = rng.standard_normal((3, 4, 5)).astype(np.float32)
        with torch.no_grad():
            m = _cuda_f32(arr)
            jt.sync_all(True)
            v = m[1, 2, 3]
            assert tuple(v.shape) == () and v.storage_offset() == 1 * 20 + 2 * 5 + 3
            assert math.isclose(v.item(), float(arr[1, 2, 3]), abs_tol=1e-6)

            sub = m[:, ::2, 1:]
            vs = sub[2, 1, 2]
            assert tuple(vs.shape) == ()
            assert math.isclose(vs.item(), float(arr[2, 2, 3]), abs_tol=1e-6)

            with pytest.raises(IndexError):
                _ = m[3, 0, 0]
            with pytest.raises(IndexError):
                _ = m[-4, 0, 0]

    def test_0d_view_pending_reader_not_clobbered_by_setitem(self):
        with torch.no_grad():
            x = _cuda_f32([1.0, 2.0, 3.0, 4.0])
            jt.sync_all(True)
            v = x[1]
            # Create a lazy consumer of v before mutating x[1].
            z = torch.sin(v)
            x[1] = 99.0
            assert math.isclose(z.item(), math.sin(2.0), rel_tol=1e-5, abs_tol=1e-6)
            assert math.isclose(v.item(), 99.0, abs_tol=1e-6)

    def test_0d_view_autograd_preserved(self):
        x = _cuda_f32([1.0, 2.0, 3.0, 4.0], requires_grad=True)
        v = x[2]
        y = v * 5.0
        g = torch.autograd.grad(y, (x,))[0]
        np.testing.assert_allclose(g.cpu().numpy(), [0.0, 0.0, 5.0, 0.0], atol=1e-6)

    def test_0d_view_scalar_dtype_promotion(self):
        with torch.no_grad():
            x32 = _cuda_f32([1.0, 2.0])
            x16 = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float16)
            jt.sync_all(True)
            out = x32[0] + x16
            assert out.dtype == torch.float16
            np.testing.assert_allclose(out.float().cpu().numpy(), [4.0, 5.0], atol=1e-3)


class TestEagerStackOffsetViews:
    """Eager CUDA stack over physical offset views (2..32 inputs)."""

    @pytest.mark.parametrize("n", [2, 4, 8, 16, 32])
    def test_stack_0d_offset_views(self, n):
        rng = np.random.default_rng(11 + n)
        arr = rng.standard_normal(n).astype(np.float32)
        with torch.no_grad():
            x = _cuda_f32(arr)
            jt.sync_all(True)
            # Reversed / scrambled order exercises arbitrary storage_offset_bytes.
            perm = list(reversed(range(n)))
            views = [x[i] for i in perm]
            stacked = torch.stack(views)
            assert stacked.is_finished
            assert tuple(stacked.shape) == (n,)
            np.testing.assert_allclose(stacked.cpu().numpy(), arr[perm], atol=0.0)

    def test_stack_1d_offset_views_dims_and_aliasing(self):
        rng = np.random.default_rng(19)
        arr = rng.standard_normal((6, 5)).astype(np.float32)
        with torch.no_grad():
            x = _cuda_f32(arr)
            jt.sync_all(True)
            # Duplicate views and arbitrary dim=0/1/-1.
            vs = [x[5], x[2], x[2], x[0]]
            for dim in (0, 1, -1, -2):
                out = torch.stack(vs, dim=dim)
                assert out.is_finished
                ref = np.stack([arr[5], arr[2], arr[2], arr[0]], axis=dim)
                np.testing.assert_allclose(out.cpu().numpy(), ref, atol=0.0)

    def test_stack_autograd_and_errors(self):
        x = _cuda_f32([1.0, 2.0, 3.0], requires_grad=True)
        out = torch.stack([x[2], x[0]])
        g = torch.autograd.grad((out * _cuda_f32([7.0, 11.0])).sum(), (x,))[0]
        np.testing.assert_allclose(g.cpu().numpy(), [11.0, 0.0, 7.0], atol=1e-6)

        with torch.no_grad():
            a = _cuda_f32([1.0, 2.0])
            with pytest.raises(IndexError):
                torch.stack([a[0], a[1]], dim=2)


class TestEagerSumVarStdMean:
    """Eager CUDA FP32 last-dim sum, 1D/ND var/std, and torch.mean."""

    @pytest.mark.parametrize(
        "shape,keepdim",
        [
            ((32, 512), False),
            ((32, 512), True),
            ((1, 4), False),
            ((4,), False),
            ((4,), True),
            ((7, 13), False),
            ((3, 5, 4097), False),
            ((2, 8192), True),
        ],
    )
    def test_sum_lastdim_shapes_and_unaligned_offset_views(self, shape, keepdim):
        rng = np.random.default_rng(101 + len(shape) * 17 + shape[-1])
        arr = rng.standard_normal(shape).astype(np.float32)
        x = _cuda_f32(arr)
        jt.sync_all(True)
        out = x.sum(dim=-1, keepdim=keepdim)
        assert out.is_finished
        ref = arr.sum(axis=-1, keepdims=keepdim)
        assert tuple(out.shape) == ref.shape
        np.testing.assert_allclose(out.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)

        # Unaligned offset view along last dim (storage_offset_bytes = 4).
        if shape[-1] > 2:
            with torch.no_grad():
                v = x[..., 1:]
                out_v = v.sum(dim=-1, keepdim=keepdim)
                ref_v = arr[..., 1:].sum(axis=-1, keepdims=keepdim)
                np.testing.assert_allclose(out_v.cpu().numpy(), ref_v, rtol=1e-5, atol=1e-5)

    def test_sum_edges_nan_inf_dtypes_autograd(self):
        # NaN / Inf propagation.
        with torch.no_grad():
            x = _cuda_f32([[1.0, float("nan"), 2.0], [1.0, float("inf"), -1.0], [float("inf"), float("-inf"), 0.0]])
            jt.sync_all(True)
            s = x.sum(dim=-1).cpu().numpy()
            assert np.isnan(s[0]) and np.isposinf(s[1]) and np.isnan(s[2])

            # Integer sum promotes to int64.
            xi = torch.tensor([[1, 2, 3]], device="cuda", dtype=torch.int32)
            si = xi.sum(dim=-1)
            assert si.dtype == torch.int64 and si.item() == 6

            # Explicit dtype kwarg bypasses FP32 fast path.
            xd = _cuda_f32([[1.0, 2.0]]).sum(dim=-1, dtype=torch.float64)
            assert xd.dtype == torch.float64

            # Invalid dim raises IndexError.
            with pytest.raises(IndexError):
                _cuda_f32([1.0, 2.0]).sum(dim=3)

        # Autograd outside no_grad.
        xg = _cuda_f32([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
        y = (xg.sum(dim=-1) * _cuda_f32([2.0, 3.0])).sum()
        g = torch.autograd.grad(y, (xg,))[0]
        np.testing.assert_allclose(g.cpu().numpy(), [[2, 2, 2], [3, 3, 3]], atol=1e-6)

    @pytest.mark.parametrize("shape", [(4,), (17,), (8, 32), (3, 5, 19)])
    @pytest.mark.parametrize("dim", [None, -1])
    @pytest.mark.parametrize("keepdim", [False, True])
    @pytest.mark.parametrize("correction", [0, 1, 2])
    def test_var_std_fast_parity(self, shape, dim, keepdim, correction):
        rng = np.random.default_rng(203)
        arr = (rng.standard_normal(shape) + 100.0).astype(np.float32)
        with torch.no_grad():
            x = _cuda_f32(arr)
            jt.sync_all(True)
            v = torch.var(x, dim=dim, keepdim=keepdim, correction=correction)
            s = torch.std(x, dim=dim, keepdim=keepdim, correction=correction)
            assert v.is_finished and s.is_finished
            axis = None if dim is None else -1
            ref_v = np.var(arr.astype(np.float64), axis=axis, ddof=correction, keepdims=keepdim).astype(np.float32)
            ref_s = np.sqrt(ref_v)
            assert tuple(v.shape) == ref_v.shape
            assert tuple(s.shape) == ref_s.shape
            np.testing.assert_allclose(v.cpu().numpy(), ref_v, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(s.cpu().numpy(), ref_s, rtol=1e-4, atol=1e-4)

    def test_var_std_and_mean_edge_cases(self):
        with torch.no_grad():
            # Unaligned offset view std/var/mean.
            arr = np.arange(1, 10, dtype=np.float32)
            x = _cuda_f32(arr)
            jt.sync_all(True)
            xv = x[1:6]  # offset=1 (4 bytes)
            assert math.isclose(torch.std(xv).item(), float(np.std(arr[1:6], ddof=1)), rel_tol=1e-5)
            assert math.isclose(torch.var(xv).item(), float(np.var(arr[1:6], ddof=1)), rel_tol=1e-5)

            # torch.mean hits eager path on fresh contiguous tensor.
            st = torch.stack([x[0], x[1], x[2], x[3]])
            m = torch.mean(st)
            assert m.is_finished
            assert math.isclose(m.item(), 2.5, abs_tol=1e-6)

            # width == 1, correction=1 -> NaN; correction=0 -> 0.0
            one = _cuda_f32([5.0])
            assert math.isnan(torch.std(one, correction=1).item())
            assert torch.std(one, correction=0).item() == 0.0

            # NaN / Inf inputs -> NaN
            nan_t = _cuda_f32([1.0, float("nan"), 3.0, 4.0])
            inf_t = _cuda_f32([1.0, float("inf"), 3.0, 4.0])
            assert math.isnan(torch.std(nan_t).item())
            assert math.isnan(torch.std(inf_t).item())

            # Specifying both unbiased and correction raises RuntimeError.
            with pytest.raises(RuntimeError):
                torch.std(x, unbiased=True, correction=1)

            # Non-contiguous strided view falls back cleanly.
            s2 = x[::2]
            assert math.isclose(torch.std(s2).item(), float(np.std(arr[::2], ddof=1)), rel_tol=1e-5)

        # Autograd on std/var/mean.
        xg = _cuda_f32([1.0, 2.0, 4.0, 9.0], requires_grad=True)
        for fn in (torch.mean, torch.var, torch.std):
            y = fn(xg)
            g = torch.autograd.grad(y, (xg,))[0]
            assert g.shape == xg.shape and torch.isfinite(g).all().item()


class TestEagerScalarBinaryAndTruediv:
    """Eager CUDA FP32 scalar binary ops and __truediv__/__rtruediv__."""

    def test_scalar_binary_and_truediv_parity(self):
        rng = np.random.default_rng(307)
        a_np = rng.standard_normal((17,)).astype(np.float32)
        b_np = (rng.standard_normal((17,)) + 3.5).astype(np.float32)
        with torch.no_grad():
            a = _cuda_f32(a_np)
            b = _cuda_f32(b_np)
            jt.sync_all(True)

            # Tensor / Tensor
            q = a / b
            assert q.is_finished
            np.testing.assert_allclose(q.cpu().numpy(), a_np / b_np, rtol=1e-6, atol=1e-6)

            # 0-D / 0-D and 0-D scalar ops
            a0 = a[3]
            b0 = b[5]
            for got, ref in [
                (a0 + 1e-6, a_np[3] + np.float32(1e-6)),
                (1e-6 + a0, np.float32(1e-6) + a_np[3]),
                (a0 - 2.5, a_np[3] - np.float32(2.5)),
                (2.5 - a0, np.float32(2.5) - a_np[3]),
                (a0 * 3.25, a_np[3] * np.float32(3.25)),
                (3.25 * a0, np.float32(3.25) * a_np[3]),
                (a0 / 2.5, a_np[3] / np.float32(2.5)),
                (2.5 / b0, np.float32(2.5) / b_np[5]),
                ((a0 - b0) / (b0 + 1e-6), (a_np[3] - b_np[5]) / (b_np[5] + np.float32(1e-6))),
            ]:
                assert got.is_finished
                assert math.isclose(got.item(), float(ref), rel_tol=1e-6, abs_tol=1e-6)

            # Multi-element tensor*scalar keeps lazy fusibility (e.g. scaled masked softmax) while matching numerically;
            # 1-element (0-D and (1,)) tensors execute eagerly.
            v1 = _cuda_f32([7.0])
            v16 = _cuda_f32(np.arange(1, 17, dtype=np.float32))
            jt.sync_all(True)
            assert (v1 + 0.5).is_finished and (v1 / 3.0).is_finished and (3.0 / v1).is_finished
            assert not (v16 * 0.125).is_finished
            np.testing.assert_allclose((v16 / 3.0).cpu().numpy(), np.arange(1, 17, dtype=np.float32) / np.float32(3.0), rtol=1e-6)
            np.testing.assert_allclose((3.0 / v16).cpu().numpy(), np.float32(3.0) / np.arange(1, 17, dtype=np.float32), rtol=1e-6)

    def test_div_by_zero_nan_inf_and_dtype_promotion_guards(self):
        with torch.no_grad():
            z = _cuda_f32([1.0, -1.0, 0.0])
            zeros = _cuda_f32([0.0, 0.0, 0.0])
            jt.sync_all(True)

            # IEEE div-by-zero: Tensor / Tensor and Tensor / scalar and scalar / Tensor
            for got in (z / zeros, z / 0.0, z / 0):
                arr = got.cpu().numpy()
                assert np.isposinf(arr[0]) and np.isneginf(arr[1]) and np.isnan(arr[2])

            rdiv0 = (1.0 / _cuda_f32([0.0, -0.0, 2.0])).cpu().numpy()
            assert np.isposinf(rdiv0[0]) and np.isneginf(rdiv0[1]) and math.isclose(rdiv0[2], 0.5)

            # int / int must still promote to float32 (never hit FP32 eager path).
            ai = torch.tensor([3, 5], device="cuda", dtype=torch.int32)
            bi = torch.tensor([2, 2], device="cuda", dtype=torch.int32)
            qi = ai / bi
            assert qi.dtype == torch.float32
            np.testing.assert_allclose(qi.cpu().numpy(), [1.5, 2.5], atol=1e-6)

            # float64 stays float64.
            a64 = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float64)
            b64 = torch.tensor([3.0, 4.0], device="cuda", dtype=torch.float64)
            q64 = a64 / b64
            assert q64.dtype == torch.float64

            # float32 / float64 promotes to float64.
            q_mix = _cuda_f32([1.0, 2.0]) / b64
            assert q_mix.dtype == torch.float64

            # Non-finite scalar falls back safely.
            inf_add = (_cuda_f32([1.0, -1.0]) + float("inf")).cpu().numpy()
            assert np.isposinf(inf_add[0]) and np.isposinf(inf_add[1])

        # Autograd preserved outside no_grad.
        xa = _cuda_f32([2.0, 4.0], requires_grad=True)
        xb = _cuda_f32([1.0, 2.0], requires_grad=True)
        loss = (xa / xb + 3.0 / xa).sum()
        ga, gb = torch.autograd.grad(loss, (xa, xb))
        np.testing.assert_allclose(ga.cpu().numpy(), [1.0 - 3.0 / 4.0, 0.5 - 3.0 / 16.0], rtol=1e-5)
        np.testing.assert_allclose(gb.cpu().numpy(), [-2.0, -1.0], rtol=1e-5)


class TestEndToEndVerlGrpoPattern:
    """Exact verl compute_grpo_outcome_advantage algorithm & CUDA Graph safety."""

    @staticmethod
    def _grpo(token_level_rewards, response_mask, index, epsilon=1e-6):
        scores = token_level_rewards.sum(dim=-1)
        id2score = defaultdict(list)
        id2mean = {}
        id2std = {}
        with torch.no_grad():
            bsz = scores.shape[0]
            for i in range(bsz):
                id2score[index[i]].append(scores[i])
            for idx in id2score:
                if len(id2score[idx]) == 1:
                    id2mean[idx] = torch.tensor(0.0)
                    id2std[idx] = torch.tensor(1.0)
                else:
                    scores_tensor = torch.stack(id2score[idx])
                    id2mean[idx] = torch.mean(scores_tensor)
                    id2std[idx] = torch.std(scores_tensor)
            for i in range(bsz):
                scores[i] = (scores[i] - id2mean[index[i]]) / (id2std[index[i]] + epsilon)
            scores = scores.unsqueeze(-1) * response_mask
        return scores

    def test_grpo_numerical_parity_and_zero_fallback(self):
        rng = np.random.default_rng(41)
        r_np = rng.standard_normal((32, 512)).astype(np.float32)
        m_np = (rng.random((32, 512)) > 0.1).astype(np.float32)
        groups = np.arange(32) // 4

        # FP64 NumPy reference
        sc_ref = r_np.astype(np.float64).sum(axis=-1)
        out_sc = np.empty_like(sc_ref)
        for g in range(8):
            sl = sc_ref[g * 4 : (g + 1) * 4]
            out_sc[g * 4 : (g + 1) * 4] = (sl - sl.mean()) / (sl.std(ddof=1) + 1e-6)
        ref = (out_sc[:, None] * m_np.astype(np.float64)).astype(np.float32)

        fb0 = jt.core.backend_fallback_count()
        r = _cuda_f32(r_np)
        m = _cuda_f32(m_np)
        out = self._grpo(r, m, groups)
        jt.sync_all(True)
        assert jt.core.backend_fallback_count() == fb0
        max_err = float(np.max(np.abs(out.cpu().numpy() - ref)))
        assert max_err < 1e-5, f"GRPO max_err too high: {max_err}"

    def test_step_capture_safety(self):
        rng = np.random.default_rng(55)
        x = _cuda_f32(rng.standard_normal((8, 64)))
        y = _cuda_f32(rng.standard_normal((8, 64)) + 3.0)

        def fn(a, b):
            s = a.sum(dim=-1)
            st = torch.stack([s[0], s[1], s[2], s[3]])
            return (st - torch.mean(st)) / (torch.std(st) + 1e-6) + (b.sum(dim=-1)[:4] / 2.0)

        with torch.no_grad():
            ref = fn(x, y).cpu().numpy()
            captured = jt.capture_step(fn)
            for _ in range(3):
                got = captured(x, y)
                jt.sync_all(True)
            np.testing.assert_allclose(got.cpu().numpy(), ref, rtol=1e-5, atol=1e-5)
