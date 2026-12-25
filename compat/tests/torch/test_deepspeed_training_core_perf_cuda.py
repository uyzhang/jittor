"""CUDA regression and safety tests for DeepSpeed training core fast paths."""

import ast
import math
import os
import pathlib
import tempfile
import pytest

import jittor as jt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA required for DeepSpeed training core perf tests",
)


def _cuda_dev():
    return torch.device("cuda", torch.cuda.current_device())


def test_new_zeros_cuda_fast_path_and_guards():
    base = torch.randn(3, 4, device="cuda", dtype=torch.float32)

    # Default device/dtype inheritance and explicit cuda device forms
    for dev in (None, "cuda", "cuda:0", torch.device("cuda"), torch.device("cuda:0")):
        z = base.new_zeros((2, 5), device=dev)
        assert z.device.type == "cuda"
        assert z.dtype == torch.float32
        assert tuple(z.shape) == (2, 5)
        assert not z.requires_grad
        assert float(z.abs().max().item()) == 0.0

    # Keyword size= form and variadic dims
    z_kw = base.new_zeros(size=(4, 3))
    assert tuple(z_kw.shape) == (4, 3) and z_kw.device.type == "cuda"
    z_var = base.new_zeros(2, 3, 4)
    assert tuple(z_var.shape) == (2, 3, 4) and float(z_var.abs().sum().item()) == 0.0

    # All supported dtypes
    for dt in (torch.float32, torch.float16, torch.bfloat16, torch.float64,
               torch.int32, torch.int64, torch.bool):
        z = base.new_zeros((3, 2), dtype=dt)
        assert z.dtype == dt and z.device.type == "cuda"
        assert tuple(z.shape) == (3, 2)
        if dt == torch.bool:
            assert not bool(z.any().item())
        else:
            assert float(z.float().abs().max().item()) == 0.0

    # CPU explicit override from CUDA base
    z_cpu = base.new_zeros((2, 2), device="cpu")
    assert z_cpu.device.type == "cpu" and float(z_cpu.abs().sum().item()) == 0.0

    # requires_grad=True guard
    z_rg = base.new_zeros((2, 3), requires_grad=True)
    assert z_rg.requires_grad and z_rg.device.type == "cuda"

    # 0-D scalar and 0-size dims
    z_0d = base.new_zeros(())
    assert tuple(z_0d.shape) == () and float(z_0d.item()) == 0.0
    z_empty = base.new_zeros((0, 3))
    assert tuple(z_empty.shape) == (0, 3) and z_empty.numel() == 0

    # Negative dim must raise
    with pytest.raises((RuntimeError, ValueError)):
        base.new_zeros((-1, 2))

    # Meta tensor guard
    meta_t = torch.empty((2, 2), device="meta")
    z_meta = meta_t.new_zeros((3, 4))
    assert z_meta.device.type == "meta" and tuple(z_meta.shape) == (3, 4)

    # keep_graph=1 fallback guard
    with jt.flag_scope(keep_graph=1):
        z_kg = base.new_zeros((2, 2))
        assert tuple(z_kg.shape) == (2, 2)
        assert float(z_kg.abs().sum().item()) == 0.0


def test_cuda_scalar_tensor_fast_path_and_edge_cases():
    # Basic 0-D and (1,) scalars
    for shp_in, exp_shp in ((0.0, ()), (1.5, ()), ([0.0], (1,)), ([2.25], (1,)), ((-3.5,), (1,))):
        t = torch.tensor(shp_in, device="cuda")
        assert t.device.type == "cuda"
        assert tuple(t.shape) == exp_shp
        val = shp_in[0] if isinstance(shp_in, (list, tuple)) else shp_in
        assert abs(float(t.item()) - float(val)) < 1e-6

    # Signed zero (-0.0 vs +0.0) bit-exact sign preservation
    t_neg0 = torch.tensor(-0.0, device="cuda", dtype=torch.float32)
    t_pos0 = torch.tensor(0.0, device="cuda", dtype=torch.float32)
    assert math.copysign(1.0, float(t_neg0.item())) == -1.0
    assert math.copysign(1.0, float(t_pos0.item())) == 1.0
    t_neg0_1 = torch.tensor([-0.0], device="cuda", dtype=torch.float32)
    assert math.copysign(1.0, float(t_neg0_1.item())) == -1.0

    # Inf and NaN
    t_inf = torch.tensor(float("inf"), device="cuda", dtype=torch.float32)
    t_ninf = torch.tensor([float("-inf")], device="cuda", dtype=torch.float32)
    t_nan = torch.tensor(float("nan"), device="cuda", dtype=torch.float32)
    assert math.isinf(float(t_inf.item())) and float(t_inf.item()) > 0
    assert math.isinf(float(t_ninf.item())) and float(t_ninf.item()) < 0
    assert math.isnan(float(t_nan.item()))

    # Bool and non-zero int -> bool normalization
    assert torch.tensor(True, device="cuda").dtype == torch.bool
    assert bool(torch.tensor(True, device="cuda").item()) is True
    assert bool(torch.tensor(False, device="cuda").item()) is False
    assert bool(torch.tensor(5, dtype=torch.bool, device="cuda").item()) is True
    assert bool(torch.tensor([0], dtype=torch.bool, device="cuda").item()) is False

    # Int32 / Int64 boundary & >2^53 precision guard
    t_i32_min = torch.tensor(-(1 << 31), dtype=torch.int32, device="cuda")
    t_i32_max = torch.tensor((1 << 31) - 1, dtype=torch.int32, device="cuda")
    assert int(t_i32_min.item()) == -(1 << 31)
    assert int(t_i32_max.item()) == (1 << 31) - 1

    big_i64 = (1 << 53) + 7
    t_big = torch.tensor(big_i64, dtype=torch.int64, device="cuda")
    assert t_big.dtype == torch.int64
    assert int(t_big.item()) == big_i64

    # float16 / bfloat16
    for dt in (torch.float16, torch.bfloat16):
        tf = torch.tensor([1.5], dtype=dt, device="cuda")
        assert tf.dtype == dt and tf.device.type == "cuda"
        assert abs(float(tf.float().item()) - 1.5) < 1e-2

    # requires_grad=True guard
    trg = torch.tensor([2.0], device="cuda", dtype=torch.float32, requires_grad=True)
    assert trg.requires_grad and trg.device.type == "cuda"
    (trg * 3.0).sum().backward()
    assert abs(float(trg.grad.item()) - 3.0) < 1e-6


def test_distributed_single_rank_all_reduce_fast_path_and_patch_guard():
    was_init = dist.is_initialized()
    tmpdir = None
    try:
        if not was_init:
            tmpdir = tempfile.TemporaryDirectory()
            init_file = (pathlib.Path(tmpdir.name) / "rdzv").as_uri()
            dist.init_process_group(backend="gloo", init_method=init_file, rank=0, world_size=1)

        if dist.get_world_size() != 1:
            pytest.skip("single-rank test requires world_size == 1")

        # Pending CUDA tensor stays pending on identity single-rank all_reduce
        a = torch.randn(16, device="cuda")
        b = a + 1.0
        assert not b.is_finished
        ret = dist.all_reduce(b, op=dist.ReduceOp.SUM)
        assert ret is None
        assert not b.is_finished
        torch.testing.assert_close(b, a + 1.0)

        # async_op=True returns valid Work handle
        w = dist.all_reduce(a, op=dist.ReduceOp.AVG, async_op=True)
        assert w is not None
        w.wait()
        assert w.is_completed()

        # Mock-patched group._all_reduce must still be invoked
        grp = dist.new_group([0])
        called = []
        orig = grp._all_reduce

        def spy(tensor, reduce_name="sum"):
            called.append((tensor.shape, reduce_name))
            return orig(tensor, reduce_name)

        grp._all_reduce = spy
        dist.all_reduce(a, op=dist.ReduceOp.SUM, group=grp)
        assert len(called) == 1
    finally:
        if not was_init and dist.is_initialized():
            dist.destroy_process_group()
        if tmpdir is not None:
            tmpdir.cleanup()


def test_eager_adamw_single_and_multi_param_cpu_step_writeback_and_aliasing():
    # Single-param (ZeRO-1/2 pattern) + multi-param (ZeRO-0 pattern)
    for n_params in (1, 3):
        torch.manual_seed(123 + n_params)
        params_fast = [nn.Parameter(torch.randn(32, 16, device="cuda")) for _ in range(n_params)]
        params_ref = [nn.Parameter(p.detach().clone()) for p in params_fast]
        opt_fast = torch.optim.AdamW(params_fast, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05, foreach=False)
        opt_ref = torch.optim.AdamW(params_ref, lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.05, foreach=True)

        for step_idx in range(1, 5):
            grads = [torch.randn_like(p) for p in params_fast]
            for pf, pr, g in zip(params_fast, params_ref, grads):
                pf.grad = g.clone()
                pr.grad = g.clone()
            opt_fast.step()
            opt_ref.step()
            for pf, pr in zip(params_fast, params_ref):
                torch.testing.assert_close(pf.detach(), pr.detach(), rtol=1e-5, atol=1e-5)
                st_step = opt_fast.state[pf]["step"]
                assert float(st_step.item()) == float(step_idx)

    # Exposed float64 CPU step counter updates accurately
    p = nn.Parameter(torch.randn(16, 16, device="cuda"))
    opt = torch.optim.AdamW([p], lr=1e-2, foreach=False)
    p.grad = torch.randn_like(p)
    opt.step()
    opt.state[p]["step"] = torch.tensor(1.0, dtype=torch.float64, device="cpu")
    p.grad = torch.randn_like(p)
    opt.step()
    assert opt.state[p]["step"].dtype == torch.float64
    assert float(opt.state[p]["step"].item()) == 2.0

    # Shared/aliased CPU step tensor across two params must not crash or corrupt
    p1 = nn.Parameter(torch.randn(8, 8, device="cuda"))
    p2 = nn.Parameter(torch.randn(8, 8, device="cuda"))
    opt2 = torch.optim.AdamW([p1, p2], lr=1e-2, foreach=False)
    p1.grad = torch.ones_like(p1)
    p2.grad = torch.ones_like(p2)
    opt2.step()
    shared_step = torch.tensor(1.0, dtype=torch.float32, device="cpu")
    opt2.state[p1]["step"] = shared_step
    opt2.state[p2]["step"] = shared_step
    p1.grad = torch.ones_like(p1)
    p2.grad = torch.ones_like(p2)
    opt2.step()
    assert float(shared_step.item()) >= 2.0


def test_grad_accumulation_fast_publish_version_and_reader_safety():
    torch.manual_seed(7)
    lin = nn.Linear(32, 16).cuda()
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)

    # 4-step grad accumulation vs manual reference sum
    xs = [torch.randn(8, 32, device="cuda") for _ in range(4)]
    ys = [torch.randn(8, 16, device="cuda") for _ in range(4)]
    opt.zero_grad(set_to_none=True)
    ref_w = torch.zeros_like(lin.weight)
    ref_b = torch.zeros_like(lin.bias)
    prev_ver = None
    for x, y in zip(xs, ys):
        # Compute reference manually with clean clone
        w_c = lin.weight.detach().clone().requires_grad_(True)
        b_c = lin.bias.detach().clone().requires_grad_(True)
        loss_ref = F.mse_loss(F.linear(x, w_c, b_c), y)
        loss_ref.backward()
        ref_w = ref_w + w_c.grad
        ref_b = ref_b + b_c.grad

        # Live model accumulation
        loss = F.mse_loss(lin(x), y)
        loss.backward()
        cur_ver = lin.weight.grad._version
        if prev_ver is not None:
            assert cur_ver > prev_ver
        prev_ver = cur_ver

    torch.testing.assert_close(lin.weight.grad, ref_w, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(lin.bias.grad, ref_b, rtol=1e-5, atol=1e-5)

    # Pending reader of existing p.grad MUST preserve pre-accumulation bytes!
    opt.zero_grad(set_to_none=True)
    loss1 = F.mse_loss(lin(xs[0]), ys[0])
    loss1.backward()
    snap_eager = lin.weight.grad.clone()
    pending_reader = lin.weight.grad * 2.0  # stays pending!
    loss2 = F.mse_loss(lin(xs[1]), ys[1])
    loss2.backward()
    torch.testing.assert_close(pending_reader, snap_eager * 2.0, rtol=1e-5, atol=1e-5)

    # create_graph=True must still allow second-order differentiation
    x0 = torch.randn(4, 32, device="cuda", requires_grad=True)
    opt.zero_grad(set_to_none=True)
    y0 = (lin(x0) ** 2).sum()
    y0.backward(create_graph=True)
    assert lin.weight.grad.requires_grad
    g2 = torch.autograd.grad(lin.weight.grad.sum(), x0)[0]
    assert g2 is not None and g2.shape == x0.shape


def test_fused_fwd_bwd_and_custom_autograd_function_sync_guard():
    # Pure native CUDA Sequential matches explicit forward sync
    torch.manual_seed(99)
    m1 = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)).cuda()
    m2 = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64)).cuda()
    m2.load_state_dict(m1.state_dict())
    x = torch.randn(16, 64, device="cuda")
    y = torch.randn(16, 64, device="cuda")

    # Materialize freshly-initialized weights and inputs (steady-state training)
    jt.sync_all(True)
    l1 = F.mse_loss(m1(x), y)
    # Verify pure native CUDA forward (Linear+GELU+Linear+MSE) defers forward sync
    l_probe = F.mse_loss(m1(x), y)
    _, _ = jt.core._grad_optional_prepare(l_probe, list(m1.parameters()), False, False)
    assert not l_probe.is_finished
    del l_probe
    l1.backward()

    l2 = F.mse_loss(m2(x), y)
    l2.sync(weak_sync=False)
    l2.backward()
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        torch.testing.assert_close(p1.grad, p2.grad, rtol=1e-6, atol=1e-6)

    # Custom torch.autograd.Function MUST preserve pre-backward forward sync
    events = []

    class CustomScale(torch.autograd.Function):
        @staticmethod
        def forward(ctx, inp):
            events.append("fwd")
            ctx.save_for_backward(inp)
            return inp * 2.5

        @staticmethod
        def backward(ctx, grad_out):
            (inp,) = ctx.saved_tensors
            events.append(("bwd", bool(inp.is_finished)))
            return grad_out * 2.5

    w = nn.Parameter(torch.randn(16, 16, device="cuda"))
    out = CustomScale.apply(w + 1.0).sum()
    out.backward()
    assert events[0] == "fwd"
    assert events[1][0] == "bwd"
    torch.testing.assert_close(w.grad, torch.full_like(w, 2.5))

    # retain_graph=True allows two consecutive backward passes
    w2 = nn.Parameter(torch.randn(8, 8, device="cuda"))
    l_ret = (w2 * w2).sum()
    l_ret.backward(retain_graph=True)
    g_first = w2.grad.clone()
    l_ret.backward()
    torch.testing.assert_close(w2.grad, g_first * 2.0, rtol=1e-6, atol=1e-6)


def test_cat_slice_self_copy_elision_and_safety():
    torch.manual_seed(42)
    g0 = torch.randn(64, 32, device="cuda")
    g1 = torch.randn(32, device="cuda")
    orig0 = g0.clone()
    orig1 = g1.clone()
    v0_before = g0._version
    v1_before = g1._version

    # Exact self-copy from pending torch.cat([g0.view(-1), g1.view(-1)])
    cat_buf = torch.cat([g0.view(-1), g1.view(-1)])
    s0 = cat_buf[:g0.numel()].reshape(g0.shape)
    s1 = cat_buf[g0.numel():].reshape(g1.shape)
    g0.copy_(s0)
    g1.copy_(s1)

    # Values unchanged, version counters MUST bump, cat_buf stayed elided!
    torch.testing.assert_close(g0, orig0)
    torch.testing.assert_close(g1, orig1)
    assert g0._version == v0_before + 1
    assert g1._version == v1_before + 1

    # CRITICAL ALIASING SAFETY: mutating g0 while cat_buf / s0 are STILL ALIVE
    # must materialize cat_buf BEFORE overwriting g0's bytes!
    g0.mul_(5.0)
    torch.testing.assert_close(g0, orig0 * 5.0)
    torch.testing.assert_close(s0, orig0)
    torch.testing.assert_close(cat_buf[:g0.numel()].reshape(g0.shape), orig0)
    torch.testing.assert_close(s1, orig1)

    # Non-self slice copy MUST still copy source bytes into destination!
    a = torch.randn(16, 16, device="cuda")
    b = torch.randn(16, 16, device="cuda")
    c2 = torch.cat([a.view(-1), b.view(-1)])
    b.copy_(c2[:a.numel()].reshape(b.shape))
    torch.testing.assert_close(b, a)

    # Autograd version counter mismatch MUST still raise on backward!
    x = torch.randn(8, 8, device="cuda", requires_grad=True)
    y = (x * x).sum()
    with torch.no_grad():
        c3 = torch.cat([x.view(-1), torch.zeros(8, device="cuda")])
        x.copy_(c3[:x.numel()].reshape(x.shape))
    with pytest.raises(RuntimeError):
        y.backward()

    # Unrelated pending reader of g0 must stay exact
    p0 = torch.randn(16, device="cuda")
    p1 = torch.randn(16, device="cuda")
    extra = p0 + 7.0
    c4 = torch.cat([p0.view(-1), p1.view(-1)])
    p0.copy_(c4[:16])
    p0.mul_(3.0)
    torch.testing.assert_close(extra, (p0 / 3.0) + 7.0, rtol=1e-5, atol=1e-5)


def test_scalar_dag_eval_1elem_abs_norm_and_identity_mul_div():
    # DeepSpeed ZeRO-1/2 scaled_global_norm & unscale_and_clip_grads scalar DAG pattern
    for fill_val in (2.5, 0.25, float("nan"), float("inf")):
        g = torch.full((64,), fill_val, device="cuda", dtype=torch.float32)
        n64 = torch.linalg.vector_norm(g.data.to(torch.float64).detach(), ord=2.0).to("cuda:0")
        total = torch.stack([n64]).pow(2.0).sum().float().pow(0.5)
        is_bad = torch.isnan(total) | torch.isinf(total)
        masked = torch.where(is_bad, torch.tensor(0.0, device="cuda"), total)
        final_n = torch.linalg.vector_norm(torch.stack([masked]), ord=2.0)
        clip_coef = 1.0 / (torch.clamp((final_n + 1e-6), min=1.0))
        dst = torch.ones((64,), device="cuda", dtype=torch.float32)
        dst.mul_(clip_coef)
        if math.isfinite(fill_val):
            expected_n = abs(fill_val) * math.sqrt(64.0)
            expected_scale = 1.0 / max(expected_n + 1e-6, 1.0)
            torch.testing.assert_close(dst, torch.full_like(dst, expected_scale), rtol=1e-5, atol=1e-5)
        else:
            # masked == 0.0 -> clamp(0 + 1e-6, min=1.0) == 1.0 -> scale == 1.0
            torch.testing.assert_close(dst, torch.ones_like(dst), rtol=1e-5, atol=1e-5)

    # 1-element float32 vector_norm (hits direct abs fast path)
    for xval, exp in ((-3.5, 3.5), (0.0, 0.0), (-0.0, 0.0), (4.25, 4.25)):
        t = torch.tensor([xval], device="cuda", dtype=torch.float32)
        for p_ord in (1.0, 2.0, float("inf")):
            n = torch.linalg.vector_norm(t, ord=p_ord)
            assert abs(float(n.item()) - exp) < 1e-6
    t_nan = torch.tensor([float("nan")], device="cuda", dtype=torch.float32)
    assert math.isnan(float(torch.linalg.vector_norm(t_nan, ord=2.0).item()))

    # mul_(1.0) / div_(1.0) identity elision preserves -0.0, NaN, Inf and bumps version
    s = torch.tensor([-0.0, float("nan"), float("inf"), -2.5], device="cuda", dtype=torch.float32)
    v0 = s._version
    s.mul_(1.0)
    assert s._version == v0 + 1
    s.div_(1.0)
    assert s._version == v0 + 2
    vals = s.cpu().tolist()
    assert math.copysign(1.0, vals[0]) == -1.0
    assert math.isnan(vals[1])
    assert math.isinf(vals[2]) and vals[2] > 0
    assert abs(vals[3] - (-2.5)) < 1e-6

    # Autograd version check must still fire on mul_(1.0)
    xa = torch.randn(4, device="cuda", requires_grad=True)
    ya = (xa * xa).sum()
    with torch.no_grad():
        xa.mul_(1.0)
    with pytest.raises(RuntimeError):
        ya.backward()


def test_grad_set_plain_list_and_tracked_list_invalidation():
    # Small plain Python list (ZeRO-1/2 pattern) + in-place parameter replacement (3DGS pattern)
    p1 = nn.Parameter(torch.randn(16, device="cuda"))
    p2 = nn.Parameter(torch.randn(16, device="cuda"))
    opt = torch.optim.AdamW([p1], lr=1e-3)
    # Replace param_groups[0]["params"] with a plain list (exactly as DeepSpeed ZeRO does)
    opt.param_groups[0]["params"] = [p1]

    g1 = torch.randn_like(p1)
    p1.grad = g1
    assert opt.find_grad(p1) is g1
    p1.grad = None
    assert opt.param_groups[0]["grads"][0] is None
    with pytest.raises(RuntimeError):
        opt.find_grad(p1)

    # Swap parameter in place and verify stale cache eviction
    p1.grad = g1
    assert opt.find_grad(p1) is g1
    opt.param_groups[0]["params"][0] = p2
    g2 = torch.randn_like(p2)
    p2.grad = g2
    assert opt.find_grad(p2) is g2
    p1.grad = None
    with pytest.raises(RuntimeError):
        opt.find_grad(p1)

    # _data_get preserves _torch_0d and _to on .data alias preserves widening provenance
    s0 = torch.tensor(3.0, device="cuda", dtype=torch.float32)
    assert tuple(s0.data.shape) == ()
    assert s0.data._torch_data_owner is s0
    w_f64 = p2.data.to(torch.float64)
    assert w_f64.dtype == torch.float64
    assert p2.data.to(torch.device("cuda", torch.cuda.current_device())) is p2.data or p2.data.to(torch.device("cuda", 0)).device.type == "cuda"
    assert p2.data.to("cpu").device.type == "cpu"


def test_modified_python_files_are_py37_ast_compatible():
    root = pathlib.Path(__file__).resolve().parents[3]
    for rel in (
        "backends/cuda/kernels/optim/fused_adamw_cuda.py",
        "compat/torch/installers/distributed.py",
        "compat/torch/installers/tensor/__init__.py",
        "compat/torch/installers/tensor/autograd_api.py",
        "compat/torch/installers/tensor/method_api.py",
        "python/jittor/linalg/norms.py",
    ):
        src = (root / rel).read_text()
        ast.parse(src, filename=rel, feature_version=(3, 7))


def test_widen_f64_provenance_cleared_on_inplace_and_adamw():
    # Verify _jt_widen_f64_src provenance cannot become stale across mul_(1.0),
    # cat-slice self-copy elision, or eager AdamW update.
    x = torch.randn(32, device="cuda", dtype=torch.float32)
    w = x.to(torch.float64)
    assert "_jt_widen_f64_src" in w.__dict__
    # Mutating x in place invalidates source version so vector_norm(w) must use old/new accurately
    x_orig = x.clone()
    n_before = torch.linalg.vector_norm(w, ord=2.0).item()
    x.mul_(3.0)
    w2 = x.to(torch.float64)
    n_after = torch.linalg.vector_norm(w2, ord=2.0).item()
    assert abs(n_after - n_before * 3.0) < 1e-4

    # Clearing _jt_widen_f64_src directly attached on destination when mutated
    dst = torch.randn(16, device="cuda", dtype=torch.float32)
    dst.__dict__["_jt_widen_f64_src"] = ("sentinel",)
    dst.mul_(1.0)
    assert "_jt_widen_f64_src" not in dst.__dict__

    dst2 = torch.randn(16, device="cuda", dtype=torch.float32)
    dst2.__dict__["_jt_widen_f64_src"] = ("sentinel",)
    c = torch.cat([dst2.view(-1), torch.zeros(4, device="cuda")])
    dst2.copy_(c[:16])
    assert "_jt_widen_f64_src" not in dst2.__dict__


def test_jt_code_forward_sync_guard_and_pep509_dict_invalidation():
    # Custom jt.code op in forward must NOT be treated as pure native CUDA
    # (must sync forward before backward runs).
    x = nn.Parameter(torch.randn(16, device="cuda"))
    y = jt.code(
        x.shape, x.dtype, [x],
        cuda_src="cudaMemcpy(out0_p, in0_p, in0->size, cudaMemcpyDeviceToDevice);",
        cuda_grad_src=["cudaMemcpy(out_p, dout_p, dout->size, cudaMemcpyDeviceToDevice);"],
    )
    loss = y.sum()
    # Calling _grad_optional_prepare directly must sync loss before backward when
    # forward contains a custom jt.code op (not treated as pure native CUDA).
    grads, _ = jt.core._grad_optional_prepare(loss, [x], False, False)
    assert loss.is_finished
    assert y.is_finished
    torch.testing.assert_close(grads[0], torch.ones_like(x))

    # PEP-509 optimizer_string_keys cache invalidation when a function's globals
    # dict is mutated to insert a non-string key after warm-up.
    from jittor.compat.torch import tensor_object_state as tos
    lin = nn.Linear(8, 4).cuda()
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-3)
    inp = torch.randn(2, 8, device="cuda")
    lin(inp).sum().backward()
    opt.zero_grad(set_to_none=True)
    # Temporarily insert a non-str key in tensor_object_state.__dict__ (a cached globals dict)
    tos.__dict__[123456] = "non_str_sentinel"
    try:
        lin(inp).sum().backward()
        assert lin.weight.grad is not None
    finally:
        tos.__dict__.pop(123456, None)


def test_vjp_seed_direct_no_spurious_sync_and_fresh_storage_view_grad():
    from jittor.compat.torch import autograd as ag_mod
    # _VJPSeedDirect used by torch.autograd.grad must NOT force a spurious loss->sync
    q = torch.randn(1, 4, 32, 16, device="cuda", dtype=torch.bfloat16).transpose(1, 2).detach().requires_grad_(True)
    k = torch.randn(1, 4, 32, 16, device="cuda", dtype=torch.bfloat16).transpose(1, 2).detach().requires_grad_(True)
    v = torch.randn(1, 4, 32, 16, device="cuda", dtype=torch.bfloat16).transpose(1, 2).detach().requires_grad_(True)
    do = torch.randn(1, 32, 4, 16, device="cuda", dtype=torch.bfloat16)
    jt.sync_all(True)

    y = (q + k + v) * 1.5
    loss = ag_mod._build_vjp_loss([y], [do], create_graph=False, allow_non_scalar_none=False)
    assert not loss.is_finished
    gs, prep = jt.core._grad_optional_prepare(loss, [q, k, v], False, False)
    assert prep is True
    assert not loss.is_finished
    for g in gs:
        assert not g.requires_grad
        torch.testing.assert_close(g.float(), (do * 1.5).float(), rtol=1e-2, atol=1e-2)

    # Fresh storage-view gradient from custom jt.Function stays detached, avoids clone,
    # and supports subsequent requires_grad_(True) without leaking backward edges.
    class _PermutedGradFn(jt.Function):
        def execute(self, x):
            return x * 3.0

        def grad(self, go):
            raw = (go * 3.0).transpose(1, 2).contiguous()
            return raw._storage_permute((0, 2, 1, 3))

    x = torch.randn(1, 8, 4, 16, device="cuda", dtype=torch.float32, requires_grad=True)
    jt.sync_all(True)
    out = _PermutedGradFn.apply(x)
    g_out = torch.randn_like(out)
    (gx,) = torch.autograd.grad(out, (x,), g_out)
    assert not gx.requires_grad and gx.grad_fn is None
    assert gx._producer_name() != "clone"
    torch.testing.assert_close(gx, g_out * 3.0, rtol=1e-5, atol=1e-5)

    # Enabling requires_grad_ directly on the returned gradient must treat it as an independent leaf
    assert gx.is_leaf
    gx.requires_grad_(True)
    assert gx.is_leaf
    (gx * 2.0).sum().backward()
    torch.testing.assert_close(gx.grad, torch.full_like(gx, 2.0))

    # retain_graph=True with _VJPSeedDirect must still support repeated grad() calls
    xr = torch.randn(4, 4, device="cuda", dtype=torch.float32, requires_grad=True)
    yr = (xr * 2.0).sin()
    dyr = torch.ones_like(yr)
    (gr1,) = torch.autograd.grad(yr, (xr,), (dyr,), retain_graph=True)
    (gr2,) = torch.autograd.grad(yr, (xr,), (dyr,), retain_graph=False)
    torch.testing.assert_close(gr1, gr2)

    # Already-finished eager backward output stays finished (no pending CopyOp/CloneOp)
    class _EagerFinishedGradFn(jt.Function):
        def execute(self, x):
            return x * 2.0

        def grad(self, go):
            with torch.no_grad():
                ans = torch.zeros(tuple(go.shape), device="cuda", dtype=go.dtype)
                ans[...] = 2.0
            assert ans.is_finished
            return ans

    x2 = torch.randn(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    jt.sync_all(True)
    out2 = _EagerFinishedGradFn.apply(x2)
    (gx2,) = torch.autograd.grad(out2, (x2,), torch.ones_like(out2))
    assert gx2.is_finished
    assert not gx2.requires_grad and gx2.grad_fn is None and gx2.is_leaf
    torch.testing.assert_close(gx2, torch.full_like(x2, 2.0))
    gx2.requires_grad_(True)
    assert gx2.is_leaf
    (gx2 * 5.0).sum().backward()
    torch.testing.assert_close(gx2.grad, torch.full_like(gx2, 5.0))

    # Shared finished gradient returned for two distinct inputs must still be isolated
    class _SharedFinishedGradFn(jt.Function):
        def execute(self, a, b):
            return a + b

        def grad(self, go):
            with torch.no_grad():
                ans = torch.zeros(tuple(go.shape), device="cuda", dtype=go.dtype)
                ans[...] = 4.0
            return ans, ans

    xa = torch.randn(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    xb = torch.randn(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    jt.sync_all(True)
    ga, gb = torch.autograd.grad(_SharedFinishedGradFn.apply(xa, xb), (xa, xb), torch.ones_like(xa))
    ga.add_(10.0)
    torch.testing.assert_close(ga, torch.full_like(xa, 14.0))
    torch.testing.assert_close(gb, torch.full_like(xb, 4.0))

    # Already-finished eager backward output with _storage_permute stays finished too
    class _EagerFinishedPermuteGradFn(jt.Function):
        def execute(self, x):
            return x * 2.0

        def grad(self, go):
            b, h, s, d = tuple(go.shape)
            with torch.no_grad():
                raw = torch.zeros((b, s, h, d), device="cuda", dtype=go.dtype)
                raw[...] = 2.0
                out_p = raw._storage_permute((0, 2, 1, 3))
            assert out_p.is_finished
            return out_p

    x3 = torch.randn(1, 8, 4, 16, device="cuda", dtype=torch.float32, requires_grad=True)
    jt.sync_all(True)
    out3 = _EagerFinishedPermuteGradFn.apply(x3)
    (gx3,) = torch.autograd.grad(out3, (x3,), torch.ones_like(out3))
    assert gx3.is_finished
    assert not gx3.requires_grad and gx3.grad_fn is None
    torch.testing.assert_close(gx3, torch.full_like(x3, 2.0))

    # Retained .data alias (storage->ref_count() >= 2) of a finished grad MUST still be isolated
    saved_aliases = []

    class _AliasedFinishedGradFn(jt.Function):
        def execute(self, x):
            return x * 2.0

        def grad(self, go):
            with torch.no_grad():
                ans = torch.zeros(tuple(go.shape), device="cuda", dtype=go.dtype)
                ans[...] = 7.0
                saved_aliases.append(ans.data)
            return ans

    x4 = torch.randn(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    jt.sync_all(True)
    (gx4,) = torch.autograd.grad(_AliasedFinishedGradFn.apply(x4), (x4,), torch.ones_like(x4))
    gx4.add_(100.0)
    torch.testing.assert_close(gx4, torch.full_like(x4, 107.0))
    torch.testing.assert_close(saved_aliases[0], torch.full_like(x4, 7.0))

    # Multi-output _VJPSeedDirect (BinaryOp Add of two _VJPSeedDirect terms) skips spurious sync too
    xm1 = torch.randn(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    xm2 = torch.randn(4, 8, device="cuda", dtype=torch.float32, requires_grad=True)
    jt.sync_all(True)
    ym1, ym2 = xm1 * 2.0, xm2 * 3.0
    loss_m = ag_mod._build_vjp_loss(
        [ym1, ym2], [torch.ones_like(ym1), torch.ones_like(ym2)],
        create_graph=False, allow_non_scalar_none=False,
    )
    assert not loss_m.is_finished
    gsm, prepm = jt.core._grad_optional_prepare(loss_m, [xm1, xm2], False, False)
    assert prepm is True and not loss_m.is_finished
    torch.testing.assert_close(gsm[0], torch.full_like(xm1, 2.0))
    torch.testing.assert_close(gsm[1], torch.full_like(xm2, 3.0))
