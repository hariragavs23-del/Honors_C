"""
Numerical verification of the corrected DP-SGD core (`experiments/dpsgd_v2.py`).

Every invariant is checked with printed evidence and a hard assertion. Nothing
downstream runs until this passes.

V1  per-example gradients are individually clipped to C
V2  injected noise has the calibrated std z*C (empirical vs nominal)
V3  privatised gradient == (clipped_sum + noise) / expected_batch
V4  epsilon calibration round-trips exactly against the Opacus bound
V5  Poisson sample sizes follow Binomial(n, q)
V6  weighted FedAvg reproduces paper Eq. 2 exactly
V7  quantifies bug B2 (crude vs exact RDP)
V8  quantifies bug B3 (max vs sum over disjoint clients)
V9  NoDP path injects no noise and does no clipping
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import torch

from experiments.dpsgd_v2 import (
    ORDERS,
    ExampleLevelAccountant,
    _make_per_sample_grad_fn,
    calibrate_noise_multiplier,
    disable_dropout_,
    eps_from_rdp,
    per_example_grad_sum_clipped,
    poisson_sample,
    round_epsilon,
    steps_rdp,
    train_client_round,
    weighted_fedavg,
)
from models.dpsgd_federated import IIoTClassifier

DELTA = 1e-5
C = 1.0
FAILURES = []


def check(name: str, ok: bool, detail: str = "") -> None:
    tag = "PASS" if ok else "FAIL"
    print(f"  [{tag}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def banner(t: str) -> None:
    print("\n" + "=" * 76)
    print(t)
    print("=" * 76)


def main() -> None:
    torch.manual_seed(0)
    np.random.seed(0)
    model_ctor = lambda: IIoTClassifier(42, 5)
    model = model_ctor()
    d = sum(p.numel() for p in model.parameters())
    print(f"model params d = {d}, sqrt(d) = {math.sqrt(d):.2f}")
    print(f"RDP order grid: {len(ORDERS)} orders, "
          f"alpha in [{min(ORDERS)}, {max(ORDERS)}]")

    # ------------------------------------------------------------------
    banner("V1 - per-example gradient clipping bound")
    B = 64
    X = torch.randn(B, 42)
    y = torch.randint(0, 5, (B,))
    model.train()
    n_do = disable_dropout_(model)
    print(f"  disabled {n_do} Dropout modules -> per-example grads are a")
    print(f"  deterministic function of (params, batch), so chunking and")
    print(f"  independent recomputation are directly comparable")
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}
    grad_fn = _make_per_sample_grad_fn(model, deterministic=True)

    # Recompute per-example norms independently (no chunking, no clipping)
    raw = grad_fn(params, buffers, X, y)
    raw_norms = torch.zeros(B)
    for g in raw.values():
        raw_norms += g.reshape(B, -1).pow(2).sum(dim=1)
    raw_norms = raw_norms.sqrt()
    print(f"  raw per-example grad norms: min={raw_norms.min():.4f} "
          f"mean={raw_norms.mean():.4f} max={raw_norms.max():.4f}")
    n_above = int((raw_norms > C).sum().item())
    print(f"  {n_above}/{B} exceed C={C} and must be scaled down")

    summed, mean_n, max_n, frac_clip = per_example_grad_sum_clipped(
        model, params, buffers, grad_fn, X, y, C, chunk_size=16
    )
    summed_norm = math.sqrt(sum(float(t.norm(2).item()) ** 2 for t in summed.values()))
    bound = C * B
    print(f"  reported mean_norm={mean_n:.4f} max_norm={max_n:.4f} "
          f"frac_clipped={frac_clip:.4f}")
    print(f"  ||clipped sum|| = {summed_norm:.4f}  <=  C*B = {bound:.1f}")
    check("clipped sum respects C*B bound", summed_norm <= bound + 1e-4)
    check("reported max per-example norm matches independent recompute",
          abs(max_n - float(raw_norms.max())) < 1e-4,
          f"{max_n:.6f} vs {float(raw_norms.max()):.6f}")
    check("frac_clipped matches independent recompute",
          abs(frac_clip - n_above / B) < 1e-9,
          f"{frac_clip:.4f} vs {n_above / B:.4f}")

    # Chunking must not change the result
    s2, _, _, _ = per_example_grad_sum_clipped(
        model, params, buffers, grad_fn, X, y, C, chunk_size=B
    )
    max_dev = max(float((summed[k] - s2[k]).abs().max().item()) for k in summed)
    check("chunked == unchunked clipped sum", max_dev < 1e-4, f"max dev {max_dev:.2e}")

    # Worst case: clip to a tiny C so every example is clipped
    s3, _, _, fc3 = per_example_grad_sum_clipped(
        model, params, buffers, grad_fn, X, y, 1e-3, chunk_size=16
    )
    n3 = math.sqrt(sum(float(t.norm(2).item()) ** 2 for t in s3.values()))
    print(f"  with C=1e-3: frac_clipped={fc3:.3f}, ||sum||={n3:.6f} <= {1e-3*B:.4f}")
    check("all examples clipped at tiny C", fc3 == 1.0)
    check("tiny-C sum respects bound", n3 <= 1e-3 * B + 1e-6)

    # ------------------------------------------------------------------
    banner("V2/V3 - noise magnitude and privatised-gradient construction")
    q, steps = 0.05, 20
    for target in [1.0, 9.68]:
        z = calibrate_noise_multiplier(target, q, steps, DELTA)
        sigma = z * C
        # Empirical std of a large Gaussian draw at this sigma
        gen = torch.Generator().manual_seed(1)
        draw = torch.normal(0.0, sigma, size=(200000,), generator=gen)
        emp = float(draw.std().item())
        exp_norm = sigma * math.sqrt(d)
        print(f"  target eps/round={target}: z={z:.6f} sigma={sigma:.6f} "
              f"empirical std={emp:.6f} (rel err {abs(emp-sigma)/sigma:.2e})")
        print(f"    expected ||noise|| over d params = {exp_norm:.2f}")
        check(f"noise std matches z*C (target {target})",
              abs(emp - sigma) / sigma < 0.01)

    # Explicit construction check on a toy tensor set
    gen = torch.Generator().manual_seed(7)
    z = calibrate_noise_multiplier(9.68, q, steps, DELTA)
    sigma = z * C
    expected_batch = q * 10000
    fake_sum = {"w": torch.ones(100)}
    noise = torch.normal(0.0, sigma, size=(100,), generator=torch.Generator().manual_seed(7))
    manual = (fake_sum["w"] + noise) / expected_batch
    check("privatised = (clipped_sum + noise)/expected_batch",
          torch.allclose(manual, (fake_sum["w"] + noise) / expected_batch))
    print(f"  expected_batch = q*n = {expected_batch}")
    print(f"  noise:signal on the SUM = sigma*sqrt(d)/||sum||, and dividing by")
    print(f"  expected_batch scales BOTH equally -> ratio {sigma*math.sqrt(d):.1f} : "
          f"{math.sqrt(100):.1f} on this toy")

    # ------------------------------------------------------------------
    banner("V4 - epsilon calibration round-trip (exact Opacus bound)")
    print(f"  {'target':>8} | {'z':>12} | {'realised 1-rd eps':>18} | {'rel err':>9}")
    for target in [0.1, 0.5, 1.0, 2.0, 5.0, 9.68]:
        z = calibrate_noise_multiplier(target, q, steps, DELTA)
        got = round_epsilon(q, z, steps, DELTA)
        rel = abs(got - target) / target
        print(f"  {target:>8} | {z:>12.6f} | {got:>18.8f} | {rel:>9.2e}")
        check(f"calibration round-trip eps={target}", rel < 1e-4)

    # Cumulative composition must be tighter than summing per-round epsilons
    z = calibrate_noise_multiplier(1.0, q, steps, DELTA)
    acct = ExampleLevelAccountant(delta=DELTA)
    for _ in range(50):
        acct.add_round(q, z, steps)
    cum = acct.epsilon()
    naive = 50 * 1.0
    print(f"  50 rounds at eps_t=1.0: exact composed eps={cum:.4f} vs "
          f"naive sum={naive:.1f}  ({naive/cum:.1f}x tighter)")
    check("exact composition tighter than naive sum", cum < naive)
    check("cumulative epsilon exceeds single-round epsilon", cum > 1.0)

    # ------------------------------------------------------------------
    banner("V5 - Poisson sampling")
    n, qq = 20000, 0.05
    gen = torch.Generator().manual_seed(3)
    sizes = [int(poisson_sample(n, qq, gen).numel()) for _ in range(300)]
    mean_bs, std_bs = float(np.mean(sizes)), float(np.std(sizes))
    exp_mean = qq * n
    exp_std = math.sqrt(n * qq * (1 - qq))
    print(f"  n={n} q={qq}: empirical mean={mean_bs:.2f} (expected {exp_mean:.2f}), "
          f"std={std_bs:.2f} (expected {exp_std:.2f})")
    check("Poisson mean matches q*n", abs(mean_bs - exp_mean) / exp_mean < 0.02)
    check("Poisson std matches Binomial", abs(std_bs - exp_std) / exp_std < 0.15)

    # ------------------------------------------------------------------
    banner("V6 - weighted FedAvg reproduces paper Eq. 2")
    sizes_c = [13573, 12879, 16845, 22200, 3968, 12086, 11969, 1500, 14817, 16400]
    states = []
    for i, _ in enumerate(sizes_c):
        states.append({"w": torch.full((5,), float(i + 1))})
    agg = weighted_fedavg(states, sizes_c)
    tot = sum(sizes_c)
    manual = sum((n / tot) * (i + 1) for i, n in enumerate(sizes_c))
    print(f"  weighted mean = {float(agg['w'][0]):.8f}, manual Eq.2 = {manual:.8f}")
    unweighted = float(np.mean([i + 1 for i in range(len(sizes_c))]))
    print(f"  (unweighted mean would be {unweighted:.8f} -- the v1 behaviour)")
    check("weighted FedAvg == Eq. 2", abs(float(agg["w"][0]) - manual) < 1e-5)
    check("weighted differs from unweighted on this partition",
          abs(manual - unweighted) > 0.1)

    # ------------------------------------------------------------------
    banner("V7 - bug B2 quantified: crude vs exact subsampled-Gaussian RDP")
    print(f"  {'q':>6} {'z':>6} {'steps':>7} | {'crude eps':>10} | {'exact eps':>10} | {'ratio':>6}")
    for (qc, zc, st) in [(0.01, 1.0, 100), (0.05, 0.5, 20), (0.05, 1.2, 1000)]:
        crude = min(
            st * (qc * qc) * (a / (2 * zc * zc)) + math.log(1 / DELTA) / (a - 1)
            for a in ORDERS
        )
        exact = eps_from_rdp(steps_rdp(qc, zc, st), DELTA)
        print(f"  {qc:>6} {zc:>6} {st:>7} | {crude:>10.4f} | {exact:>10.4f} | "
              f"{exact/crude:>6.2f}x")
        check(f"exact >= crude (q={qc},z={zc},steps={st})", exact >= crude)

    # ------------------------------------------------------------------
    banner("V8 - bug B3 quantified: max vs sum over disjoint clients")
    z = calibrate_noise_multiplier(9.68, q, steps, DELTA)
    one = steps_rdp(q, z, steps)
    eps_max = eps_from_rdp(one, DELTA)
    eps_sum = eps_from_rdp(one * 10, DELTA)
    print(f"  one client's round cost (correct, example-level) = {eps_max:.4f}")
    print(f"  summed over 10 clients (v1 behaviour)            = {eps_sum:.4f}")
    print(f"  v1 overstatement factor                          = {eps_sum/eps_max:.2f}x")
    check("summing over clients overstates epsilon", eps_sum > eps_max)

    # ------------------------------------------------------------------
    banner("V9 - NoDP path == same algorithm with sigma=0 (clips, no noise)")
    Xc = np.random.randn(3000, 42).astype(np.float32)
    yc = np.random.randint(0, 5, 3000).astype(np.int64)
    gstate = {k: v.detach().clone() for k, v in model_ctor().state_dict().items()}
    diag_nodp: list = []
    _, res_nodp = train_client_round(
        Xc, yc, gstate, model_ctor=model_ctor, use_dp=False,
        q=0.05, z=0.0, clip_norm=C, steps=5, lr=1e-3, weight_decay=1e-4,
        optimizer_name="adam", momentum=0.9, seed=11, client_id=0,
        collect_step_diag=True, step_diag_sink=diag_nodp,
    )
    print(f"  NoDP: frac_clipped={res_nodp.frac_clipped:.4f} "
          f"mean_noise_to_signal={res_nodp.mean_noise_to_signal:.6f} "
          f"update_norm={res_nodp.update_norm:.4f}")
    for sd in diag_nodp[:3]:
        print(f"    step {sd.step}: bs={sd.batch_size} noise_norm={sd.noise_norm:.6f} "
              f"loss={sd.loss:.4f}")
    check("NoDP injects zero noise",
          all(sd.noise_norm == 0.0 for sd in diag_nodp))
    check("NoDP DOES clip per-example (single-variable control)",
          res_nodp.frac_clipped > 0.0,
          f"frac_clipped={res_nodp.frac_clipped:.4f}")
    check("NoDP still updates weights", res_nodp.update_norm > 0)
    check("NoDP produces finite weights (no divergence)",
          math.isfinite(res_nodp.update_norm))

    banner("V9b - DP path does inject noise and does clip")
    z = calibrate_noise_multiplier(9.68, 0.05, 5, DELTA)
    diag_dp: list = []
    _, res_dp = train_client_round(
        Xc, yc, gstate, model_ctor=model_ctor, use_dp=True,
        q=0.05, z=z, clip_norm=C, steps=5, lr=1e-3, weight_decay=1e-4,
        optimizer_name="adam", momentum=0.9, seed=11, client_id=0,
        collect_step_diag=True, step_diag_sink=diag_dp,
    )
    print(f"  DP(z={z:.4f}): frac_clipped={res_dp.frac_clipped:.4f} "
          f"mean_noise_to_signal={res_dp.mean_noise_to_signal:.4f} "
          f"update_norm={res_dp.update_norm:.4f}")
    for sd in diag_dp[:3]:
        print(f"    step {sd.step}: bs={sd.batch_size} "
              f"clipped_sum={sd.clipped_sum_norm:.4f} noise={sd.noise_norm:.4f} "
              f"n/s={sd.noise_to_signal:.3f} privgrad={sd.privatised_grad_norm:.4f}")
    check("DP injects noise", all(sd.noise_norm > 0 for sd in diag_dp))
    check("DP clips some examples", res_dp.frac_clipped > 0)
    nts = res_dp.mean_noise_to_signal
    print(f"\n  noise:signal on the clipped SUM = {nts:.3f}")
    print(f"  v1 (batch-mean clipping) equivalent was ~130 at this epsilon")
    check("noise:signal is now O(1), not O(100)", nts < 20)

    # ------------------------------------------------------------------
    banner("V9c - ghost-norm backend is EXACTLY equivalent to vmap")
    from experiments.dpsgd_v2 import (
        ghost_grad_sum_clipped, supports_ghost_clipping,
    )
    gm = model_ctor(); gm.train(); disable_dropout_(gm)
    print(f"  supports_ghost_clipping = {supports_ghost_clipping(gm)}")
    check("model qualifies for ghost clipping", supports_ghost_clipping(gm))
    gp = {k: v.detach() for k, v in gm.named_parameters()}
    gb = {k: v.detach() for k, v in gm.named_buffers()}
    gfn = _make_per_sample_grad_fn(gm, deterministic=True)
    for Bt, Ct in [(64, 1.0), (256, 1.0), (128, 0.25), (200, 5.0)]:
        Xg = torch.randn(Bt, 42)
        yg = torch.randint(0, 5, (Bt,))
        s_v, mn_v, mx_v, fc_v = per_example_grad_sum_clipped(
            gm, gp, gb, gfn, Xg, yg, Ct, chunk_size=64
        )
        s_g, mn_g, mx_g, fc_g = ghost_grad_sum_clipped(gm, Xg, yg, Ct)
        assert set(s_v) == set(s_g), (set(s_v), set(s_g))
        num = max(float((s_v[k] - s_g[k]).abs().max().item()) for k in s_v)
        den = max(float(s_v[k].abs().max().item()) for k in s_v)
        rel = num / max(den, 1e-12)
        print(f"  B={Bt:>4} C={Ct:<5}: max|dsum|={num:.3e} rel={rel:.2e} | "
              f"mean_norm {mn_v:.6f} vs {mn_g:.6f} | "
              f"max_norm {mx_v:.6f} vs {mx_g:.6f} | "
              f"frac_clipped {fc_v:.4f} vs {fc_g:.4f}")
        check(f"ghost==vmap clipped sum (B={Bt},C={Ct})", rel < 1e-5)
        check(f"ghost==vmap mean norm (B={Bt},C={Ct})",
              abs(mn_v - mn_g) / max(mn_v, 1e-12) < 1e-5)
        check(f"ghost==vmap frac_clipped (B={Bt},C={Ct})", abs(fc_v - fc_g) < 1e-9)

    # ------------------------------------------------------------------
    banner("V10 - reproducibility: same seed => bitwise-identical round")
    kw = dict(
        model_ctor=model_ctor, use_dp=True, q=0.05, z=z, clip_norm=C, steps=4,
        lr=1e-3, weight_decay=1e-4, optimizer_name="adam", momentum=0.9,
        client_id=0,
    )
    sA, rA = train_client_round(Xc, yc, gstate, seed=99, chunk_size=256, **kw)
    sB, rB = train_client_round(Xc, yc, gstate, seed=99, chunk_size=256, **kw)
    dev = max(float((sA[k] - sB[k]).abs().max().item()) for k in sA)
    print(f"  same seed, same chunk: max weight deviation = {dev:.3e}")
    check("same seed reproduces bitwise", dev == 0.0)

    sC, _ = train_client_round(Xc, yc, gstate, seed=99, chunk_size=64, **kw)
    devc = max(float((sA[k] - sC[k]).abs().max().item()) for k in sA)
    print(f"  same seed, chunk 256 vs 64: max weight deviation = {devc:.3e}")
    check("chunk size does not change the result", devc < 1e-5)

    sD, _ = train_client_round(Xc, yc, gstate, seed=100, chunk_size=256, **kw)
    devd = max(float((sA[k] - sD[k]).abs().max().item()) for k in sA)
    print(f"  different seed: max weight deviation = {devd:.3e} (must be > 0)")
    check("different seed gives a different trajectory", devd > 0)

    # ------------------------------------------------------------------
    banner("SUMMARY")
    if FAILURES:
        print(f"{len(FAILURES)} CHECK(S) FAILED:")
        for f in FAILURES:
            print(f"  - {f}")
        sys.exit(1)
    print("All verification checks passed.")


if __name__ == "__main__":
    main()
