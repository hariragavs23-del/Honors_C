"""
P2.5 item A1: the distribution of per-example gradient norms.

Why this run exists
-------------------
The clipping norm C has been fixed at 1.0 in every version of this project and
has never been sited against the actual gradient-norm distribution. P2 reported
a *mean* per-example norm of 7.95 at C=1.0 with 24.7% of gradients clipped,
which suggests severe over-clipping. But a mean is the wrong statistic for
siting a clipping threshold: the distribution is right-skewed (a few very large
gradients pull the mean far above the bulk), and standard DP-SGD practice sites
C near the MEDIAN. A mean of 7.95 with 24.7% clipped already tells us the median
must be below C, since fewer than half of examples are being clipped.

Gradient norms also shrink as training converges, so a single number for the
whole run is misleading. This script therefore reports the full distribution
(min, p1..p99, max, mean, std) separately at rounds 1, 5, 10, 25, 40 and 50,
together with the fraction that would be clipped at each candidate C in
{0.25, 0.5, 1, 2, 4, 8, 16, 32}.

Three trajectories are measured, because the distribution depends on where in
weight space the run has got to, and that in turn depends on the clipping:
  G_C1.0_nodp    C=1.0, NoDP        -- the trajectory the current setting takes
  G_unclip_nodp  C=1e9, NoDP        -- effectively unclipped (factor is always
                                       clamped to 1, so this is the ordinary
                                       summed gradient) but measured through the
                                       identical instrumented code path
  G_C1.0_eps1.0  C=1.0, eps_t=1.0   -- with noise, since noise moves the model
                                       into a different region of weight space

Instrumentation is read-only: `norm_sink` records the exact unclipped
per-example norms that the ghost-clipping path already computes. It does not
alter the returned gradients. verify_dpsgd_v2.py still reproduces bitwise.

Configuration is the P2-selected one: Adam lr=0.01, 20 local steps/round x 50
rounds, q=0.05, 10 clients, Dirichlet alpha=0.5 seed 42, 3 seeds.

Outputs: results/tables/v3/p2_5_gradient_norm_distribution.csv
         results/tables/v3/p2_5_grad_norms_raw.json
"""

from __future__ import annotations

import json
import logging
import statistics as st
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from data.class_utils import load_class_names
from experiments.fed_runner_v2 import (
    RunConfig, dirichlet_partition, load_global_test, load_training_pool,
    run_federated, save_json,
)

SEEDS = [42, 123, 456]
PARTITION_SEED, ALPHA, N_CLIENTS = 42, 0.5, 10
Q, DELTA = 0.05, 1e-5
STEPS, ROUNDS = 20, 50
LR, OPT = 0.01, "adam"
CAPTURE_ROUNDS = (1, 5, 10, 25, 40, 50)
BIG_C = 1e9          # factor = clamp(C/norm, max=1) == 1 -> no clipping at all

V3 = _ROOT / "results" / "tables" / "v3"
RUNS = V3 / "p2_5_runs"
V3.mkdir(parents=True, exist_ok=True)
RUNS.mkdir(parents=True, exist_ok=True)
LOG_PATH = V3 / "p2_5_grad_norms.log"
CSV_PATH = V3 / "p2_5_gradient_norm_distribution.csv"
RAW_PATH = V3 / "p2_5_grad_norms_raw.json"

PCTS = ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]
CAND_C = ["C0.25", "C0.5", "C1.0", "C2.0", "C4.0", "C8.0", "C16.0", "C32.0"]


class _Tee:
    def __init__(self, *s): self.s = s
    def write(self, d):
        for x in self.s: x.write(d); x.flush()
    def flush(self):
        for x in self.s: x.flush()


_f = open(LOG_PATH, "a", encoding="utf-8")
_so, _se = sys.stdout, sys.stderr
sys.stdout = _Tee(_so, _f); sys.stderr = _Tee(_se, _f)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("p2_5a1")


def do_run(tag: str, seed: int, *, clip_norm: float, use_dp: bool,
           eps: Optional[float], splits, Xt, yt, cn) -> Dict[str, Any]:
    p = RUNS / f"{tag.replace('.', 'p')}_seed{seed}.json"
    if p.exists():
        log.info("[resume] %s", p.name)
        return json.loads(p.read_text(encoding="utf-8"))
    cfg = RunConfig(
        name=tag, use_dp=use_dp, epsilon_t=eps, q=Q, local_epochs=STEPS * Q,
        clip_norm=clip_norm, delta=DELTA, optimizer=OPT, lr=LR, momentum=0.0,
        weight_decay=1e-4, n_rounds=ROUNDS, clip_enabled=True,
    )
    r = run_federated(seed=seed, cfg=cfg, client_splits=splits, X_test=Xt,
                      y_test=yt, class_names=cn, log=log, progress_every=25,
                      capture_norm_rounds=CAPTURE_ROUNDS)
    r["tag"] = tag
    save_json(r, p)
    fin = r["final"]
    log.info("[done] %s seed=%d acc=%.4f mF1=%.4f %.0fs", tag, seed,
             fin["accuracy"], fin["macro_f1"], r["wallclock_seconds"])
    return r


def main() -> None:
    print("\n" + "=" * 78)
    print("P2.5 A1: PER-EXAMPLE GRADIENT NORM DISTRIBUTION")
    print("=" * 78)
    print(f"config: {OPT} lr={LR}, {STEPS} steps/round x {ROUNDS} rounds, "
          f"q={Q}, seeds={SEEDS}")
    print(f"capture rounds: {CAPTURE_ROUNDS}")

    X, y = load_training_pool(N_CLIENTS)
    Xt, yt = load_global_test()
    splits, meta = dirichlet_partition(X, y, N_CLIENTS, ALPHA, PARTITION_SEED)
    cn = load_class_names()

    specs = [
        ("G_C1.0_nodp", 1.0, False, None),
        ("G_unclip_nodp", BIG_C, False, None),
        ("G_C1.0_eps1.0", 1.0, True, 1.0),
    ]

    raw: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    for tag, C, dp, eps in specs:
        runs = [do_run(tag, sd, clip_norm=C, use_dp=dp, eps=eps,
                       splits=splits, Xt=Xt, yt=yt, cn=cn) for sd in SEEDS]
        raw[tag] = {str(r["seed"]): r["grad_norm_stats"] for r in runs}
        for rnd in CAPTURE_ROUNDS:
            gs = [r["grad_norm_stats"][str(rnd)] for r in runs
                  if str(rnd) in r["grad_norm_stats"]]
            if not gs:
                gs = [r["grad_norm_stats"][rnd] for r in runs
                      if rnd in r["grad_norm_stats"]]
            if not gs:
                continue
            row = {
                "config": tag, "clip_norm_used": C, "use_dp": dp,
                "epsilon_t": "" if eps is None else eps, "round": rnd,
                "n_examples": int(st.mean([g["n_examples"] for g in gs])),
                "mean": st.mean([g["mean"] for g in gs]),
                "std": st.mean([g["std"] for g in gs]),
                "min": st.mean([g["min"] for g in gs]),
                "max": st.mean([g["max"] for g in gs]),
            }
            for k in PCTS:
                row[k] = st.mean([g["percentiles"][k] for g in gs])
            for k in CAND_C:
                row[f"frac_above_{k}"] = st.mean([g["frac_above"][k] for g in gs])
            rows.append(row)

    cols = list(rows[0].keys())
    out = [",".join(cols)]
    for r in rows:
        out.append(",".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c])
                            for c in cols))
    CSV_PATH.write_text("\n".join(out) + "\n", encoding="utf-8")
    save_json({"seeds": SEEDS, "capture_rounds": list(CAPTURE_ROUNDS),
               "config": {"optimizer": OPT, "lr": LR, "steps": STEPS,
                          "rounds": ROUNDS, "q": Q},
               "rows": rows, "raw": raw}, RAW_PATH)

    for tag, _, _, _ in specs:
        print(f"\n--- {tag} : per-example gradient norm distribution ---")
        print(f"{'round':>6}{'median':>10}{'mean':>10}{'p90':>10}{'p99':>10}"
              f"{'max':>12}{'%>C=1':>8}{'%>C=4':>8}{'%>C=8':>8}")
        for r in [x for x in rows if x["config"] == tag]:
            print(f"{r['round']:>6}{r['p50']:>10.4f}{r['mean']:>10.4f}"
                  f"{r['p90']:>10.4f}{r['p99']:>10.4f}{r['max']:>12.1f}"
                  f"{100*r['frac_above_C1.0']:>7.1f}%"
                  f"{100*r['frac_above_C4.0']:>7.1f}%"
                  f"{100*r['frac_above_C8.0']:>7.1f}%")

    print("\n" + "=" * 78)
    print("READING")
    print("=" * 78)
    base = [x for x in rows if x["config"] == "G_C1.0_nodp"]
    late = base[-1]
    print(f"At C=1.0 (NoDP), final captured round {late['round']}: "
          f"median={late['p50']:.4f}, mean={late['mean']:.4f}, "
          f"p90={late['p90']:.4f}, p99={late['p99']:.4f}, max={late['max']:.1f}")
    print(f"  -> the mean sits at the {'':s}"
          f"{100*(1-late['frac_above_C1.0']):.1f}th percentile region only "
          f"because the tail is heavy; "
          f"{100*late['frac_above_C1.0']:.1f}% of examples exceed C=1.0")
    print(f"  -> C sited at the median would be ~{late['p50']:.2f}; "
          f"at p90 ~{late['p90']:.2f}")
    print(f"\nwrote {CSV_PATH}")
    print(f"wrote {RAW_PATH}")


if __name__ == "__main__":
    code = 0
    try:
        main()
    except BaseException:
        import traceback; traceback.print_exc(); code = 1
    finally:
        try:
            sys.stdout, sys.stderr = _so, _se
            _f.flush(); _f.close()
        except Exception:
            pass
        sys.exit(code)
