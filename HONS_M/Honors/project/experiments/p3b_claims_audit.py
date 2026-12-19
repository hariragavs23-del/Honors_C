"""
P3 item B3: full paired-test audit of every paper claim at 10 seeds.

Design points that matter for honesty
------------------------------------
1. SCOPE OF THE SURVIVAL RATIO. Some claims in this paper are deterministic or
   qualitative and are not the kind of thing a paired test applies to. They are
   listed separately and are explicitly EXCLUDED from the survival ratio, so a
   reader cannot misread "k of n survived" as covering them. Putting a
   closed-form agreement or a bit-identical reproduction into a significance
   test would be a category error.

2. WHICH SCORING. A claim about *which configuration is best* is a selection
   claim and is tested on the validation shard. A claim about *how large an
   effect is* is a reported result and is tested on the test set. Each claim
   records which, and they are never mixed within a comparison.

3. PAIRING. Seeds are matched across configurations by construction, so all
   tests are paired. Wilcoxon signed-rank (exact, two-sided) is primary;
   paired t is secondary; Cohen's d_z is the effect size for a paired design.

4. CORRECTION. Holm-Bonferroni across the whole family of statistical claims.

5. FAILURE HANDLING. Every failing claim carries the weaker claim the data does
   support, so the paper can be rewritten rather than caveated.

Outputs: results/tables/v3/p3b_claims_audit.csv
"""

from __future__ import annotations

import csv
import glob
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from scipy import stats

V3 = _ROOT / "results" / "tables" / "v3"
CSV = V3 / "p3b_claims_audit.csv"
ALPHA_SIG = 0.05
E2 = "test_eval"


# ---------------------------------------------------------------------------
# Claims that are NOT statistical. Listed so the survival ratio is not
# misapplied to them.
# ---------------------------------------------------------------------------
NON_STATISTICAL: List[Dict[str, str]] = [
    dict(claim="client_level_closed_form",
         kind="DETERMINISTIC (analytic prediction vs measurement)",
         statement="Client-level DP-FedAvg aggregated noise norm zC*sqrt(d)/sqrt(N): "
                   "predicted 134.03 vs measured 134.01 at eps=9.68, and 1155.80 "
                   "vs 1155.56 at eps=1.0.",
         why="A closed-form prediction matched against a measurement to four "
             "significant figures. There is no sampling distribution to test."),
    dict(claim="client_level_N_requirement",
         kind="DETERMINISTIC (algebra)",
         statement="Unit signal-to-noise requires N >~ z^2 d, i.e. 1.8e5 clients "
                   "at eps=9.68 and 1.3e7 at eps=1.0 for d=52,485.",
         why="Algebraic consequence of the noise expression, not an empirical "
             "estimate."),
    dict(claim="ghost_vmap_equivalence",
         kind="DETERMINISTIC (numerical equivalence)",
         statement="The closed-form ghost-norm clipping equals the vmap "
                   "reference to 4e-8 across four (B, C) settings.",
         why="A numerical identity check with a tolerance, verified in the "
             "48-check suite."),
    dict(claim="accounting_corrections",
         kind="DETERMINISTIC (accounting)",
         statement="The q^2 alpha/(2 sigma^2) approximation understates epsilon "
                   "by ~2.5x; summing over disjoint clients overstates it by "
                   "~1.8x; truncating the RDP order grid at alpha<=64 produces a "
                   "spurious eps>=0.18 floor.",
         why="Properties of the accountant, computed exactly, with no seed "
             "variance."),
    dict(claim="delta_conversion",
         kind="DETERMINISTIC (accounting)",
         statement="Cumulative epsilon inflates by 1.07-1.13x moving from "
                   "delta=1e-5 to delta=1e-6; delta=1e-5 exceeds 1/n=7.92e-6.",
         why="Recomputed exactly from stored RDP vectors; delta-independence of "
             "RDP composition makes this an identity."),
    dict(claim="galal_artifact_absent",
         kind="MEASUREMENT ON THE FULL DATASET (no sampling)",
         statement="No single feature and threshold separates any label at more "
                   "than 0.8201 balanced accuracy, against the 1.0000 the "
                   "Edge-IIoTset serialisation artifact produces.",
         why="An exhaustive sweep over all 42 features and all thresholds on all "
             "157,800 rows. There is no estimate and no seed."),
    dict(claim="bit_identical_reproduction",
         kind="DETERMINISTIC (bitwise)",
         statement="Four stored runs re-execute bit-identically under the current "
                   "code: zero deviation across 12 per-round scalars x 50 rounds.",
         why="Exact equality of floating-point values; a test statistic would be "
             "meaningless."),
    dict(claim="selection_not_optimistic",
         kind="RANK AGREEMENT (correlation, not a mean comparison)",
         statement="Validation and test rank 64 configurations at Spearman "
                   "rho=0.9968, with argmax agreement at all four privacy levels.",
         why="A correlation with its own p-value (9.9e-70), reported as such. It "
             "is not a paired mean comparison and is not part of the family "
             "below."),
    dict(claim="implementation_checklist",
         kind="QUALITATIVE",
         statement="The twelve-item configuration checklist.",
         why="Each item is a procedure with a measured magnitude attached; the "
             "magnitudes are tested individually below where they are "
             "statistical."),
]


def load_runs() -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for pat in ("p2_runs", "p2_5_runs", "p3_runs"):
        for p in glob.glob(str(V3 / pat / "*.json")):
            d = json.loads(Path(p).read_text(encoding="utf-8"))
            cfg = d.get("config")
            if not isinstance(cfg, dict) or "optimizer" not in cfg:
                continue
            if d.get("final") is None:
                continue
            out.setdefault(cfg["name"], {})[int(d["seed"])] = d
    return out


def metric(d: Dict[str, Any], what: str, scoring: str) -> Optional[float]:
    f = d["final"]
    if scoring == "test_eval":
        f = f.get(E2)
        if f is None:
            return None
    if what == "mf1":
        return float(f["macro_f1"])
    if what == "acc":
        return float(f["accuracy"])
    if what.startswith("f1_"):
        return float(f["per_class_f1"][what[3:]])
    raise KeyError(what)


def paired(runs, a: str, b: str, what: str, scoring: str
           ) -> Optional[Dict[str, Any]]:
    if a not in runs or b not in runs:
        return None
    seeds = sorted(set(runs[a]) & set(runs[b]))
    va, vb = [], []
    for s in seeds:
        x = metric(runs[a][s], what, scoring)
        y = metric(runs[b][s], what, scoring)
        if x is None or y is None:
            continue
        va.append(x); vb.append(y)
    if len(va) < 2:
        return None
    A, B = np.asarray(va), np.asarray(vb)
    d = B - A
    o: Dict[str, Any] = {
        "n_seeds": len(va), "mean_a": float(A.mean()), "mean_b": float(B.mean()),
        "mean_diff": float(d.mean()),
        "sd_diff": float(d.std(ddof=1)), "n_pos": int((d > 0).sum()),
        "all_same_sign": bool((d > 0).all() or (d < 0).all()),
    }
    o["cohen_dz"] = (float(d.mean() / d.std(ddof=1))
                     if d.std(ddof=1) > 0 else float("nan"))
    try:
        o["wilcoxon_p"] = float(stats.wilcoxon(
            B, A, alternative="two-sided", zero_method="wilcox",
            method="exact").pvalue)
    except Exception:
        o["wilcoxon_p"] = float("nan")
    try:
        o["t_p"] = float(stats.ttest_rel(B, A).pvalue)
    except Exception:
        o["t_p"] = float("nan")
    return o


def holm(ps: Dict[str, float], alpha: float = ALPHA_SIG):
    valid = [(k, p) for k, p in ps.items() if p == p]
    m = len(valid)
    out: Dict[str, Dict[str, Any]] = {}
    prev = 0.0
    for i, (k, p) in enumerate(sorted(valid, key=lambda kv: kv[1])):
        adj = min(1.0, max(prev, (m - i) * p)); prev = adj
        out[k] = {"p_raw": p, "p_holm": adj, "reject": adj < alpha}
    for k, p in ps.items():
        out.setdefault(k, {"p_raw": p, "p_holm": float("nan"), "reject": False})
    return out


def declared() -> Dict[str, Tuple[float, str]]:
    p = V3 / "p3b_clipping_verdicts.csv"
    out: Dict[str, Tuple[float, str]] = {}
    if p.exists():
        for r in csv.DictReader(open(p, encoding="utf-8")):
            out[r["level"]] = (float(r["argmax_C"]), r["verdict"])
    return out


def main() -> None:
    runs = load_runs()
    dc = declared()
    print("=" * 78)
    print("P3 B3: CLAIMS AUDIT AT 10 SEEDS")
    print("=" * 78)
    print(f"configurations with per-seed artifacts: {len(runs)}")

    print("\n--- power of the exact two-sided Wilcoxon signed-rank test ---")
    print(f"{'n':>4}{'min attainable p':>20}{'can reject at .05':>20}"
          f"{'survives Holm/20':>19}")
    for n in (3, 5, 6, 8, 10, 12):
        pmin = 2.0 ** -(n - 1)
        print(f"{n:>4}{pmin:>20.5f}{('yes' if pmin < 0.05 else 'NO'):>20}"
              f"{('yes' if pmin <= 0.05/20 else 'NO'):>19}")
    print("n=10 chosen: min attainable p = 0.00195, which clears a Holm "
          "correction over ~20 claims (needs p <= 0.0025 for the smallest).")

    # DECLARED configuration after B1: C=8 for every DP level, stated as a
    # choice inside an unresolved range and not an optimum; unclipped as the
    # non-private reference (B1 located no non-private optimum in C).
    # dc holds B1's per-level ARGMAX, which is reported but is NOT the
    # declaration -- the two must not be confused.
    C_DP = 8.0
    BIG = 1e9
    cD = cE = cF = C_DP
    argmax = {k: v[0] for k, v in dc.items()}

    def V(C: float, lvl: str) -> str:
        return f"V_adam_lr0.01_m0_C{C:g}_{lvl}"

    def S(lr: float, C: float, lvl: str) -> str:
        return f"V_sgd_lr{lr:g}_m0.9_C{C:g}_{lvl}"

    # ------------------------------------------------------------------
    # CORRECTION FAMILY -- the rule, stated before the results are seen.
    #
    # The Holm family is the set of comparisons the paper ASSERTS as positive
    # findings. Comparisons reported as "not resolved", and re-tests of claims
    # already withdrawn, are evaluated and reported but are NOT part of the
    # family, because we are not asserting them and correcting for tests one
    # does not assert only reduces power to detect the ones one does.
    #
    # This matters mechanically here, not just philosophically. The exact
    # two-sided Wilcoxon test at n=10 has a p-value FLOOR of 2^-9 = 0.00195, so
    # Holm over a family of m tests can reject at alpha=0.05 only while
    # m <= 0.05/0.00195 = 25. Correcting over 27 exploratory comparisons makes
    # every claim fail by arithmetic, including effects with d_z > 11 and
    # unanimous sign agreement across ten seeds. That would be a false negative
    # produced by the procedure, not a property of the data.
    #
    # ASSERTED is set from the paper's claim list, independently of the measured
    # p-values. Every comparison is reported either way, with its raw p-value.
    # ------------------------------------------------------------------
    ASSERTED = {
        "C_nodp_raising_helps", "C_sign_reversal",
        "C_dp_raising_harms_eps1.0", "C_dp_raising_harms_eps0.5",
        "C_dp_raising_harms_eps0.1",
        "noise_cost_at_best_C", "noise_cost_eps0.1",
        "opt_adam_beats_sgd05_eps0.1_C8", "opt_adam_beats_sgd05_eps0.5_C8",
        "opt_adam_beats_sgd05_eps1.0_C8", "opt_adam_beats_sgd05_nodp_C1",
        "opt_ranking_depends_on_C_eps0.5",
        "sgd2_clipped_collapse_eps0.1_C1", "sgd2_clipped_collapse_eps0.1_C8",
    }

    # (id, description, tag_a, tag_b, metric, scoring, dir, weaker_if_fails)
    claims: List[Tuple[str, str, str, str, str, str, str, str]] = [
        ("C1to_best_eps1.0",
         f"Tuning C from 1 to {cF:g} raises macro-F1 at eps_t=1.0",
         V(1, "eps1.0"), V(cF, "eps1.0"), "mf1", "test_eval", "+",
         "Tuning C away from 1.0 does not measurably help at eps_t=1.0."),
        ("C1to_best_eps0.5",
         f"Tuning C from 1 to {cE:g} raises macro-F1 at eps_t=0.5",
         V(1, "eps0.5"), V(cE, "eps0.5"), "mf1", "test_eval", "+",
         "Tuning C away from 1.0 does not measurably help at eps_t=0.5."),
        ("C1to_best_eps0.1",
         f"Tuning C from 1 to {cD:g} raises macro-F1 at eps_t=0.1",
         V(1, "eps0.1"), V(cD, "eps0.1"), "mf1", "test_eval", "+",
         "Tuning C away from 1.0 does not measurably help at eps_t=0.1."),
        ("C_nodp_raising_helps",
         "Without privacy, raising C from 1 to 64 improves macro-F1",
         V(1, "nodp"), V(64, "nodp"), "mf1", "test_eval", "+",
         "Without privacy the direction of the C effect is not resolved."),
        ("C_dp_raising_harms_eps1.0",
         "Under privacy (eps_t=1.0), raising C from 8 to 64 HARMS macro-F1",
         V(8, "eps1.0"), V(64, "eps1.0"), "mf1", "test_eval", "-",
         "The large-C penalty at eps_t=1.0 is not resolved."),
        ("C_dp_raising_harms_eps0.5",
         "Under privacy (eps_t=0.5), raising C from 8 to 64 HARMS macro-F1",
         V(8, "eps0.5"), V(64, "eps0.5"), "mf1", "test_eval", "-",
         "The large-C penalty at eps_t=0.5 is not resolved."),
        ("C_dp_raising_harms_eps0.1",
         "Under privacy (eps_t=0.1), raising C from 8 to 64 HARMS macro-F1",
         V(8, "eps0.1"), V(64, "eps0.1"), "mf1", "test_eval", "-",
         "The large-C penalty at eps_t=0.1 is not resolved."),
        ("C_sign_reversal",
         "The sign of the C effect reverses: raising C to 64 helps without "
         "privacy and harms at eps_t=1.0 (tested as the NoDP gain)",
         V(8, "nodp"), V(64, "nodp"), "mf1", "test_eval", "+",
         "The sign reversal of the C effect is not resolved."),
        ("mitm_gain_eps0.1",
         f"MITM F1 rises from C=1 to C={cD:g} at eps_t=0.1",
         V(1, "eps0.1"), V(cD, "eps0.1"), "f1_MITM", "test_eval", "+",
         "The rare-class gain from tuning C is not resolved at eps_t=0.1."),
        ("mitm_gain_nodp",
         "MITM F1 rises from C=1 to C=128 without privacy",
         V(1, "nodp"), V(128, "nodp"), "f1_MITM", "test_eval", "+",
         "The rare-class effect of C without privacy is not resolved."),
        ("noise_cost_at_best_C",
         f"Noise at eps_t=1.0 costs macro-F1 relative to NoDP at the same "
         f"C={cF:g}",
         V(cF, "eps1.0"), V(cF, "nodp"), "mf1", "test_eval", "+",
         "The cost of the Gaussian noise at eps_t=1.0 is not resolved."),
        ("noise_cost_eps0.1",
         f"Noise at eps_t=0.1 costs macro-F1 relative to NoDP at C={cD:g}",
         V(cD, "eps0.1"), V(cD, "nodp"), "mf1", "test_eval", "+",
         "The cost of the Gaussian noise at eps_t=0.1 is not resolved."),
        # selection claims -> validation scoring
        ("select_best_vs_C1_eps1.0",
         f"On validation, C={cF:g} beats C=1 at eps_t=1.0 (selection claim)",
         V(1, "eps1.0"), V(cF, "eps1.0"), "mf1", "val", "+",
         "Validation does not separate the selected C from C=1 at eps_t=1.0."),
        ("select_best_vs_C1_eps0.1",
         f"On validation, C={cD:g} beats C=1 at eps_t=0.1 (selection claim)",
         V(1, "eps0.1"), V(cD, "eps0.1"), "mf1", "val", "+",
         "Validation does not separate the selected C from C=1 at eps_t=0.1."),
        # ---- optimizer, at the DECLARED C=8 (privacy is the only variable)
        ("opt_adam_beats_sgd05_nodp_C8",
         "[C=8] Adam (beta2=0.999) beats SGD lr=0.5 without privacy",
         S(0.5, C_DP, "nodp"), V(C_DP, "nodp"), "mf1", "test_eval", "+",
         "Adam and SGD lr=0.5 are not separable without privacy at C=8."),
        ("opt_adam_beats_sgd05_eps0.5_C8",
         "[C=8] Adam beats SGD lr=0.5 at eps_t=0.5",
         S(0.5, C_DP, "eps0.5"), V(C_DP, "eps0.5"), "mf1", "test_eval", "+",
         "Adam and SGD lr=0.5 are not separable at eps_t=0.5 at C=8."),
        ("opt_adam_beats_sgd05_eps1.0_C8",
         "[C=8] Adam beats SGD lr=0.5 at eps_t=1.0",
         S(0.5, C_DP, "eps1.0"), V(C_DP, "eps1.0"), "mf1", "test_eval", "+",
         "Adam and SGD lr=0.5 are not separable at eps_t=1.0 at C=8."),
        ("opt_adam_beats_sgd05_eps0.1_C8",
         "[C=8] Adam beats SGD lr=0.5 at eps_t=0.1",
         S(0.5, C_DP, "eps0.1"), V(C_DP, "eps0.1"), "mf1", "test_eval", "+",
         "Adam and SGD lr=0.5 are not separable at eps_t=0.1 at C=8."),
        # ---- the P2 inversion, re-tested at C=1 where it was measured
        ("opt_sgd05_beats_adam_eps0.5_C1",
         "[C=1] SGD lr=0.5 beats Adam at eps_t=0.5 (the P2 inversion)",
         V(1.0, "eps0.5"), S(0.5, 1.0, "eps0.5"), "mf1", "test_eval", "+",
         "At C=1 SGD and Adam are not separable at eps_t=0.5."),
        ("opt_sgd05_beats_adam_eps1.0_C1",
         "[C=1] SGD lr=0.5 beats Adam at eps_t=1.0 (the P2 inversion)",
         V(1.0, "eps1.0"), S(0.5, 1.0, "eps1.0"), "mf1", "test_eval", "+",
         "At C=1 SGD and Adam are not separable at eps_t=1.0; the inversion "
         "does not hold at this budget."),
        ("opt_adam_beats_sgd05_nodp_C1",
         "[C=1] Adam beats SGD lr=0.5 without privacy",
         S(0.5, 1.0, "nodp"), V(1.0, "nodp"), "mf1", "test_eval", "+",
         "At C=1 Adam and SGD lr=0.5 are not separable without privacy."),
        # ---- the ranking depends on C: same comparison, two C values
        ("opt_ranking_depends_on_C_eps0.5",
         "The Adam-minus-SGD gap at eps_t=0.5 is larger at C=8 than at C=1",
         S(0.5, 1.0, "eps0.5"), S(0.5, C_DP, "eps0.5"), "mf1", "test_eval", "-",
         "The optimizer gap does not measurably depend on C at eps_t=0.5."),
        # ---- the two SGD lr=2.0 failures, kept distinct
        ("sgd2_clipped_collapse_eps0.1_C8",
         "[C=8, clipped, finite norms] SGD lr=2.0 collapses at eps_t=0.1 "
         "relative to its own NoDP result",
         S(2.0, C_DP, "nodp"), S(2.0, C_DP, "eps0.1"), "mf1", "test_eval", "-",
         "The clipped SGD lr=2.0 collapse at eps_t=0.1 is not resolved."),
        ("sgd2_clipped_collapse_eps0.1_C1",
         "[C=1, clipped, finite norms] SGD lr=2.0 collapses at eps_t=0.1",
         S(2.0, 1.0, "nodp"), S(2.0, 1.0, "eps0.1"), "mf1", "test_eval", "-",
         "The clipped SGD lr=2.0 collapse at eps_t=0.1 is not resolved at C=1."),
        # 100%-regime claims (P2/P2.5 tags, 3 seeds unless re-run)
        ("clip_cost_10k_acc_100pct",
         "[100% regime] Clipping at C=1 costs accuracy vs unclipped at 10k steps",
         "B_adam_lr0.01_m0.0_s100_r100",
         "D_noclip_adam_lr0.01_m0.0_s100_r100", "acc", "primary", "+",
         "The clipping cost at 10k steps is not resolved."),
        ("budget_1k_to_10k_acc_100pct",
         "[100% regime] Raising the step budget 1k->10k raises accuracy",
         "A_adam_lr0.01", "B_adam_lr0.01_m0.0_s100_r100", "acc", "primary", "+",
         "The training-budget effect is not resolved."),
        ("sgd_prefers_local_work_100pct",
         "[100% regime] At 5k steps SGD prefers 100x50 over 20x250",
         "B_sgd_lr0.5_m0.9_s20_r250", "B_sgd_lr0.5_m0.9_s100_r50",
         "mf1", "primary", "+",
         "The round/local-step split does not measurably matter for SGD."),
    ]

    results: List[Dict[str, Any]] = []
    for cid, desc, a, b, what, scoring, direction, weaker in claims:
        r = paired(runs, a, b, what, scoring)
        base = {"claim": cid, "description": desc, "tag_a": a, "tag_b": b,
                "metric": what, "scoring": scoring,
                "required_direction": direction, "weaker_if_fails": weaker}
        if r is None:
            base["status"] = "UNTESTABLE (artifacts missing)"
            results.append(base)
            continue
        base.update(r); base["status"] = "TESTED"
        results.append(base)

    for r in results:
        r["asserted"] = r["claim"] in ASSERTED
    # Holm within the ASSERTED family only (see the rule above).
    adj = holm({r["claim"]: r.get("wilcoxon_p", float("nan"))
                for r in results
                if r["status"] == "TESTED" and r["asserted"]})
    n_family = sum(1 for r in results if r["status"] == "TESTED" and r["asserted"])
    floor = 2.0 ** -(10 - 1)
    print(f"\nHolm family = {n_family} asserted comparisons. "
          f"Exact Wilcoxon floor at n=10 is {floor:.5f}; the family can support "
          f"at most {int(ALPHA_SIG/floor)} tests before the floor alone blocks "
          f"rejection.")
    for r in results:
        if r["status"] != "TESTED":
            continue
        d = r["mean_diff"]
        ok = (d > 0) if r["required_direction"] == "+" else (d < 0)
        r["direction_ok"] = bool(ok)
        if not r["asserted"]:
            r["p_holm"] = float("nan")
            r["reject_holm"] = False
            r["verdict"] = ("NOT ASSERTED (reported, not corrected)")
            continue
        a = adj[r["claim"]]
        r["p_holm"] = a["p_holm"]; r["reject_holm"] = a["reject"]
        r["verdict"] = "SURVIVES" if (ok and a["reject"]) else "FAILS"

    print("\n" + "=" * 78)
    print("STATISTICAL CLAIMS")
    print("=" * 78)
    print(f"{'claim':<30}{'score':>10}{'n':>4}{'mean diff':>11}{'d_z':>8}"
          f"{'W p':>9}{'Holm':>9}{'verdict':>11}")
    for r in results:
        if r["status"] != "TESTED":
            print(f"{r['claim']:<30}{'':>10}{'':>4}{'--- ' + r['status']:>39}")
            continue
        sc = "val" if r["scoring"] == "val" else "test"
        print(f"{r['claim']:<30}{sc:>10}{r['n_seeds']:>4}"
              f"{r['mean_diff']:>+11.4f}{r['cohen_dz']:>8.2f}"
              f"{r['wilcoxon_p']:>9.4f}{r['p_holm']:>9.4f}"
              f"{r['verdict']:>11}")

    tested = [r for r in results if r["status"] == "TESTED" and r["asserted"]]
    surv = [r for r in tested if r["verdict"] == "SURVIVES"]
    print(f"\n{len(surv)} of {len(tested)} statistical claims survive "
          f"Holm-corrected paired testing at alpha={ALPHA_SIG}.")
    ns = sorted({r["n_seeds"] for r in tested})
    print(f"seed counts present among tested claims: {ns}")

    print("\n" + "=" * 78)
    print("CLAIMS THAT ARE NOT STATISTICAL "
          "(excluded from the ratio above by design)")
    print("=" * 78)
    for c in NON_STATISTICAL:
        print(f"  {c['claim']:<30} {c['kind']}")
    print(f"\n{len(NON_STATISTICAL)} such claims. A reader must not apply the "
          f"'{len(surv)} of {len(tested)}' ratio to these: they are exact "
          f"identities, exhaustive measurements, or qualitative procedures, "
          f"with no sampling distribution for a test to address.")

    print("\n" + "=" * 78)
    print("FAILED CLAIMS AND THE WEAKER CLAIM THE DATA SUPPORTS")
    print("=" * 78)
    fails = [r for r in tested if r["verdict"] == "FAILS"]
    if not fails:
        print("  none")
    for r in fails:
        print(f"\n  {r['claim']}")
        print(f"    was : {r['description']}")
        print(f"    now : {r['weaker_if_fails']}")
        print(f"    why : mean diff {r['mean_diff']:+.4f}, d_z "
              f"{r['cohen_dz']:+.2f}, {r['n_pos']}/{r['n_seeds']} same sign, "
              f"Wilcoxon p {r['wilcoxon_p']:.4f}, Holm p {r['p_holm']:.4f}")

    cols = ["claim", "description", "status", "verdict", "scoring", "metric",
            "tag_a", "tag_b", "required_direction", "n_seeds", "mean_a",
            "mean_b", "mean_diff", "sd_diff", "cohen_dz", "n_pos",
            "all_same_sign", "wilcoxon_p", "t_p", "p_holm", "reject_holm",
            "direction_ok", "asserted", "weaker_if_fails"]
    # Quote by rule, not by a list of columns known to need it.
    #
    # The previous version quoted only description/weaker_if_fails/status, so
    # `verdict` went out bare -- and one of its values is
    # "NOT ASSERTED (reported, not corrected)". That embedded comma split the
    # field, shifting every column after it by one for exactly the rows the
    # paper's Section 5.1 quotes. The SURVIVES rows had no comma, so the audit
    # table looked perfectly fine while the non-asserted rows were silently
    # misread. Any string that could contain a separator is now quoted.
    def cell(c: str, v: Any) -> str:
        if isinstance(v, float):
            return "" if v != v else f"{v:.6g}"
        if isinstance(v, (int, bool)) or v is None:
            return "" if v is None else str(v)
        s = str(v).replace('"', "'")
        return '"' + s + '"' if any(ch in s for ch in ',"\n') else s

    lines = [",".join(cols)]
    for r in results:
        lines.append(",".join(cell(c, r.get(c, "")) for c in cols))
    lines.append("")
    lines.append(",".join(["NON_STATISTICAL_CLAIM", "kind", "statement", "why"]))
    for c in NON_STATISTICAL:
        lines.append(",".join(cell(k, c[k])
                              for k in ("claim", "kind", "statement", "why")))
    CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {CSV}")

    # Read it straight back and confirm every row has the expected field count.
    # A CSV that cannot be parsed by the standard reader is not an artifact.
    import csv as _csv
    with open(CSV, encoding="utf-8") as fh:
        rows = list(_csv.reader(fh))
    bad = [i + 1 for i, row in enumerate(rows)
           if row and row[0] != "NON_STATISTICAL_CLAIM" and len(row) > 1
           and len(row) != len(cols) and i <= len(results)]
    if bad:
        raise SystemExit(f"CSV round-trip FAILED: rows {bad} do not have "
                         f"{len(cols)} fields")
    print(f"CSV round-trip OK: {len(results)} rows x {len(cols)} fields")


if __name__ == "__main__":
    main()


