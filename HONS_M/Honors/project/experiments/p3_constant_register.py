"""
P3 item 0: the constant register.

Every fixed numeric or categorical constant in the pipeline, each marked
DECIDED (swept or justified by evidence in this project, with the artifact
named), INHERITED (carried from an earlier version, never questioned), or
EXTERNAL (fixed by the dataset, the venue, or a standard convention).

The motivation is not any one value. It is that no artifact in this project
distinguished a value that was decided from a value that was inherited, and
twice now an inherited value has turned out to be consequential (C=1.0, and 3
seeds). This register is the missing artifact.

One entry -- delta -- admits a free analytic check rather than a sweep, because
epsilon at a different delta can be recomputed from the stored RDP vector
without retraining anything. That check is performed here and its result is
reported in the register rather than left as "cheap to check". It is not a new
hyperparameter axis: no model is trained.

Outputs: results/tables/v3/p3_constant_register.csv
         results/tables/v3/p3_constant_register.md
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from experiments.dpsgd_v2 import (
    ORDERS, ExampleLevelAccountant, calibrate_noise_multiplier, eps_from_rdp,
)

V3 = _ROOT / "results" / "tables" / "v3"
CSV = V3 / "p3_constant_register.csv"

# Repository rule: machine-readable artifacts (.csv/.json) stay under results/,
# where the analysis code reads them; human-readable reports (.md) live under
# docs/, where a reader looks. The CSV therefore stays put and the report moves.
AUDITS = _ROOT / "docs" / "audits"
AUDITS.mkdir(parents=True, exist_ok=True)
MD = AUDITS / "p3_constant_register.md"

Q, STEPS, ROUNDS = 0.05, 20, 50
N_TRAIN = 126237


def delta_check() -> Dict[str, Any]:
    """Recompute epsilon at several delta from the SAME composed RDP vector.

    No training. RDP composition is delta-independent; only the final
    RDP -> (eps, delta) conversion uses delta, so this is exact.
    """
    out: Dict[str, Any] = {"one_over_n": 1.0 / N_TRAIN, "rows": []}
    for eps_t in (0.1, 0.5, 1.0):
        z = calibrate_noise_multiplier(eps_t, Q, STEPS, 1e-5)
        acct = ExampleLevelAccountant(delta=1e-5)
        for _ in range(ROUNDS):
            acct.add_round(Q, z, STEPS)
        rdp = np.asarray(acct.rdp_vector(), dtype=np.float64)
        row = {"eps_t": eps_t, "z": z}
        for d in (1e-5, 1.0 / N_TRAIN, 1e-6, 1e-7):
            row[f"eps_at_delta_{d:.2e}"] = float(eps_from_rdp(rdp, d))
        out["rows"].append(row)
    return out


# ---------------------------------------------------------------------------
# The register. Columns:
#   constant, value, where, status, basis_or_risk, cost_to_check
# ---------------------------------------------------------------------------
REG: List[Dict[str, str]] = [
    # ---------------- DECIDED
    dict(constant="Clipping norm C", value="unresolved in [2,8]; was 1.0, then 8.0",
         where="RunConfig.clip_norm", status="DECIDED",
         basis="Swept P2.5 (C in 0.5..32, 3 seeds) and P3 A2 (extended to 128, "
               "validation-scored). P3 A3 found C=4 and C=8 not separable and "
               "no non-private optimum. Item B resolves it at 10 seeds.",
         cost="in progress (item B)"),
    dict(constant="Optimizer / learning rate", value="Adam, lr=1e-2, momentum 0",
         where="RunConfig.optimizer, .lr", status="DECIDED",
         basis="Swept P2 stage A (8 configs), grids closed in P2b/P2c "
               "(Adam 1e-3..1e-1, SGD 0.01..8.0), re-ranked on the validation "
               "shard in P3 A2, which agreed. Interior optimum in both families.",
         cost="done"),
    dict(constant="SGD momentum", value="0.9 (secondary arm)",
         where="RunConfig.momentum", status="DECIDED",
         basis="Swept in P2 stage A at m in {0.0, 0.9} crossed with 4 learning "
               "rates; 0.9 won at every lr.",
         cost="done"),
    dict(constant="Local steps/round x rounds", value="20 x 50 (1,000 steps)",
         where="RunConfig.local_epochs, .n_rounds", status="DECIDED",
         basis="Swept P2 stage B over 4 budgets (1k/5k/5k/10k) with the "
               "round/local-step split separated. 1,000 chosen on the "
               "privacy-regime argument (cumulative eps 5.97 vs 12.53); the "
               "earlier hypothesis-preservation argument was withdrawn in P2.5 "
               "item C. Swept again as an axis in P4.",
         cost="done; revisited in P4"),
    dict(constant="RDP order grid", value="1.01..1.09, 1.1..1.9, 2..63, 64..4096",
         where="dpsgd_v2.ORDERS", status="DECIDED",
         basis="Truncating at alpha<=64 produced a spurious eps>=0.18 floor "
               "(P2 validation item 3); widened and verified.",
         cost="done"),
    dict(constant="Accounting method",
         value="exact subsampled-Gaussian RDP, max over disjoint clients",
         where="dpsgd_v2.steps_rdp, round_epsilon", status="DECIDED",
         basis="Verified against 6 calibration round-trips and shown tighter "
               "than the q^2 alpha/(2 sigma^2) approximation (2.5x) and than "
               "summing over clients (1.8x). 48-check suite.",
         cost="done"),
    dict(constant="Aggregation rule", value="dataset-size-weighted FedAvg",
         where="dpsgd_v2.weighted_fedavg", status="DECIDED",
         basis="Verified equal to Eq. 2 and shown to differ from the unweighted "
               "mean on this partition (client sizes 1,500-22,200).",
         cost="done"),
    dict(constant="Dropout", value="disabled (p=0.3/0.2 in the module, zeroed)",
         where="RunConfig.disable_dropout", status="DECIDED",
         basis="Disabled for bitwise reproducibility and to keep the noise the "
               "single controlled variable between NoDP and DP rows. Verified "
               "bitwise reproduction under a fixed seed.",
         cost="done"),
    dict(constant="Per-example clipping backend", value="ghost (closed form)",
         where="RunConfig.backend", status="DECIDED",
         basis="Verified equal to the vmap reference to 4e-8 across four (B,C) "
               "settings while ~13x faster; chunk-size invariant.",
         cost="done"),
    dict(constant="Validation shard fraction", value="0.15, per-client stratified",
         where="p3_validation_shard.VAL_FRAC", status="DECIDED",
         basis="15% rather than 10% because MITM is 0.77% of the pool: 10% "
               "leaves ~97 MITM validation rows. Partition preserved exactly.",
         cost="done"),
    dict(constant="Multiple-comparison correction", value="Holm-Bonferroni",
         where="p3_paired_tests.holm", status="DECIDED",
         basis="Chosen over Bonferroni (uniformly more powerful at the same "
               "familywise rate) and over Benjamini-Hochberg (we want "
               "familywise control on a small set of headline claims).",
         cost="done"),
    dict(constant="RandomForest size", value="100 trees, no depth cap",
         where="p2_5_centralized_retuned.run_rf", status="DECIDED",
         basis="P1 compared 20 trees/depth 20 (the retired pipeline's setting) "
               "against 100/uncapped on full data; 100 won (0.9347 vs 0.9302).",
         cost="done"),

    # ---------------- INHERITED
    dict(constant="Poisson sampling rate q", value="0.05",
         where="RunConfig.q", status="INHERITED",
         basis="Held FIXED by design so that expected batch size and the DP "
               "accounting stay comparable across budgets -- but never swept. "
               "RISK: q sets both the expected batch size (q|D_c| = 75..1110 "
               "here) and the subsampling amplification, so it moves the whole "
               "privacy-utility curve and interacts with both C and z. Every "
               "reported eps is conditional on it.",
         cost="high: a q sweep re-runs the entire C x eps grid, and changes "
              "the accounting, so nothing transfers (~200 runs)"),
    dict(constant="Client count N", value="10",
         where="N_CLIENTS", status="INHERITED",
         basis="Never varied. RISK: the client-level DP negative result is "
               "explicitly N-dependent (needs N >~ z^2 d), and the "
               "'federation costs ~0' result is conditional on N=10 with these "
               "shard sizes.",
         cost="medium: re-partition and re-run the ladder per N (~60 runs per N)"),
    dict(constant="Dirichlet concentration alpha", value="0.5",
         where="ALPHA", status="INHERITED",
         basis="Never varied. RISK: the federation-cost-approximately-zero "
               "finding is the most alpha-sensitive claim in the paper; a more "
               "extreme alpha would plausibly reintroduce a federation cost. "
               "Already listed as a paper limitation.",
         cost="medium: re-partition and re-run the ladder per alpha (~60 runs)"),
    dict(constant="Model architecture", value="42-256-128-64-5 MLP (52,485 params)",
         where="models.dpsgd_federated.IIoTClassifier", status="INHERITED",
         basis="Never swept. RISK: the largest single term in the attribution "
               "ladder is 'model class' (-0.069 accuracy, RF vs this MLP). Part "
               "of that gap may be this particular MLP rather than the model "
               "class, which would shrink the headline decomposition's biggest "
               "row. Also sets d=52,485, which drives the client-level DP bound.",
         cost="medium: a width/depth sweep at NoDP is cheap (~30 runs) but "
              "re-running the DP grid at a new architecture is not"),
    dict(constant="Weight decay", value="1e-4",
         where="RunConfig.weight_decay", status="INHERITED",
         basis="Never swept. RISK: weight decay and per-example clipping both "
               "shrink the update, so they interact; the measured clipping bias "
               "is conditional on this value.",
         cost="low: 4-point sweep at the declared C (~24 runs)"),
    dict(constant="Privacy parameter delta", value="1e-5",
         where="RunConfig.delta", status="INHERITED",
         basis="Conventional, but never checked against the dataset size. "
               "1/n = 7.92e-6 for n=126,237, so delta=1e-5 EXCEEDS 1/n, whereas "
               "the usual guidance is delta << 1/n. Checked analytically below "
               "at no compute cost; see the delta table.",
         cost="none: recomputed exactly from the stored RDP vectors (done)"),
    dict(constant="Adam beta1, beta2, eps",
         value="0.9, 0.999, 1e-8 (PyTorch defaults)",
         where="torch.optim.Adam call", status="INHERITED",
         basis="Never examined. RISK: this is the most under-examined axis in "
               "the study. Under DP the second-moment estimate is computed from "
               "NOISED gradients, and beta2 is exactly the knob controlling how "
               "much noise enters it. The optimizer-inversion finding (Adam "
               "loses to SGD at moderate eps) is plausibly a statement about "
               "beta2=0.999 rather than about Adam.",
         cost="low: beta2 in {0.9, 0.99, 0.999} at the declared C x 3 eps "
              "levels (~90 runs at 10 seeds)"),
    dict(constant="Parameter initialisation", value="PyTorch Linear default "
                                                   "(Kaiming uniform)",
         where="nn.Linear", status="INHERITED",
         basis="Never examined. RISK: low. Seeds vary the draw, so across-seed "
               "variance already samples this; the scheme itself is standard.",
         cost="low but low value"),
    dict(constant="Train/test split", value="80/20, stratified, random_state=42",
         where="data.load_dataset split_ratio=0.8", status="INHERITED",
         basis="Carried from the retired pipeline. RISK: moderate but bounded. "
               "The split is stratified and the test set is never used for "
               "training; P3 confirmed selection was not optimistic. The "
               "3.18% train/test feature-collision rate is a property of the "
               "features, not of the ratio.",
         cost="low: re-split and re-run the ladder (~60 runs), but the "
              "collision rate is the real issue and that is P7"),
    dict(constant="Feature set", value="42 features, StandardScaler",
         where="data preprocessing", status="INHERITED",
         basis="Carried from the retired pipeline; never re-derived. RISK: "
               "the 3.18% feature-vector collision rate comes from coarse "
               "standardisation of flow features and puts an irreducible floor "
               "under the error rate, so it caps every number in the paper. "
               "Screened for the Galal categorical leak in P3 D2 and found "
               "clean (max single-feature balanced accuracy 0.8201).",
         cost="high: this is P7, and it would invalidate all utility numbers "
              "if the preprocessing changes"),
    dict(constant="Seed count", value="3 (rising to 10 in item B)",
         where="SEEDS", status="INHERITED",
         basis="Carried unexamined. RISK: realised, not hypothetical -- only 2 "
               "of 21 paper claims survive Holm correction at 3 seeds, and the "
               "exact two-sided Wilcoxon cannot reach p<0.05 below n=6.",
         cost="in progress (item B)"),
    dict(constant="Seed values", value="42, 123, 456 (+7 more in item B)",
         where="SEEDS", status="INHERITED",
         basis="Arbitrary but harmless: seeds are exchangeable, and the paired "
               "design uses them only as matched blocks.",
         cost="none"),
    dict(constant="Clipping stabiliser", value="1e-6 in C/(||g||+1e-6)",
         where="dpsgd_v2 ghost/vmap clip factor", status="INHERITED",
         basis="Standard guard against division by zero. RISK: negligible at "
               "the norms observed (median 0.077, so the term shifts the factor "
               "by ~1e-5 relative).",
         cost="none"),
    dict(constant="vmap chunk size", value="1024 (RunConfig) / 256 (default)",
         where="RunConfig.chunk_size", status="INHERITED",
         basis="Unused on the ghost path, which is what all runs use. Verified "
               "not to change results (chunk 256 vs 64 bitwise identical).",
         cost="none"),

    # ---------------- EXTERNAL
    dict(constant="Class count and prevalences",
         value="5 classes; DDoS 31.3%, Malware 32.8%, Recon 19.7%, Normal 15.4%, "
               "MITM 0.77%",
         where="Edge-IIoTset", status="EXTERNAL",
         basis="Fixed by the dataset (Ferrag et al., IEEE Access 2022).",
         cost="n/a"),
    dict(constant="Test set size", value="31,563 rows",
         where="results/test_set_*.npy", status="EXTERNAL",
         basis="Consequence of the 80/20 split over the 157,800-row curated "
               "subset.",
         cost="n/a"),
    dict(constant="Significance level", value="alpha = 0.05",
         where="p3_paired_tests", status="EXTERNAL",
         basis="Convention.",
         cost="n/a"),
    dict(constant="Target venue page budget", value="ACM sigconf, 8-20 pp "
                                                    "one-column equivalent",
         where="ICSCA 2027 CFP", status="EXTERNAL",
         basis="Venue requirement.",
         cost="n/a"),

    # ---------------- diagnostic thresholds (all DECIDED or INHERITED)
    dict(constant="Dead-class threshold", value="per-class F1 < 0.01",
         where="agg() in the sweep scripts", status="DECIDED",
         basis="Introduced in P2 after the NaN divergence detector failed to "
               "flag SGD lr=2.0 at eps_t=0.1 (macro-F1 0.1646 with three "
               "classes at exactly 0). Any small threshold works; the observed "
               "values are 0.0000.",
         cost="none"),
    dict(constant="Divergence detector", value="non-finite global update L2",
         where="agg() nan_diverged", status="INHERITED",
         basis="RISK: realised. It does not catch functional destruction with "
               "finite norms; that is why the dead-class count was added. Kept "
               "as a necessary-but-insufficient check.",
         cost="none"),
    dict(constant="Leakage-probe threshold", value="balanced accuracy >= 0.99",
         where="p3_leakage_probe.LEAK_BAL", status="DECIDED",
         basis="Balanced accuracy rather than accuracy: the first version "
               "thresholded raw accuracy at 0.99 and produced 23 false "
               "positives, all MITM one-vs-rest at 0.50 balanced accuracy. The "
               "artifact being screened for produces 1.0000.",
         cost="none"),
    dict(constant="Persistence lift thresholds", value="1.5x (elevated), "
                                                       "1.2x (clipping-specific)",
         where="p3_clipping_persistence", status="INHERITED",
         basis="Chosen by judgement, not derived. RISK: they gate a verdict, so "
               "the reported lift values matter more than the pass/fail flag; "
               "item D reports the raw lifts alongside any verdict.",
         cost="none: report the continuous value"),
    dict(constant="Probe set size", value="800 per class (3,970 total)",
         where="p3_clipping_persistence.PROBE_PER_CLASS", status="DECIDED",
         basis="Stratified so MITM (970 in the pool) is represented; large "
               "enough that a 10% decile has ~400 members.",
         cost="none"),
]


def main() -> None:
    dc = delta_check()

    print("=" * 78)
    print("P3 ITEM 0: CONSTANT REGISTER")
    print("=" * 78)
    counts: Dict[str, int] = {}
    for r in REG:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    print(f"{len(REG)} constants: " +
          ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))

    print("\n--- free analytic check: epsilon at other delta ---")
    print(f"1/n = {dc['one_over_n']:.3e} for n = {N_TRAIN}; "
          f"the pipeline uses delta = 1e-5 > 1/n")
    hdr = f"{'eps_t':>7}{'z':>9}"
    keys = [k for k in dc["rows"][0] if k.startswith("eps_at_delta_")]
    for k in keys:
        hdr += f"{k.replace('eps_at_delta_', 'd='):>14}"
    print(hdr)
    for r in dc["rows"]:
        line = f"{r['eps_t']:>7}{r['z']:>9.3f}"
        for k in keys:
            line += f"{r[k]:>14.3f}"
        print(line)
    infl = [(r["eps_t"], r[keys[2]] / r[keys[0]]) for r in dc["rows"]]
    print("epsilon inflation from delta=1e-5 to delta=1e-6: " +
          ", ".join(f"eps_t={a}: {b:.2f}x" for a, b in infl))

    # ---- risk ranking of the INHERITED entries
    inherited = [r for r in REG if r["status"] == "INHERITED"]
    # explicit, stated ranking: plausibility of being materially wrong x blast
    # radius on the paper. Assigned by judgement and labelled as such.
    risk: Dict[str, Dict[str, Any]] = {
        "Feature set": dict(plaus=3, blast=5,
            note="collision rate already known to cap every utility number"),
        "Poisson sampling rate q": dict(plaus=4, blast=4,
            note="sets batch size AND amplification; every eps is conditional"),
        "Adam beta1, beta2, eps": dict(plaus=4, blast=3,
            note="beta2 governs how noise enters the second moment; the "
                 "optimizer-inversion claim may be about beta2, not Adam"),
        "Model architecture": dict(plaus=3, blast=4,
            note="the ladder's largest row is 'model class' measured against "
                 "this one MLP"),
        "Dirichlet concentration alpha": dict(plaus=3, blast=3,
            note="the federation-cost~0 claim is the alpha-sensitive one"),
        "Client count N": dict(plaus=2, blast=3,
            note="client-level DP result is explicitly N-dependent"),
        "Privacy parameter delta": dict(plaus=4, blast=2,
            note="delta > 1/n; checked analytically, inflation is modest"),
        "Weight decay": dict(plaus=2, blast=2,
            note="interacts with clipping"),
        "Seed count": dict(plaus=5, blast=5,
            note="realised: 2 of 21 claims survive at 3 seeds"),
        "Train/test split": dict(plaus=2, blast=2, note="stratified; bounded"),
        "Divergence detector": dict(plaus=5, blast=1,
            note="realised and already mitigated by the dead-class count"),
        "Persistence lift thresholds": dict(plaus=3, blast=1,
            note="gates a verdict; report continuous lifts"),
        "Parameter initialisation": dict(plaus=1, blast=1,
            note="seeds already sample it"),
        "Seed values": dict(plaus=1, blast=1, note="exchangeable"),
        "Clipping stabiliser": dict(plaus=1, blast=1, note="negligible"),
        "vmap chunk size": dict(plaus=1, blast=1, note="unused, verified"),
    }
    ranked = sorted(
        [(k, v["plaus"] * v["blast"], v) for k, v in risk.items()],
        key=lambda t: -t[1])
    print("\n--- INHERITED constants ranked by risk "
          "(plausibility 1-5 x blast radius 1-5) ---")
    print(f"{'rank':>5}{'constant':<34}{'plaus':>6}{'blast':>6}{'score':>7}  note")
    for i, (k, s, v) in enumerate(ranked, 1):
        print(f"{i:>5}{k:<34}{v['plaus']:>6}{v['blast']:>6}{s:>7}  {v['note'][:60]}")

    # ---- does any high-risk INHERITED constant invalidate item B?
    print("\n" + "=" * 78)
    print("STOP-CONDITION CHECK: does any high-risk INHERITED constant "
          "invalidate the item-B seed re-runs?")
    print("=" * 78)
    print("No. Item B changes only the seed count and the C ladder, holding "
          "every constant in this register fixed at its current value.")
    print("Consequence: item B's conclusions are conditional on q=0.05, "
          "N=10, alpha=0.5, this architecture, weight decay 1e-4, delta=1e-5 "
          "and Adam's default betas -- exactly as the current results already "
          "are. Raising the seed count does not make those conditions worse, "
          "and it is the only change that can make ANY claim testable, since "
          "at n=3 the Wilcoxon floor is 0.25.")
    print("The two entries that could in principle change item B's ANSWER "
          "rather than its validity are q and Adam's beta2, because both "
          "interact with C. Both are recorded as limitations and appendix rows "
          "per the no-new-axes rule; neither is swept in this phase.")
    print("\n>>> PROCEED to item B.")

    cols = ["constant", "value", "where", "status", "basis", "cost",
            "risk_plausibility", "risk_blast", "risk_score"]
    lines = [",".join(cols)]
    for r in REG:
        rk = risk.get(r["constant"], {})
        vals = [r["constant"], r["value"], r["where"], r["status"],
                r["basis"], r["cost"],
                str(rk.get("plaus", "")), str(rk.get("blast", "")),
                str(rk.get("plaus", 0) * rk.get("blast", 0) if rk else "")]
        lines.append(",".join('"' + v.replace('"', "'") + '"' for v in vals))
    CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")

    md = [
        "# P3 item 0 — Constant register",
        "",
        "Generated by `experiments/p3_constant_register.py`. Every fixed "
        "constant in the pipeline, marked **DECIDED** (swept or justified by "
        "evidence in this project, artifact named), **INHERITED** (carried from "
        "an earlier version, never questioned), or **EXTERNAL** (fixed by the "
        "dataset, the venue, or convention).",
        "",
        f"**{len(REG)} constants: " +
        ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".**",
        "",
        "The point is not any single value. It is that until now no artifact "
        "distinguished a decided value from an inherited one, and twice an "
        "inherited value turned out to be consequential: `C=1.0` (four rebuilds) "
        "and 3 seeds. Both are now DECIDED or being decided. The INHERITED rows "
        "below are stated as inherited rather than retroactively justified.",
        "",
        "## Free analytic check: is delta = 1e-5 defensible?",
        "",
        f"For n = {N_TRAIN} training examples, 1/n = {dc['one_over_n']:.3e}. "
        "The usual guidance is delta well below 1/n; **the pipeline uses "
        "delta = 1e-5, which is larger than 1/n**. Because RDP composition is "
        "delta-independent, epsilon at another delta is recomputed exactly from "
        "the stored RDP vector with no retraining:",
        "",
        "| eps_t | z | eps at delta=1e-5 | eps at delta=1/n | eps at delta=1e-6 "
        "| eps at delta=1e-7 |",
        "|---|---|---|---|---|---|",
    ]
    for r in dc["rows"]:
        md.append(f"| {r['eps_t']} | {r['z']:.3f} | " +
                  " | ".join(f"{r[k]:.3f}" for k in keys) + " |")
    md += [
        "",
        "Tightening delta to 1e-6 inflates the reported epsilon by " +
        ", ".join(f"{b:.2f}x at eps_t={a}" for a, b in infl) + ". The "
        "conclusion is that delta=1e-5 is **marginally too loose for this "
        "dataset size** and that correcting it would raise the reported "
        "cumulative epsilon by roughly a fifth to a third, without changing any "
        "utility number or any ordering. This is recorded as a limitation and "
        "the table above lets a reader convert.",
        "",
        "## Register",
        "",
        "| constant | value | status | basis / risk if wrong | cost to check |",
        "|---|---|---|---|---|",
    ]
    for st in ("DECIDED", "INHERITED", "EXTERNAL"):
        for r in REG:
            if r["status"] != st:
                continue
            md.append(f"| `{r['constant']}` | {r['value']} | **{st}** | "
                      f"{r['basis']} | {r['cost']} |")
    md += [
        "",
        "## INHERITED constants ranked by risk",
        "",
        "Score = plausibility that the current value is materially wrong (1-5) "
        "x how much of the paper changes if it is (1-5). Both assigned by "
        "judgement and labelled as such; the ordering is the useful output, not "
        "the absolute numbers.",
        "",
        "| rank | constant | plausibility | blast radius | score | why |",
        "|---|---|---|---|---|---|",
    ]
    for i, (k, s, v) in enumerate(ranked, 1):
        md.append(f"| {i} | `{k}` | {v['plaus']} | {v['blast']} | {s} | "
                  f"{v['note']} |")
    md += [
        "",
        "### The top three, stated plainly",
        "",
        "1. **Seed count (score 25)** — already realised as a problem, not "
        "hypothetical: 2 of 21 claims survive Holm correction at 3 seeds. "
        "Item B addresses it.",
        "2. **Feature set (score 15)** — the 3.18% feature-vector collision "
        "rate caps every utility number in the paper. Screened clean of the "
        "Galal categorical leak, but the collisions themselves are unaddressed "
        "until P7.",
        "3. **Sampling rate q (score 16)** — held fixed by design so the DP "
        "accounting stays comparable, which was the right call for internal "
        "consistency, but it means q was never swept. It sets the expected "
        "batch size (75-1,110 across clients here) *and* the subsampling "
        "amplification, so it interacts with both C and z, and every reported "
        "epsilon is conditional on it.",
        "",
        "Also worth flagging because it is cheap and directly undermines a "
        "headline: **Adam's beta2 = 0.999 (score 12)** was never examined. "
        "Under DP the second moment is estimated from *noised* gradients, and "
        "beta2 controls how much of that noise accumulates into it. The "
        "optimizer-inversion finding (Adam loses to SGD at moderate epsilon) "
        "may therefore be a statement about beta2=0.999 rather than about Adam "
        "as a family. Per the no-new-axes rule this is not swept here; it is an "
        "appendix row and a limitation.",
        "",
        "## Stop-condition check",
        "",
        "**Does any high-risk INHERITED constant invalidate the item-B seed "
        "re-runs? No.** Item B changes only the seed count and the C ladder, "
        "holding every constant here fixed. Its conclusions are conditional on "
        "q=0.05, N=10, alpha=0.5, this architecture, weight decay 1e-4, "
        "delta=1e-5 and Adam's default betas — exactly as the current results "
        "already are. Raising the seed count cannot make those conditions "
        "worse, and it is the only change that makes any claim testable at all, "
        "since the exact two-sided Wilcoxon has a p-value floor of 0.25 at "
        "n=3. The two entries that could change item B's *answer* rather than "
        "its *validity* are q and beta2, both because they interact with C; "
        "both are recorded rather than swept.",
    ]
    MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nwrote {CSV}")
    print(f"wrote {MD}")


if __name__ == "__main__":
    main()
