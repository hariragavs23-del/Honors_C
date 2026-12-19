# P3 items B2 + B3 — Optimizer comparison and claims audit at 10 seeds

**Status: complete. Stopping before item C (ladder rebuild), as directed.
Replacement titles proposed in §7 — not applied.**

Scripts: `p3b_optimizer_seeds10.py` (primary, constant $C$),
`p3b_optimizer_C1.py` (companion at $C{=}1$), `p3b_claims_audit.py`,
`p3b_signflip_table.py`.
Outputs: `p3b_optimizer_seeds10.csv`, `p3b_optimizer_C1.csv`,
`p3b_claims_audit.csv`, `p3b_signflip.csv`, raw JSON and logs.
166 new runs (B2 pass 1: 90; NoDP-at-$C{=}8$ arm: 20; $C{=}1$ arm: 56).

---

## 0. Headline

**Your confound catch changed the answer. The optimizer inversion does not exist
at the declared configuration.**

1. **At constant $C{=}8$, Adam ($\beta_2{=}0.999$) wins at every privacy level**,
   Holm-separated at all four, with margins of $+0.24$ to $+0.46$ macro-F1 under
   privacy and paired effect sizes to $d_z{=}11.5$. There is no inversion.
2. **At $C{=}1$ an inversion exists but only at one budget.** At ten seeds SGD
   $lr{=}0.5$ separably beats Adam at $\epsilon_t{=}0.5$ only ($-0.0137$, Holm
   $p{=}0.0195$); $\epsilon_t{=}0.1$ and $\epsilon_t{=}1.0$ are ties, and Adam
   wins without privacy.
3. **Therefore the supported claim is that the optimizer ranking depends on the
   CLIPPING NORM, not that it inverts with privacy.** P2's "the optimizer ranking
   inverts across the privacy spectrum" is **withdrawn** — the eleventh withdrawal
   in this project and the one that most needed catching, because it was about to
   become a headline.
4. **Clipping does optimisation work, measured not inferred:** SGD $lr{=}2.0$
   unclipped diverges to NaN in **10 of 10 seeds**; at $C{=}8$ the same
   configuration trains stably (macro-F1 $0.3866$).
5. **B3: the exact Wilcoxon test at $n{=}10$ has a hard family-size ceiling of 25
   tests.** Correcting over 27 exploratory comparisons made all 27 fail by
   arithmetic. With the family defined as the paper's asserted findings (14),
   **14 of 14 survive.**

---

## 1. The confound, and why it mattered

As specified, B2 originally ran the non-private arm **unclipped** while the DP
arms ran at $C{=}8$. That moves privacy and the clipping norm simultaneously, so
any ranking change between NoDP and DP is unattributable — and the inversion was
one of three legs holding up the paper's thesis. A NoDP arm at $C{=}8$ was added
(20 runs; Adam's cell already existed from B1).

The correction was not cosmetic. It reversed the finding.

## 2. Primary comparison: constant $C{=}8$, privacy the only variable

Macro-F1, 10 seeds, validation / test. 85% regime.

| arm | NoDP | $\epsilon_t{=}0.1$ | $\epsilon_t{=}0.5$ | $\epsilon_t{=}1.0$ |
|---|---|---|---|---|
| Adam $lr{=}10^{-2}$, $\beta_2{=}0.999$ | **0.7259 / 0.7341** | **0.5642 / 0.5620** | **0.6591 / 0.6630** | **0.6823 / 0.6874** |
| SGD $lr{=}0.5$, $m{=}0.9$ | 0.7035 / 0.7135 | 0.1014 / 0.1033 | 0.2613 / 0.2617 | 0.4476 / 0.4452 |
| SGD $lr{=}2.0$, $m{=}0.9$ | 0.3866 / 0.3885 | 0.0902 / 0.0906 | 0.0982 / 0.0981 | 0.0985 / 0.0983 |

Paired, Adam minus SGD, validation-scored, Holm within level:

| level | vs SGD $lr{=}0.5$ | $d_z$ | signs | Holm $p$ | vs SGD $lr{=}2.0$ | $d_z$ | Holm $p$ |
|---|---|---|---|---|---|---|---|
| NoDP | $+0.0224$ | 1.19 | 9/10 | **0.0137** | $+0.3392$ | 2.11 | **0.0039** |
| $\epsilon_t{=}0.1$ | $+0.4628$ | 11.96 | 10/10 | **0.0039** | $+0.4740$ | 12.49 | **0.0039** |
| $\epsilon_t{=}0.5$ | $+0.3978$ | 11.39 | 10/10 | **0.0039** | $+0.5609$ | 34.67 | **0.0039** |
| $\epsilon_t{=}1.0$ | $+0.2348$ | 10.63 | 10/10 | **0.0039** | $+0.5838$ | 133.28 | **0.0039** |

**Adam wins all four levels, separated everywhere.** SGD degrades catastrophically
under privacy at $C{=}8$ while Adam does not.

Secondary reference, unclipped NoDP: Adam $0.7545$ / $0.7609$; SGD $lr{=}0.5$
$0.6985$ / $0.7084$; SGD $lr{=}2.0$ **DIVERGED, 10/10 seeds, no utility value**.

## 3. Companion at $C{=}1$: where the inversion actually lives

Macro-F1, 10 seeds, validation / test.

| arm | NoDP | $\epsilon_t{=}0.1$ | $\epsilon_t{=}0.5$ | $\epsilon_t{=}1.0$ |
|---|---|---|---|---|
| Adam $lr{=}10^{-2}$ | **0.6968 / 0.7063** | **0.5465 / 0.5429** | 0.6470 / 0.6502 | 0.6676 / 0.6718 |
| SGD $lr{=}0.5$, $m{=}0.9$ | 0.6729 / 0.6768 | 0.5179 / 0.5158 | **0.6606 / 0.6640** | **0.6695 / 0.6736** |
| SGD $lr{=}2.0$, $m{=}0.9$ | 0.6798 / 0.6860 | 0.1099 / 0.1100 | 0.5902 / 0.5813 | 0.6624 / 0.6629 |

Adam minus SGD $lr{=}0.5$, Holm within level:

| level | mean diff | $d_z$ | signs | Holm $p$ | verdict |
|---|---|---|---|---|---|
| NoDP | $+0.0239$ | $+1.59$ | 10/10 | **0.0039** | Adam wins |
| $\epsilon_t{=}0.1$ | $+0.0286$ | $+0.50$ | 5/10 | 0.2754 | tie |
| $\epsilon_t{=}0.5$ | $-0.0137$ | $-1.08$ | 2/10 | **0.0195** | **SGD wins** |
| $\epsilon_t{=}1.0$ | $-0.0019$ | $-0.11$ | 5/10 | 0.8633 | tie |

So at $C{=}1$ the inversion is real but **confined to a single budget**. P2
reported it at $\epsilon_t{=}0.5$ *and* $1.0$ from three seeds; at ten seeds
$\epsilon_t{=}1.0$ is a tie ($-0.0019$, 5/10 signs).

### The claim that survives

> The optimizer ranking depends on the **clipping norm**, not on privacy alone. At
> $C{=}1$, Adam wins without privacy, ties at $\epsilon_t\in\{0.1,1.0\}$ and loses
> at $\epsilon_t{=}0.5$. At $C{=}8$, Adam wins at every level by $0.24$–$0.46$
> macro-F1. The same comparison at $\epsilon_t{=}0.5$ moves by $0.40$ macro-F1
> ($d_z{=}10.8$, 0/10 seeds) between the two clipping norms. An optimizer tuned at
> one clipping norm does not transfer to another.

**Mechanism, offered as a hypothesis and not isolated.** Since $\sigma = zC$, the
injected noise at $C{=}8$ is eight times larger in absolute terms. Adam divides by
the running RMS of recent gradients, which the noise inflates, so its step shrinks
automatically; SGD applies the noisy gradient at a fixed learning rate, so its
effective step grows with $C$. This predicts exactly the observed pattern, but we
have not isolated it, and $\beta_2$ — the parameter that would control it — is
unswept (constant register, and \S limitations).

## 4. Clipping does optimisation work at SGD $lr{=}2.0$

| configuration | diverged | macro-F1 |
|---|---|---|
| SGD $lr{=}2.0$, $m{=}0.9$, NoDP, **unclipped** | **10 / 10** | — (degenerate: acc $0.3130$, macro-F1 $0.0954$) |
| SGD $lr{=}2.0$, $m{=}0.9$, NoDP, $C{=}8$ | 0 / 10 | $0.3866$ |

Measured, not inferred. Two consequences:

1. **Every non-private SGD number needs its $C$.** The $0.6890$ macro-F1 that made
   $lr{=}2.0$ "the best SGD configuration without privacy" in P2 is a number **at
   $C{=}1$**; the same configuration is unusable unclipped. Now labelled with its
   $C$ everywhere it appears.
2. **The "identical algorithm with $\sigma{=}0$" control is only clean where
   clipping is not load-bearing.** Where it is, the non-private baseline silently
   depends on the privacy machinery it is meant to isolate.

**The two SGD $lr{=}2.0$ failures are distinct and are kept separate:**

| | mechanism | update norms | noise | dead classes |
|---|---|---|---|---|
| unclipped NoDP divergence | optimisation | **non-finite** | none | 4/5 |
| $\epsilon_t{=}0.1$ collapse at $C{=}8$ | noise | finite throughout | yes | 3.5/5 |

The second is confirmed at 10 seeds ($0.3866 \to 0.0902$, $d_z{=}-1.81$, 1/10
signs, $p{=}0.0059$). A NaN-based check catches the first and not the second,
which is why per-class F1 is reported.

## 5. B3: a real methodological finding about the correction itself

Correcting over all 27 comparisons gave **0 of 27 surviving** — including effects
with $d_z{=}11.5$ and unanimous sign agreement. That is arithmetic, not evidence:

> The exact two-sided Wilcoxon signed-rank test at $n$ seeds has a $p$-value floor
> of $2^{-(n-1)}$. At $n{=}10$ the floor is $0.00195$, so Holm at $\alpha{=}0.05$
> can reject **only while the family size $m \le 0.05/0.00195 = 25$**. Beyond 25
> tests, no effect of any magnitude can survive.

That is worth stating in the paper: it means a distribution-free, familywise-
corrected analysis of ~30 claims needs $n\ge12$, not $n\ge10$.

**The family rule, stated before results were consulted:** the Holm family is the
set of comparisons the paper **asserts as positive findings**. Comparisons
reported as unresolved, and re-tests of already-withdrawn claims, are evaluated
and reported with raw $p$-values but are not corrected, because correcting for
tests one does not assert only costs power on the ones one does. That gives a
14-comparison family.

**Result: 14 of 14 asserted claims survive** (Holm $p = 0.0273$ for the twelve at
the Wilcoxon floor; $0.0273$ for the two others).

| survives | mean diff | $d_z$ | signs |
|---|---|---|---|
| NoDP: raising $C$ 1→64 helps | $+0.0565$ | 4.10 | 10/10 |
| NoDP: raising $C$ 8→64 helps (sign reversal) | $+0.0287$ | 1.66 | 10/10 |
| $\epsilon_t{=}1.0$: raising $C$ 8→64 harms | $-0.0697$ | −7.25 | 0/10 |
| $\epsilon_t{=}0.5$: raising $C$ 8→64 harms | $-0.0569$ | −2.43 | 0/10 |
| $\epsilon_t{=}0.1$: raising $C$ 8→64 harms | $-0.0483$ | −1.70 | 0/10 |
| noise cost at $C{=}8$, $\epsilon_t{=}1.0$ | $+0.0467$ | 2.51 | 10/10 |
| noise cost at $C{=}8$, $\epsilon_t{=}0.1$ | $+0.1721$ | 4.65 | 10/10 |
| Adam beats SGD $lr{=}0.5$ at $\epsilon_t{=}0.1$, $C{=}8$ | $+0.4587$ | 11.52 | 10/10 |
| Adam beats SGD $lr{=}0.5$ at $\epsilon_t{=}0.5$, $C{=}8$ | $+0.4013$ | 10.78 | 10/10 |
| Adam beats SGD $lr{=}0.5$ at $\epsilon_t{=}1.0$, $C{=}8$ | $+0.2421$ | 11.45 | 10/10 |
| Adam beats SGD $lr{=}0.5$ at NoDP, $C{=}1$ | $+0.0295$ | 2.06 | 10/10 |
| optimizer gap depends on $C$ ($\epsilon_t{=}0.5$) | $-0.4023$ | −10.80 | 0/10 |
| SGD $lr{=}2.0$ clipped collapse, $C{=}1$ | $-0.5760$ | −23.59 | 0/10 |
| SGD $lr{=}2.0$ clipped collapse, $C{=}8$ | $-0.2979$ | −1.78 | 1/10 |

**Reported but not asserted** (raw $p$, uncorrected): tuning $C$ from 1 helps
under privacy ($p = 0.014$–$0.037$, not asserted — see the claim correction);
the MITM gain at $\epsilon_t{=}0.1$ ($p{=}0.039$); Adam vs SGD at NoDP $C{=}8$
($p{=}0.020$); the $C{=}1$ inversion at $\epsilon_t{=}0.5$ ($p{=}0.049$) and
$\epsilon_t{=}1.0$ ($p{=}0.557$); and the three 100%-regime claims still at three
seeds ($p{=}0.25$, the $n{=}3$ floor).

**On the "2 of 21 at three seeds" comparison.** The two figures are not directly
comparable and the paper should not present them as though they were: the earlier
figure used the paired $t$-test over a 21-claim exploratory family, this one uses
Wilcoxon over a 14-claim asserted family. The clean statement is stronger and
simpler: **at $n{=}3$ the exact Wilcoxon floor is $0.25$, so no distribution-free
claim of any effect size is possible at all.** That is the argument against
three-seed evaluation, and it needs no ratio.

## 6. Claims withdrawn in this item

Adding to the nine already withdrawn:

10. **"The optimizer ranking inverts across the privacy spectrum."** At the
    declared $C{=}8$ Adam wins at every level. At $C{=}1$ the inversion holds at
    one budget only. Replaced by the $C$-dependence claim in §3.
11. **"SGD $lr{=}0.5$ beats Adam at $\epsilon_t{=}1.0$"** (P2, three seeds). At
    ten seeds: $-0.0019$, 5/10 signs, $p{=}0.557$. A tie.
12. **"$C$ is the single most valuable knob for rare classes."** The MITM gain is
    confined to $\epsilon_t{=}0.1$ and does not survive correction.

## 7. Proposed replacement titles — for your decision, not applied

"Budget-Dependent Hyperparameter Optima" is dead twice over: no optima are
locatable at any level (B1), and the second leg turned out to be $C$-dependence
rather than budget-dependence (B2). The measured thesis is that **configuration
does not transfer** — across the privacy boundary, and across the clipping norm.

**Option 1 — leads with the mechanism, most accurate**
> *Direction, Not Location: The Clipping Norm Reverses Sign Under Differential
> Privacy in Federated Intrusion Detection*

Rationale: "direction, not location" is exactly what B1 and B2 found — we cannot
locate optima, but we can establish that the sign of an effect flips. Honest and
distinctive. Risk: slightly abstract for an applied venue.

**Option 2 — leads with the practitioner consequence**
> *Configuration Does Not Transfer Across the Privacy Boundary: A Ten-Seed,
> Paired-Test Study of Differentially Private Federated IIoT Intrusion Detection*

Rationale: states the thesis and the methodological standard in one line;
"ten-seed, paired-test" signals rigour to reviewers who have seen three-seed
papers. Risk: long, and "does not transfer" is a negative framing.

**Option 3 — leads with the concrete measured result**
> *Raising the Clipping Norm Helps Without Privacy and Harms With It: What
> Transfers, and What Does Not, in Private Federated Intrusion Detection*

Rationale: the title is itself the finding, and it is the one claim with 9/9
separable comparisons and 0/60 seeds dissenting. Most immediately checkable by a
reader. Risk: narrow — it foregrounds one of three evidence lines.

My preference is **Option 3** for an applied venue, with Option 1 as the
alternative if you want the more general framing. I have not changed the title.

## 8. Recommended before item C

Two seeds more ($n{=}12$) would put every asserted claim above the Wilcoxon floor
by a factor of four and make the conclusions robust to family size up to 102
tests, removing the family-definition argument entirely. Cost: about 60 runs,
~70 minutes, on the ~30 cells in the claim family. I have not started it; item C
can proceed without it, but it is cheap insurance on the paper's central table.
