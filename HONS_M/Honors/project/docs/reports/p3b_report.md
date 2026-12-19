# P3 item B1 — Clipping sweep at 10 seeds

**Status: complete. STOPPING before B2, because the declared $C$ moved and every
level's verdict is UNRESOLVED.**

Script: `experiments/p3b_clipping_seeds10.py`.
Outputs: `p3b_clipping_seeds10.csv`, `p3b_clipping_verdicts.csv`,
`p3b_clipping_raw.json`, `p3b_clipping.log`, 252 new per-run artifacts.

Regime: **85% shards, validation-scored for selection, test-scored for
reporting.** 108 stored runs reused (bit-identical per `p3_repro_check.md`),
252 newly executed, 360 total.

---

## 0. Headline

**One claim gets much stronger, one gets withdrawn, and the location of the
optimum turns out not to exist at this resolution.**

1. **The sign of the clipping-norm effect flips with privacy, and this is now
   solid.** Without privacy, raising $C$ from 1 to 64 gains $+0.0565$ macro-F1
   (10/10 seeds, Holm $p=0.023$). Under privacy, raising $C$ from 8 to 64
   *loses* $0.048$–$0.070$ macro-F1 — **0/10 seeds favour the larger $C$ at every
   one of the three budgets, six of six comparisons separable**, $|d_z|$ from
   1.70 to 8.03. It is not merely that an optimum moves; the derivative changes
   sign.
2. **The paper's "interior optimum at $C{=}8$ recovers $0.032$ macro-F1 under
   privacy" is withdrawn.** At 10 seeds the gain from $C{=}1$ to $C{=}8$ is
   $+0.013$ to $+0.019$, and it does **not** survive Holm correction
   ($p_{\text{Holm}}=0.055$ at all three DP levels; raw $p$ $0.014$–$0.037$).
3. **No level has a locatable optimum.** All four verdicts are UNRESOLVED: the
   argmax is not separable from its ladder neighbours anywhere. Usable *ranges*
   are reported instead.
4. **My own P3-A reading of "MONOTONE at NoDP" is also withdrawn**, in the
   direction of more structure rather than less: $C{=}64$ *is* separated from
   $C\le16$, but not from $C\in\{32,128\}$. The NoDP curve rises and then
   **plateaus** over $[32,128]$; it neither turns over nor keeps climbing.

---

## 1. Power, stated rather than assumed

For the exact two-sided Wilcoxon signed-rank test the smallest attainable
$p$-value is $2^{-(n-1)}$:

| $n$ | min attainable $p$ | can reject at $0.05$ | survives Holm over ~20 claims |
|---|---|---|---|
| 3 | 0.25000 | **no** | no |
| 5 | 0.06250 | no | no |
| 6 | 0.03125 | yes | no |
| 8 | 0.00781 | yes | no |
| **10** | **0.00195** | **yes** | **yes** |
| 12 | 0.00049 | yes | yes |

At three seeds no effect of any magnitude could be declared significant, which is
why the earlier audit returned 2 of 21. $n=10$ gives a floor of $0.00195$, which
clears $0.05/20 = 0.0025$.

---

## 2. Results

Macro-F1, mean over 10 seeds, validation / test:

| $C$ | NoDP | $\epsilon_t{=}0.1$ | $\epsilon_t{=}0.5$ | $\epsilon_t{=}1.0$ |
|---|---|---|---|---|
| 0.5 | 0.6617 / 0.6692 | 0.5382 / 0.5354 | 0.6380 / 0.6424 | 0.6501 / 0.6559 |
| 1 | 0.6968 / 0.7063 | 0.5465 / 0.5429 | 0.6470 / 0.6502 | 0.6676 / 0.6718 |
| 2 | 0.7043 / 0.7142 | 0.5535 / 0.5500 | 0.6509 / 0.6545 | 0.6767 / 0.6804 |
| 4 | 0.7072 / 0.7159 | 0.5596 / 0.5579 | 0.6572 / 0.6617 | 0.6796 / 0.6849 |
| 8 | 0.7259 / 0.7341 | 0.5642 / 0.5620 | **0.6591 / 0.6630** | **0.6823 / 0.6874** |
| 16 | 0.7374 / 0.7450 | **0.5678** / 0.5601 | 0.6548 / 0.6535 | 0.6801 / 0.6807 |
| 32 | 0.7445 / 0.7524 | 0.5576 / 0.5436 | 0.6255 / 0.6286 | 0.6410 / 0.6428 |
| 64 | **0.7538 / 0.7628** | 0.5254 / 0.5138 | 0.6010 / 0.6061 | 0.6125 / 0.6177 |
| 128 | 0.7523 / 0.7593 | 0.4726 / 0.4683 | 0.5839 / 0.5860 | 0.5942 / 0.6003 |

Boundary closure: every level's argmax is interior to $[0.5, 128]$, so the ladder
did not need extending. **Bound tested: $C=128$.**

---

## 3. Verdicts

Paired Wilcoxon against each level's argmax, Holm-corrected within the level
(8 comparisons per level).

| level | argmax | verdict | $C$ not separable from the argmax |
|---|---|---|---|
| NoDP | 64 | **UNRESOLVED** | $\{32, 128\}$ |
| $\epsilon_t=0.1$ | 16 | **UNRESOLVED** | $\{0.5, 1, 2, 4, 8, 32\}$ |
| $\epsilon_t=0.5$ | 8 | **UNRESOLVED** | $\{2, 4, 16\}$ |
| $\epsilon_t=1.0$ | 8 | **UNRESOLVED** | $\{1, 2, 4, 16\}$ |

Not one argmax is separable from both of its ladder neighbours, so per the rule
fixed in advance none is reported as an optimum.

**Robustness across scorings.** Repeating the verdict procedure on the test
scoring gives UNRESOLVED at all four levels as well, with near-identical
unresolved sets. At $\epsilon_t=0.1$ the argmax itself differs between the two
scorings (16 on validation, 8 on test) — which is further evidence that the
argmax carries no information at that level, since the usable region there spans
$0.5$ to $32$.

---

## 4. What the data does establish

Test-scored macro-F1, paired, Holm over these 12 comparisons:

| comparison | mean diff | $d_z$ | signs | Wilcoxon $p$ | Holm $p$ | separable |
|---|---|---|---|---|---|---|
| NoDP: $C{=}64$ vs $C{=}1$ | **+0.0565** | +4.10 | 10/10 | 0.0020 | **0.0234** | **yes** |
| NoDP: $C{=}64$ vs $C{=}8$ | **+0.0287** | +1.66 | 10/10 | 0.0020 | **0.0234** | **yes** |
| NoDP: $C{=}128$ vs $C{=}8$ | +0.0252 | +1.03 | 8/10 | 0.0137 | 0.0547 | no |
| $\epsilon_t{=}0.1$: $C{=}64$ vs $C{=}8$ | **−0.0483** | −1.70 | 0/10 | 0.0020 | **0.0234** | **yes** |
| $\epsilon_t{=}0.1$: $C{=}128$ vs $C{=}8$ | **−0.0937** | −2.45 | 0/10 | 0.0020 | **0.0234** | **yes** |
| $\epsilon_t{=}0.5$: $C{=}64$ vs $C{=}8$ | **−0.0569** | −2.43 | 0/10 | 0.0020 | **0.0234** | **yes** |
| $\epsilon_t{=}0.5$: $C{=}128$ vs $C{=}8$ | **−0.0770** | −3.56 | 0/10 | 0.0020 | **0.0234** | **yes** |
| $\epsilon_t{=}1.0$: $C{=}64$ vs $C{=}8$ | **−0.0697** | −7.25 | 0/10 | 0.0020 | **0.0234** | **yes** |
| $\epsilon_t{=}1.0$: $C{=}128$ vs $C{=}8$ | **−0.0871** | −8.03 | 0/10 | 0.0020 | **0.0234** | **yes** |
| $\epsilon_t{=}0.1$: $C{=}8$ vs $C{=}1$ | +0.0191 | +0.90 | 9/10 | 0.0273 | 0.0547 | no |
| $\epsilon_t{=}0.5$: $C{=}8$ vs $C{=}1$ | +0.0128 | +0.81 | 7/10 | 0.0371 | 0.0547 | no |
| $\epsilon_t{=}1.0$: $C{=}8$ vs $C{=}1$ | +0.0155 | +0.98 | 8/10 | 0.0137 | 0.0547 | no |

The supported claim, which replaces the withdrawn one:

> The clipping norm interacts with the privacy budget with a **change of sign**.
> Without privacy, macro-F1 increases in $C$ up to a plateau over $[32,128]$, and
> moving from the conventional $C{=}1$ to $C{=}64$ is worth $+0.057$ macro-F1
> (10/10 seeds). Under privacy the same large $C$ is strongly harmful: $C\ge64$
> costs $0.048$–$0.094$ macro-F1 relative to $C{=}8$, with 0/10 seeds favouring
> the larger value at any of three budgets. Within the small-$C$ region no single
> value is separable at 10 seeds, so a usable **range** is reported rather than an
> optimum: roughly $C\in[1,16]$ at $\epsilon_t\ge0.5$ and $C\in[0.5,32]$ at
> $\epsilon_t=0.1$.

Note what this costs and what it buys. It loses the tidy "optimum shrinks
$16\to8\to4$" story and the $0.032$ gain figure. It gains a claim with 6/6
separable comparisons, unanimous sign agreement across 10 seeds, and effect sizes
up to $|d_z|=8$ — and a sign flip is a more interesting finding than a moving
argmax.

---

## 5. The rare-class claim, revised

MITM F1 (test-scored, 10 seeds):

| level | $C{=}1$ | $C{=}4$ | $C{=}8$ | $C{=}16$ | $C{=}64$ | $C{=}128$ |
|---|---|---|---|---|---|---|
| NoDP | 0.4969 | 0.4941 | 0.5083 | 0.5116 | 0.5040 | 0.5019 |
| $\epsilon_t{=}0.1$ | 0.1211 | 0.1687 | 0.2112 | **0.2537** | 0.1424 | 0.0157 |
| $\epsilon_t{=}0.5$ | 0.4784 | 0.4676 | 0.4677 | 0.4834 | 0.4814 | 0.4434 |
| $\epsilon_t{=}1.0$ | 0.4803 | 0.4819 | 0.4754 | 0.4976 | 0.4907 | 0.4819 |

- **The doubling is real but happens at $C{=}16$, not $C{=}4$.** $C{=}1\to16$ at
  $\epsilon_t{=}0.1$ takes MITM from $0.1211$ to $0.2537$, $+0.133$
  (Wilcoxon $p=0.023$, 7/10 signs, $d_z=0.95$).
- **The paper's specific "$C{=}1\to4$ nearly doubles MITM F1" is withdrawn.** At
  10 seeds that change gives $0.1211\to0.1687$, $+0.048$, not the $+0.121$
  measured at 3 seeds in the full-data regime.
- MITM at $\epsilon_t{=}0.1$ is nearly extinguished at $C{=}128$ ($0.0157$),
  consistent with §4: large $C$ under tight privacy is where the rare class dies.
- Away from $\epsilon_t{=}0.1$, MITM is insensitive to $C$ (all values
  $0.44$–$0.51$), so the rare-class story belongs specifically to the tight-budget
  regime.

---

## 6. Claims withdrawn in this item

Adding to the four already withdrawn (the 13:1 ratio, the $C{=}16$ interior
optimum, the adaptive-clipping framing, the blurred regime reporting):

5. **"An interior optimum at $C{=}8$ recovers $0.032$ macro-F1 under privacy."**
   Measured at 10 seeds: $+0.013$ to $+0.019$, Holm $p=0.055$. Not separable.
6. **"The optimum shrinks from 16 to 8 to 4 as the budget tightens."** No level
   has a separable optimum.
7. **"Every reported optimum is interior"** (§5.3 of the draft). True of the
   argmax positions, but vacuous, since none is separable from its neighbours.
8. **"Tuning $C$ from 1 to 4 nearly doubles MITM F1 at $\epsilon_t{=}0.1$."** The
   doubling requires $C{=}16$.
9. **My P3-A statement that NoDP is "MONOTONE out to the tested bound."** It
   rises then plateaus over $[32,128]$; $C{=}64$ is separated from $C\le16$ but
   not from $32$ or $128$.

---

## 7. Recommendation for B2, and why I am stopping

The stop condition is met: the declared $C$ moved (NoDP $16\to64$;
$\epsilon_t{=}0.1$ $4\to16$) and no level yields an optimum.

**Recommended for B2 and for all downstream DP work: $C=8$, declared as a choice
within an unresolved range rather than as an optimum.** Grounds:

- it is the validation argmax at $\epsilon_t\in\{0.5,1.0\}$ and the test argmax
  at $\epsilon_t=0.1$;
- it lies inside the unresolved set at every level, so no level is being given a
  value the data rejects;
- it sits well below the region ($C\ge32$) that is demonstrably harmful under
  privacy at every budget;
- keeping one value across DP levels avoids confounding a $C$ change with an
  $\epsilon_t$ change in the allocation study (P4).

**For the non-private reference, no clipped $C$ should be declared.** The
unclipped run remains the correct non-private ceiling, as P3-A concluded; the
NoDP column is reported as a curve with a plateau, not as an optimum.

I have not started B2. The alternative — running B2 at the per-level argmax
$\{64, 16, 8, 8\}$ — would make the optimizer comparison at NoDP happen at a $C$
that is harmful under privacy and would confound $C$ with $\epsilon_t$; I think
$C{=}8$ throughout is better, but it is a judgement call inside an unresolved
range and it changes what B2 measures, so it should be yours.
