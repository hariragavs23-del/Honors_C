# P3 item A3 — Regeneration list

The declared configuration changed (see `p3_itemA_report.md`), so this is the
complete list of what must be regenerated before `ICSCA2027_v3.tex` is a
publishable draft. **Nothing in this list has been regenerated.** Awaiting
instruction.

Two independent causes of invalidation, kept separate because they have
different remedies:

- **(C)** the clipping-norm declaration is unresolved — $C\in\{4,8\}$ both
  defensible, and there is no non-private optimum at all;
- **(S)** the seed count is inadequate — 3 seeds, and with Holm correction over
  the 21 claims audited in `p3_paired_tests.csv` only 2 survive at
  $\alpha{=}0.05$.

(S) affects far more of the paper than (C) and is the larger problem.

---

## 1. Claims that must be withdrawn or rewritten

| # | location | current claim | required change | cause |
|---|---|---|---|---|
| 1 | Abstract | "an interior optimum at $C{=}8$ recovers 0.032 macro-F1 under privacy" | $C{=}8$ is not established over $C{=}4$; quote the gain relative to $C{=}1$ for the $[2,8]$ region and give the 10-seed interval | C, S |
| 2 | Abstract | "the best $C$ shrinks from 16 (non-private) to 8 to 4 as the budget tightens" | **Withdraw.** Replace with: no interior optimum without privacy (monotone in $C$ to the unclipped ceiling); an interior optimum appears under privacy and is small ($C\in[2,8]$); the ordering across budgets is unresolved | C, S |
| 3 | Abstract | "clipping bias and Gaussian noise turn out to cost approximately the *same*" | Recompute at the resolved $C$ with 10 seeds. Currently Holm $p=0.68$ for the noise term and $0.38$ for the bias term | C, S |
| 4 | §1 Contributions, bullet 3 | "the best $C$ and the best optimizer both change with $\epsilon_t$" | The optimizer part survives (replicated on validation); the $C$ part must be restated as the interaction in A3.3, not as a moving argmax | C |
| 5 | §5.3 | "Every reported optimum is interior: the non-private optimum initially landed on the upper boundary at $C{=}16$, so the grid was extended to 32, which is worse" | **False.** State that extending to 64 and 128 shows monotone improvement and that no non-private optimum exists; explain why ($z{=}0 \Rightarrow$ cost is pure bias) | C |
| 6 | §5.3 | gains of $+0.0448$ / $+0.0315$ / $+0.0301$ / $+0.0263$ macro-F1 from $C{=}1$ to the tuned value | Recompute at 10 seeds; the NoDP figure must be quoted against the unclipped ceiling instead of $C{=}16$ | C, S |
| 7 | §5.4 | "The optimal $C$ shrinks monotonically as the budget tightens: 16, 8, 8, 4" | **Withdraw**, as item 2 | C, S |
| 8 | §5.4 | optimizer inversion, incl. "SGD wins by 0.0272 at $\epsilon_t{=}0.5$, consistent across all three paired seeds" | Direction replicated on validation and survives; but Holm $p=1.0$ at 3 seeds. Needs 10 seeds or restatement as descriptive | S |
| 9 | §5.5 | "tuning $C$ from 1 to 4 nearly doubles MITM F1" | Direction holds; Holm $p=1.0$, only 2/3 seeds same sign. Needs 10 seeds | S |
| 10 | §5.2 / §5.5 | the self-reinforcing clipping mechanism and the rare-class attribution | Untested — this is item C, not run | — |
| 11 | §7.1 | "comparable to the four points recoverable by tuning the clipping norm" | Recompute | C, S |
| 12 | §8 Conclusion | "an interior optimum, moving with the privacy budget" | Rewrite per item 2 | C, S |
| 13 | §4 Scale | "261 completed training runs" | Now 453 runs (192 added by P3) | — |
| 14 | §7.3 Limitations | test-split selection listed as the leading gap | **Now resolved and should be reported as a positive result**: validation and test agree, $\rho=0.9968$, argmax agrees 4/4. Replace with the two gaps that remain: seed count, and the search having no finite $\epsilon$ | — |

## 2. New material that must be added

| # | content | source |
|---|---|---|
| 15 | The validation-shard audit as a *result*: the selection was not optimistic, with $\rho$, $\tau$ and the 4/4 argmax agreement | `p3_search_privacy_cost.md` §5 |
| 16 | A search-privacy subsection: 453 runs, 198 of them non-private, no finite $\epsilon$ for the search, and the naive-composition figures (5.97 → 85.11 → 414.17 at $\epsilon_t{=}1.0$) | `p3_search_privacy_cost.md` |
| 17 | The paired-test table with effect sizes and Holm correction, and an explicit statement of how many claims survive | `p3_paired_tests.csv` |
| 18 | Reference corrections: 1 misattribution, 4 missing author lists, 1 wrong page range | `p3_reference_audit.md` §D1 |
| 19 | The rewritten literature framing on $C$ (the "nobody pulls this lever" claim is unsupportable) and the removal of the Andrew et al. comparison, which conflated client update norms with per-example gradient norms | `p3_reference_audit.md` §D3 |
| 20 | The single-feature leakage probe: our features do not carry Galal's artifact (max balanced accuracy 0.8201 vs 1.0000) | `p3_reference_audit.md` §D2 addendum |
| 21 | Checklist item on base rates for imbalanced targets | `p3_reference_audit.md` §D2 addendum |

Items 18–21 are already applied to `ICSCA2027_v3.tex`; 15–17 are not.

## 3. Tables to regenerate

| table | file | affected | why |
|---|---|---|---|
| 1 attribution ladder | `tab_ladder.tex` | **yes** | two rungs are "at tuned $C{=}8$"; both the rung values and the $\Delta$ decomposition move if $C$ changes. Needs 10 seeds |
| 2 gradient-norm distribution | `tab_gradnorm.tex` | no | a measurement at $C{=}1$ and unclipped; independent of the declaration |
| 3 clipping sweep | `tab_clipping.tex` | **yes** | must extend to $C{=}\{64,128\}$, drop the bold NoDP "optimum", and use 10 seeds at the DP levels |
| 4 bias/noise decomposition | `tab_decomposition.tex` | **yes** | same $C$ range and seed count; the "total is U-shaped at every budget" caption is false for NoDP |
| 5 optimizer sweep | `tab_optimizer.tex` | no for values, **yes for the bold** | values stand; the bolding asserts winners that Holm testing does not support |
| 6 centralized ceiling | `tab_centralized.tex` | no | independent of $C$ |

## 4. Figures to regenerate

| figure | file | affected | why |
|---|---|---|---|
| 1 attribution ladder | `fig3_attribution_ladder.pdf` | **yes** | mirrors Table 1 |
| 2 gradient norms | `fig2_gradient_norms.pdf` | no | but the annotated "$C{=}8$ (tuned)" line must be relabelled once $C$ is resolved |
| 3 clipping sweep (a) and (b) | `fig1_clipping_sweep.pdf` | **yes** | the star on the NoDP curve at $C{=}16$ must be removed (there is no optimum); $x$-axis extends to 128; panel (b) caption claim about a U-shape at every budget is wrong for NoDP |
| 4 optimizer inversion | `fig4_optimizer_inversion.pdf` | **yes, lightly** | the "best" / "tie" annotations must use the Holm-corrected paired tests rather than a 1-sd rule |
| 5 per-class vs $C$ | `fig5_per_class_vs_C.pdf` | **yes** | $x$-axis extends to 128; the MITM curve at $\epsilon_t{=}0.1$ needs the 10-seed values |

## 5. Reference values that change

The canonical reference ladder in `p2_5_report.md` §5 and in the paper:

| reference | current | status |
|---|---|---|
| Centralized RF | 0.9347 / 0.8558 | unchanged |
| Centralized MLP ceiling | 0.8655 / 0.7902 | unchanged |
| Federated NoDP unclipped, 10k steps | 0.8617 / 0.7918 | unchanged |
| Federated NoDP unclipped, 1k steps | 0.8385 / 0.7731 | unchanged; **now the correct non-private reference**, since no clipped NoDP optimum exists |
| Federated NoDP $C{=}16$, 1k steps | 0.8204 / 0.7581 | **no longer "the NoDP optimum"** — just a point on a monotone curve |
| Federated NoDP $C{=}8$, 1k steps | 0.7940 / 0.7320 | **provisional**; may become $C{=}4$ |
| Federated NoDP $C{=}1$, 1k steps | 0.7718 / 0.7134 | unchanged (the untuned reference) |

## 6. What does NOT need regenerating

Bounding the scope, so the cost is clear:

- the verified DP-SGD core and its 48 checks;
- the gradient-norm distribution measurement (Table 2, Fig 2 data);
- the centralized ceiling and its closed learning-rate grid (Table 6);
- the client-level DP-FedAvg negative result and its closed-form prediction;
- the training-budget and round/local-step-split results;
- Algorithms 1 and 2 (Algorithm 2's boundary-closure step should gain a note
  that an interior optimum must be *possible* before an argmax is treated as
  one);
- the validation shard itself, which is reusable as-is.

## 7. Estimated cost to regenerate

| work | runs | estimate |
|---|---|---|
| item B: 10 seeds, $C\in\{2,4,8,16\}$ × 3 DP levels (7 new seeds) | 84 | ~2.5 h |
| 10 seeds for the claims in items 3, 6, 8, 9 (unclipped ref, $C{=}1$, optimizer cells) | ~90 | ~2.7 h |
| item C: clipping-persistence probe, 2 arms × 3 seeds | 6 | ~0.3 h |
| regenerate assets, recompile, re-inspect pages | — | ~0.5 h |
| **total** | **~180** | **~6 h** |

The item-B run is a prerequisite for resolving $C$, so it should go first
regardless of how the rest is scoped.
