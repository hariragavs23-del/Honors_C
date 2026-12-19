# Reports — what was measured, phase by phase

Each report is the record of one phase: what was run, what came out, and which
earlier claims it broke. Read in order they are also the history of the study.

Where a report disagrees with `paper/icsca2027.tex`, the paper is later and wins.
The reports are not retrofitted; a superseded conclusion is left in place with a
note, because the record of what was believed when is the point.

| Report | Phase | What it established |
|---|---|---|
| `p1_report.md` | P1 | The centralized ceiling. Fifteen runs, no DP. Gives the reference every federated number is read against, in place of the published Edge-IIoTset accuracies above 99% that a serialisation artifact inflates. |
| `p2_report.md` | P2 | Optimizer, learning-rate and step-budget sweeps at `C = 1`, three seeds. Produced the "optimizer ranking inverts with privacy" claim that phase B2 later withdrew — it was measured entirely at one clipping norm. |
| `p2_5_report.md` | P2.5 | Per-example gradient-norm distribution, the clipping sweep, the retuned centralized comparison, and the first withdrawal (the 13:1 clipping-versus-noise ratio, an apples-to-oranges comparison). Also the 48-check verification suite. |
| `p3_itemA_report.md` | P3-A | Re-ranked every configuration on a validation shard instead of the test set, and found the two rankings agree (Spearman 0.9968, arg max over `C` agrees at all four budgets). Withdrew the non-private interior optimum at `C = 16`. |
| `p3b_report.md` | P3-B1 | The clipping sweep at ten seeds with boundary closure. The central negative result: no privacy level has an arg max separable from both neighbours. Five further withdrawals. |
| `p3b_report_B2B3.md` | P3-B2/B3 | The optimizer comparison at `C = 8` and at `C = 1`. Withdrew the inversion claim and replaced it with the `(optimizer, C)` interaction that the paper now leads with. Three further withdrawals, and the proposed titles. |

## Related

- `../decisions/d6-withdrawn-claims.md` collects all thirteen withdrawals in one
  place, each with the claim that replaced it.
- `../audits/` holds the instruments rather than the findings: the constant
  register, the reproducibility determination, the reference audit, and the
  privacy cost of the search itself.
