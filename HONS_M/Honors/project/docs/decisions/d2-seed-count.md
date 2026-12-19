# D2 — Twelve seeds, chosen from the test's power floor

**Status:** pre-registered. The seed count was derived from the test before the
extension was run.

## The arithmetic

For the exact two-sided Wilcoxon signed-rank test, all `2^n` sign assignments are
equally likely under the null, and the two most extreme are the all-positive and
all-negative ones. The smallest attainable p-value is therefore

    p_min = 2 * 2^-n = 2^-(n-1)

This is a property of the test, not of the effect. No effect of any magnitude can
produce a p below it.

| n | p floor | largest Holm family that can reject at alpha = 0.05 |
|---|---|---|
| 3 | 0.250000 | 0 |
| 5 | 0.062500 | 0 |
| 10 | 0.001953 | 25 |
| **12** | **0.000488** | **102** |
| 15 | 0.000061 | 819 |

Computed by `experiments/seeds.py`, which is also the single definition of the
seed list.

## Consequences

**At three seeds nothing is establishable.** The floor is 0.25. A three-seed
study cannot make a distribution-free claim at any effect size. Three seeds is
nonetheless common in this literature, and the paper reports this as a result.

**At ten seeds the family size is a hard ceiling.** The floor is 0.00195, so Holm
can reject only while the family holds at most 25 tests. This was hit directly:
correcting over 27 exploratory comparisons made all 27 fail, including effects
with `d_z > 11` and unanimous sign agreement. That is arithmetic, not evidence,
and it is the reason for D3.

**Twelve seeds was chosen as insurance.** It lifts the ceiling from 25 to 102, so
the family size stops being the binding constraint on what may be asserted.

## The seed list

    [42, 123, 456, 789, 2024, 1011, 1213, 1415, 1617, 1819, 2021, 2223]

Order is the order of introduction and must not be sorted. The first ten are the
original set; `2021` and `2223` were added for the extension and were fixed before
any of their results were seen.

This list lives in exactly one place, `experiments/seeds.py`. It was previously a
literal in three analysis scripts that had to stay identical, and paired tests
over different seed sets are not paired — a drift in any one of them would have
broken every test in the paper silently.

## Why the extension was cheap

Runs are keyed by `(tag, seed)` and stored one artifact per run, and a run is
skipped when its artifact exists. Extending the seed set therefore executes only
the missing cells. This is only valid because the code changes made during the
study were verified not to disturb the RNG stream: four stored runs were
re-executed under the current code and reproduced **bit-identically**, matching to
seventeen significant digits across twelve per-round scalars over fifty rounds
(`docs/audits/p3_repro_check.md`). Without that check the ten existing seeds could
not have been composed with the two new ones.
