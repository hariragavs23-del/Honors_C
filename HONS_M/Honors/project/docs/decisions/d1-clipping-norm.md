# D1 — The clipping norm for the private runs is `C = 8.0`

**Status:** pre-registered. The rule below was stated before the sweep's
significance tests were run.

## Rule

> Report an arg max as an optimum only if a paired test separates it from both of
> its ladder neighbours. Where it does not, report a usable range and state the
> declared value as a choice inside that range.

## What the data said

The sweep (`docs/reports/p3b_report.md`, Table 1 of the paper) covers
`C in {0.5, 1, 2, 4, 8, 16, 32, 64, 128}` at four privacy levels. Boundary
closure was applied first, so every level's arg max is interior to the ladder and
no reported extremum sits at an untested edge.

At twelve seeds, with paired Wilcoxon tests and a within-level Holm correction,
**no arg max is separable from both of its neighbours at any privacy level.** The
sets of `C` not separable from the arg max are large:

| level | arg max | not separable from the arg max |
|---|---|---|
| NoDP | 64 | 32, 128 |
| eps_t = 0.1 | 16 | 0.5, 1, 2, 4, 8, 32 |
| eps_t = 0.5 | 8 | 2, 4, 16 |
| eps_t = 1.0 | 8 | 2, 4, 16 |

So there is no optimum to report. The usable ranges are `C in [2, 16]` at
`eps_t >= 0.5` and `C in [0.5, 32]` at `eps_t = 0.1`.

## The decision

The private runs need one value. `C = 8.0` is used at every privacy level, and is
described everywhere in the paper as *a choice inside a statistically unresolved
range, selected for comparability across budgets* — never as an optimum.

## What was rejected, and why

**Per-level arg max, `{64, 16, 8, 8}`.** Rejected. Using a different `C` at each
privacy level confounds `C` with `eps_t`: any difference between two levels would
then be attributable to either variable, which destroys exactly the comparison
the paper exists to make. Holding `C` fixed across levels is what makes "the
effect of `C` reverses sign across the privacy boundary" a statement about `C`.

**Keeping the conventional `C = 1`.** Rejected as the primary private setting, and
the reason is stronger at twelve seeds than it was at ten. This is the one place
in the study where the extra two seeds changed a conclusion, so both states are
recorded.

At ten seeds `C = 1` was not separably worse than the arg max at any private
budget (within-level Holm `p` of 0.137, 0.148 and 0.055 at
`eps_t = 0.1, 0.5, 1.0`), and the paper said so.

At twelve seeds it is separably worse at two of the three:

| level | diff vs arg max | within-level Holm p | separated | in the unresolved set? |
|---|---|---|---|---|
| NoDP | -0.0561 | 0.0039 | yes | no |
| eps_t = 0.1 | -0.0184 | 0.2559 | no | **yes** |
| eps_t = 0.5 | -0.0117 | 0.0049 | yes | no |
| eps_t = 1.0 | -0.0173 | 0.0137 | yes | no |

Validation-scored, 85% regime, paired over the twelve seeds.

Two things keep this in proportion, and the paper states both:

1. **The margin is small.** 0.012 to 0.017 macro-F1 — roughly a quarter of the
   0.044 to 0.091 that an over-large norm costs, and an order of magnitude below
   the 0.032 an earlier draft claimed for the same move (withdrawal 5 in D6).
2. **It names no replacement.** The arg max is still not separable from its
   neighbours, so the supported statement is that `C = 1` sits *below* the usable
   range at `eps_t >= 0.5`, not that any particular larger value is optimal.

The paper flags this as the least stable finding it contains, precisely because it
is two seeds old.

## Consequence for the non-private arm

The non-private reference is run **unclipped**, not at `C = 8`, because
Section 5.1 locates no non-private optimum and unclipped is the honest ceiling.
That introduced a second variable, which is treated as a measured result rather
than hidden: at `C = 8` SGD `lr = 2.0` trains stably, unclipped it diverges to
NaN in every one of twelve seeds. The optimizer comparison is therefore reported
at constant `C = 8` across NoDP -> 1.0 -> 0.5 -> 0.1 as the primary test, with
the unclipped arm as a clearly labelled secondary reference.
