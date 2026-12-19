# D3 — The Holm family is the set of claims the paper asserts

**Status:** pre-registered. The rule was written down before the corrected
p-values were looked at.

## The problem

Correcting over every comparison examined during an exploratory study is not
conservative, it is degenerate. At ten seeds the exact Wilcoxon floor is 0.00195
(D2), so a family of 27 comparisons needs `27 * 0.00195 = 0.0527 > 0.05` before
any effect size is considered. Correcting over 27 exploratory comparisons made
**all 27 fail**, including effects with `d_z > 11` and unanimous sign agreement
across every seed. Nothing was learned from that; the family size alone decided
it.

## The rule

> The correction family is the set of comparisons the paper **asserts**.
> Comparisons reported as unresolved, and re-tests of claims already withdrawn,
> carry uncorrected p-values, are labelled as uncorrected, and are excluded from
> the family.

The justification is directional and worth stating precisely: correcting for
tests one does not assert costs power on the ones one does, and buys no protection
against anything, because an unasserted comparison cannot be a false claim.

## What this does and does not license

It does **not** license choosing the family after seeing which comparisons
survive. The rule was fixed first, and the resulting family is published in full
as Table 5 of the paper (`tab_audit.tex`), one row per asserted claim with its
paired test, effect size, per-seed sign agreement and Holm-adjusted p. A reader
can recount the family and re-derive every adjustment.

The asserted family currently holds 14 comparisons. At twelve seeds the ceiling
is 102, so the correction is not near its binding constraint.

## Separate families, and why that is not family-shopping

The sign-reversal comparisons are corrected within their own family of nine
(`tab_sign.tex`), separately from the paper-wide family. This is legitimate only
because the split was declared in advance and the two families answer different
questions; it would be family-shopping if a comparison were moved between them
after its p-value was seen. No comparison was. The MITM and `C = 1` comparisons
live in the paper-wide family, not the sign-reversal one.

## Claims to which no correction applies

Some claims are not statistical and no survival ratio should be applied to them:

- the closed-form client-level noise prediction agreeing with measurement to four
  significant figures;
- the ghost-clipping norms matching a reference implementation to `4e-8`;
- the accounting corrections (max-over-clients rather than sum);
- the `delta` conversion, which is an exact recomputation;
- the single-feature leakage screen, which is exhaustive over the full dataset;
- the bit-identity determination;
- the validation/test rank-agreement correlation.

These are exact identities, exhaustive measurements or correlations. There is no
sampling distribution for a test to address, and reporting them alongside
corrected p-values would imply one exists.
