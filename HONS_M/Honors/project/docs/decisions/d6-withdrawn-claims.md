# D6 — Every claim withdrawn, and what replaced it

**Status:** running record. Appended to whenever a claim fails a re-test.

The rule this record enforces: *where a claim fails, write the weaker supported
claim; never keep the claim and add a caveat.* A caveat leaves the original
sentence in the reader's head. Thirteen claims have been withdrawn.

None of these were caught by the verification suite, because none is an
implementation defect. Every one is a claim that the evidence did not carry.

---

## 1. "Clipping outcosts noise 13:1"

**Was:** clipping cost 13x more macro-F1 than noise at `eps_t = 1.0`.

**Why it failed:** apples to oranges. The clipping term was measured against an
unclipped baseline while the noise term was measured at a fixed `C`, so the two
legs of the ratio were not comparable quantities.

**Replaced by:** the clipping norm is a first-order hyperparameter for private
federated learning, with the two costs reported separately and each against its
own control.

## 2. "The best `C` shrinks from 16 (non-private) to 8 to 4 as the budget tightens"

**Was:** a monotone shift of the optimum with the privacy budget, in the abstract.

**Why it failed:** no privacy level has an arg max separable from both of its
ladder neighbours, so there is no optimum to shift (D1).

**Replaced by:** usable ranges, and the directional claim that a norm chosen
*without* privacy in mind is a bad choice under privacy.

## 3. The adaptive-clipping framing

**Was:** implied that siting `C` from gradient statistics was an open problem this
work opened.

**Why it failed:** it is established work. Andrew et al. state the problem
directly and estimate a quantile of the client update-norm distribution online;
several later methods set thresholds from norm statistics.

**Replaced by:** an explicit statement that we claim no novelty there, and a
narrower contribution — that the *sign* of the `C` effect depends on the budget,
which no rule driven by gradient statistics alone can capture, since `sigma = zC`
makes the cost of a given `C` a function of `z`. We also note that those methods
operate on *client update* norms under *client-level* DP, a different quantity
from our per-example gradient norms, so our measurements say nothing about how
they behave.

## 4. The blurred regime reporting

**Was:** utility numbers from the 85% and 100% regimes reported in the same
columns without labels.

**Why it failed:** the regimes differ by one to two utility points, so an
unlabelled mix can manufacture or hide an effect of that size.

**Replaced by:** D4. Every table states its regime.

## 5. "An interior optimum at `C = 8` recovers 0.032 macro-F1 under privacy"

**Why it failed:** at twelve seeds the gain from `C = 1` to `C = 8` is +0.013 to
+0.019 with Holm `p = 0.055` at best. Not separable.

**Replaced by:** the explicit negative result that `C = 1` is not shown to be
wrong under privacy.

## 6. "The optimum shrinks from 16 to 8 to 4 as the budget tightens"

Same failure as claim 2, in Section 5.4 of the earlier draft. Withdrawn with it.

## 7. "Every reported optimum is interior"

**Why it failed:** true of the arg max *positions*, and therefore vacuous, since
none of them is separable from its neighbours. Reporting interiority as
reassurance implies the extremum is real.

**Replaced by:** boundary closure is reported as a procedure that was applied, not
as evidence that an optimum exists.

## 8. "Tuning `C` from 1 to 4 nearly doubles MITM F1 at `eps_t = 0.1`"

**Why it failed:** at twelve seeds that move gives 0.1211 -> 0.1687. The
near-doubling needs `C = 16`, and even then it does not survive correction across
the asserted family.

**Replaced by:** the `C = 1 -> 16` figure reported with an uncorrected p and
labelled unconfirmed.

## 9. "The non-private curve is monotone out to the tested bound"

**Why it failed:** it rises and then plateaus over `[32, 128]`. `C = 64` is
separated from `C <= 16` but not from 32 or 128.

**Replaced by:** rises to a plateau. This was my own reading in an earlier phase,
withdrawn on the same terms as anyone else's.

## 10. "The optimizer ranking inverts across the privacy spectrum"

**Why it failed:** the comparison was run entirely at `C = 1`. At the declared
`C = 8` Adam wins at every privacy level. This is the paper's central cautionary
example — an interaction misread as a main effect, made by us, inside a pipeline
that had a 48-assertion verification suite, exact accounting and per-seed
artifacts. None of that machinery helps, because the error is a design choice, not
a defect.

**Replaced by:** the optimizer ranking is a property of the pair
`(optimizer, C)`, not of privacy.

## 11. "SGD `lr = 0.5` beats Adam at `eps_t = 1.0`"

**Why it failed:** a three-seed result. At twelve seeds it is -0.0019 with signs
split and `p = 0.557`. A tie.

**Replaced by:** reported as a tie at `eps_t` in {0.1, 1.0} at `C = 1`.

## 12. "`C` is the single most valuable knob for rare classes"

**Why it failed:** the MITM gain is confined to `eps_t = 0.1` and does not survive
correction. At `eps_t >= 0.5` and without privacy, MITM is flat in `C`
(0.44 to 0.51 across the whole ladder).

**Replaced by:** a budget-confined, unconfirmed rare-class effect, plus the
observation that MITM should be read against its measured ceiling of 0.5212 rather
than against 1.0.

## 13. "The median falls two orders of magnitude while the mean rises, and the unclipped run shows no such split"

**Why it failed:** both halves are wrong as stated. Under clipping at `C = 1` the
median falls by a factor of 20 (1.5550 -> 0.0770), which is 1.3 orders of
magnitude, not two. The mean *falls* over the whole run (8.898 -> 7.203); it rises
only from round 5 (4.994) onward. And the unclipped run does separate — its
mean-to-median ratio grows from 1.4 to 4.9 — just far less than the clipped run's
5.7 to 93.6.

**Replaced by:** the mean-to-median ratio, stated with both trajectories, and the
claim that the separation is about nineteen times larger under clipping rather
than absent without it. The figure now prints both ratios so the claim is visible
in the panel that supports it.

---

## Corrections that are not withdrawals

**"SGD `lr = 2.0` is the best SGD configuration without privacy (macro-F1
0.6890)"** — measured at `C = 1`. The claim stands, but it was unlabelled, and the
same configuration diverges to NaN in every one of twelve seeds when run
unclipped. Every non-private SGD number now carries its `C`.

**Two failures of SGD `lr = 2.0` that must not be conflated.** The unclipped
divergence is an optimisation failure with non-finite update norms and no noise
involved. The collapse at `eps_t = 0.1` is a noise-driven failure with finite
update norms throughout (0.3866 -> 0.0902 at `C = 8`), which is exactly why a
NaN-based divergence check does not catch it.

---

## Amendment: one withdrawal partially reinstated at twelve seeds

Claim 5 — *"An interior optimum at `C = 8` recovers 0.032 macro-F1 under
privacy"* — was withdrawn at ten seeds because the gain was +0.013 to +0.019 with
a within-level Holm `p` no better than 0.055. At twelve seeds the same comparison
separates at two of the three private budgets:

| level | diff vs arg max | within-level Holm p | separated |
|---|---|---|---|
| eps_t = 0.1 | -0.0184 | 0.2559 | no |
| eps_t = 0.5 | -0.0117 | 0.0049 | yes |
| eps_t = 1.0 | -0.0173 | 0.0137 | yes |

So a weaker version of the claim now holds: **moving off `C = 1` helps at
`eps_t >= 0.5` by 0.012 to 0.017 macro-F1, and is not distinguishable from no
change at `eps_t = 0.1`.**

The withdrawal of the original sentence stands. What was claimed was 0.032 at all
private budgets; what is supported is 0.012 to 0.017 at two of three — a quarter
of the magnitude and two-thirds of the coverage. Recording it as "reinstated"
without those numbers would be the same error in the other direction.

Three things follow, and the paper says all three:

- It is the **least stable finding** in the study. It reversed on two seeds. A
  reader should treat it as the first thing to re-test.
- It names **no replacement value**, because the arg max is still not separable
  from its neighbours. The supported statement is that `C = 1` sits below the
  usable range at `eps_t >= 0.5`.
- The **actionable error is still choosing a norm too large**, which costs 0.044
  to 0.091 — about four times more than keeping the conventional one.

This is also the reason D2 exists. The seed count was raised as insurance against
exactly this: a conclusion sitting close enough to the separability threshold that
the family size, not the effect, decides it.
