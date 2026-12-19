# D7 — Experiments deliberately not run

**Status:** running record.

Each entry states what was not run, why, and what the paper says instead. The rule
is that an unrun experiment becomes a stated limitation, never an implied result.

---

## Clipping persistence (`p3_clipping_persistence.py`)

**What it would have tested:** whether the *same* examples stay in the clipped set
across rounds, which is the mechanism behind the mean/median separation in
Section 5.5.

**Why dropped:** directive. The causal claim it would have supported was withdrawn
rather than tested, because at this stage of the schedule opening a new
experimental question is a worse risk than scoping it.

**The script exists and must not be run.** It is kept so the design is on record.

**What the paper says instead:** the distributional effect is reported as
measured — the mean-to-median ratio grows from 5.7 to 93.6 under clipping against
1.4 to 4.9 unclipped — and the persistence explanation is stated explicitly as a
hypothesis, with the reason it is untested: we did not track individual examples
across rounds, and the same marginal pattern could arise with clipping membership
churning freely. This appears both in Section 5.5 and in the limitations.

## `beta_2` sweep for Adam

**What it would have tested:** whether the finding that SGD degrades faster than
Adam as `C` grows is a property of the optimizer families or of
`beta_2 = 0.999`.

**Why not run:** out of budget. It is the most consequential untested setting in
the paper, because `beta_2` controls how much of the *noised* gradient accumulates
into the second-moment estimate — under DP that estimate is built from gradients
with `N(0, z^2 C^2 I)` added, and a smaller `beta_2` forgets the noise faster.

**What the paper says instead:** every optimizer result is explicitly scoped to
Adam at `beta_2 = 0.999`, the mechanism is offered as interpretation rather than
measurement, and the limitation names `beta_2` as the parameter that would control
it. The register marks it as the most under-examined axis in the study.

## A second dataset (CICIDS-2017)

**Why not run:** approximately 11 hours of compute (480k rows, ~300 s per run, 132
runs). It did not fit the schedule.

**What the paper says instead:** one dataset is named as a limitation, and whether
the sign reversal transfers to other intrusion-detection corpora, with different
features and class balance, is named as *the most important open question left by
this work*. The title was chosen partly on these grounds: a broader framing was
rejected because it implies transfer that was not measured.

## The crossover budget (`eps_t` in {2, 5, 10})

**What it would have tested:** where, as the budget loosens, the private curve
meets the non-private one — the point at which the sign reversal must vanish.

**Why not run:** roughly 60 runs, and it did not fit.

**What the paper says instead:** nothing. The reversal is reported at the three
budgets measured, with no extrapolation to looser ones. There is no claim about
where the crossover lies.

## Sweeping the sampling rate `q`

**Why not run:** deliberate, not merely unaffordable. Holding `q = 0.05` fixed
keeps the expected batch size and the accounting comparable across budgets, which
is what makes the cross-budget comparisons interpretable.

**What the paper says instead:** `q` sets both the batch size and the subsampling
amplification, so every reported epsilon is conditional on it. Stated in the
limitations.

## Client-level DP at realistic scale

**Why not run:** the requirement `N >~ z^2 d` with `d = 52,485` means about
1.8e5 clients at `eps = 9.68` and 1.3e7 at `eps = 1.0`. Not runnable here.

**What the paper says instead:** this is reported as a measured negative result
rather than a gap. The closed-form noise prediction was verified against
measurement to four significant figures at ten clients (predicted global update
norm 134.03, measured 134.01), and the conclusion drawn is scoping: client-level
DP-FedAvg is a mechanism for cross-device federations with 1e5 to 1e6
participants, not for cross-silo industrial deployments with ten.

## Recalibrating `z` at `delta = 1e-6`

**Why not run:** see D5. It would require re-running every experiment to move a
reported bound by about a tenth, with no change to any ordering.
