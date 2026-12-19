# D5 — `delta = 1e-6` is primary, and `z` is deliberately not recalibrated

**Status:** post hoc. The defect was found after the runs existed. The decision is
argued rather than pre-registered, and the argument is below.

## The defect

The conventional requirement is `delta << 1/n`. At `delta >= 1/n` a mechanism can
satisfy `(epsilon, delta)`-DP while permitting a few records to leak outright, so
the bound stops meaning what it is usually taken to mean.

For `n = 126,237` training examples, `1/n = 7.92e-6`. The `delta = 1e-5` used in
comparable work — **and in our own earlier pipelines** — therefore *exceeds*
`1/n`. Every epsilon previously reported at `delta = 1e-5` was quoted at a delta
too large for the dataset.

## What changed and what did not

Two things must not be conflated:

1. **The noise multiplier `z` was calibrated so each round's composed cost equals
   `eps_t` at `delta = 1e-5`.** The `eps_t` labels are therefore *nominal at that
   delta*, and they are unchanged. Every table says so.
2. **The cumulative epsilon is recomputed at `delta = 1e-6`.** This is exact and
   needs no retraining, because Renyi composition is delta-independent and only
   the final RDP-to-DP conversion uses delta. The paper reports `delta = 1e-6` as
   primary and tabulates four values of delta in Appendix A.

The inflation is 1.07x to 1.13x across every budget. It changes no utility number
and no ordering.

## Why `z` is not recalibrated

Recalibrating `z` at `delta = 1e-6` would change the noise actually injected, so
every experiment in the paper would have to be re-run — roughly 900 runs and 22
hours of compute — to move a reported bound by about a tenth. The ordering of
every comparison is unaffected because the change is a monotone rescaling applied
identically to all arms.

The cost of not recalibrating is stated plainly rather than hidden: the reported
epsilon is exact at `delta = 1e-6`, and the `eps_t` labels are nominal at
`delta = 1e-5`. A reader who needs `z` calibrated at `1e-6` needs different runs,
and the paper says so.

## What this does not fix

`delta = 1e-6` is still only 8x below `1/n`. That is conventional and defensible
but not generous. The delta table gives `1e-7` as well, so a reader who wants a
stricter bound can read it off.
