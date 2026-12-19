# Decisions

Every methodological choice that could have gone another way, what it was, and
why. Written because the constant register
(`docs/audits/p3_constant_register.md`) found that the two most consequential
values in the pipeline had been inherited through four rebuilds with no record of
anyone deciding them — the clipping norm and the seed count. A register catches
the constants; this catches the reasoning.

Rules that were fixed **before** the corresponding results were inspected are
marked *pre-registered*. That distinction matters: a rule chosen after seeing the
data is not a rule.

| # | Decision | Status |
|---|---|---|
| [D1](d1-clipping-norm.md) | `C = 8.0` for every private run, reported as a choice inside an unresolved range | pre-registered |
| [D2](d2-seed-count.md) | Twelve seeds, chosen from the Wilcoxon floor rather than convention | pre-registered |
| [D3](d3-correction-family.md) | The Holm family is the set of claims the paper asserts, not everything examined | pre-registered |
| [D4](d4-data-regimes.md) | Two data regimes, 85% for selection and 100% for attribution, never mixed unlabelled | pre-registered |
| [D5](d5-delta.md) | `delta = 1e-6` primary; `z` deliberately not recalibrated | post hoc, argued |
| [D6](d6-withdrawn-claims.md) | Every claim withdrawn, with what replaced it | running record |
| [D7](d7-dropped-experiments.md) | Experiments deliberately not run, and what is scoped as a limitation instead | running record |
| [D8](d8-generated-assets.md) | No number in the paper is typed by hand | pre-registered |
