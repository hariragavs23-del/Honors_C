# Direction, Not Location — clipping norm sign reversal in DP federated IDS

Code, artifacts and paper source for a study of differentially private federated
learning for industrial-IoT intrusion detection on Edge-IIoTset.

The result: **the gradient clipping norm `C` reverses the sign of its effect
across the privacy boundary.** Raising `C` from 1 to 64 improves macro-F1 without
privacy, with every seed agreeing; the same increase harms macro-F1 at every
private budget, with no seed dissenting. `C` is unusual in setting two things at
once — the clipping bias, and the noise scale through `sigma = zC` — so whether
raising it helps cannot be settled without fixing the budget.

A second interaction points the same way: the Adam-versus-SGD ranking is a
property of the pair `(optimizer, C)`, not of privacy. We reached the opposite
conclusion in an earlier phase from a comparison run entirely at `C = 1`, and the
paper says so. That episode is what the paper is about.

Paper: `paper/icsca2027.tex` → `paper/icsca2027.pdf` (ACM sigconf, ICSCA 2027).

---

## Read this first

| Question | File |
|---|---|
| What was measured, phase by phase | `docs/reports/` |
| What was decided, and why | `docs/decisions/README.md` |
| Which claims were withdrawn | `docs/decisions/d6-withdrawn-claims.md` |
| Which constants were never examined | `docs/audits/p3_constant_register.md` |
| Is any of it reproducible | `docs/audits/p3_repro_check.md` |
| Why the old drafts disagree with the paper | `docs/archive/README.md` |

---

## Layout

    paper/                  the submission
      icsca2027.tex           the only current paper source
      references.bib          25 entries
      figures/                GENERATED (except fig_architecture.tex, TikZ, hand-written)
      tables/                 GENERATED, including generated_constants.tex
    experiments/            all live code
    federated/  privacy/    training core and DP primitives
    data/                   dataset preparation and the class map
    results/                artifacts: .csv and .json only
      tables/v3/              current pipeline
        p3_runs/                one JSON per (configuration, seed)
      tables/v2/              superseded pipeline, preserved
      tables/archive_uncalibrated_sigma/   runs from before the sigma defect was fixed
    docs/
      reports/                what was measured, per phase
      decisions/              what was decided, and why
      audits/                 register, reproducibility, references, search-privacy cost
      archive/                superseded drafts, notes and scripts — see its README
    baselines/  evaluation/  reinforcement/  models/  config/  utils/  logs/

**Organising rule:** machine-readable artifacts (`.csv`, `.json`) stay under
`results/`, where the analysis code reads them. Human-readable reports (`.md`)
live under `docs/`, where a reader looks. Anything under `docs/archive/` is stale
by definition.

---

## Rebuilding the paper

Nothing in the paper is typed by hand — see
`docs/decisions/d8-generated-assets.md`. Order matters, because each step
consumes the previous one's output:

    python experiments/verify_dpsgd_v2.py       # 48 numerical assertions; must pass first
    python experiments/p4_run_census.py         # counts runs from the artifacts
    python experiments/p3_search_privacy.py     # needs the census for K
    python experiments/emit_paper_assets.py     # writes figures/, tables/, macros

    cd paper
    pdflatex -interaction=nonstopmode icsca2027
    bibtex icsca2027
    pdflatex -interaction=nonstopmode icsca2027
    pdflatex -interaction=nonstopmode icsca2027

`emit_paper_assets.py` runs a `preflight()` that refuses to write anything if an
input series is empty. That exists because a string-comparison bug once emptied
three of the four columns of the main results table and the document still
compiled without a warning.

## Re-running the experiments

Runs are keyed `(tag, seed)` and stored one JSON per run under
`results/tables/v3/p3_runs/`. A run whose artifact exists is skipped, so any
script can be re-run to fill gaps without recomputing what is already there.

    python experiments/p3b_clipping_seeds10.py   # the C sweep, 9 norms x 4 budgets
    python experiments/p3b_optimizer_seeds10.py  # optimizer x budget at C = 8
    python experiments/p3b_optimizer_C1.py       # the same at C = 1
    python experiments/p3b_signflip_table.py     # the sign-reversal family
    python experiments/p3b_claims_audit.py       # every asserted claim, Holm-corrected

The seed list is defined once, in `experiments/seeds.py`. It was previously
duplicated across three scripts; paired tests over different seed sets are not
paired, so a drift in any one of them would have broken every test silently.

The `_seeds10` suffix on two of those filenames is historical and is **not** the
seed count. The count is whatever `experiments/seeds.py` says — currently twelve —
and every heading those scripts print reads it from there rather than stating a
literal, so a run's output cannot be mislabelled. The filenames are left alone
because the result CSVs are named after them and renaming would orphan the
artifacts.

`experiments/p3_clipping_persistence.py` **must not be run.** The claim it was
written to test has been withdrawn instead; see
`docs/decisions/d7-dropped-experiments.md`. The script is kept so the design is on
record.

`experiments/emit_v3_paper_assets.py` is superseded by
`experiments/emit_paper_assets.py` and targets the archived draft.

---

## What this study does not show

Stated here because it is easier to find than in Section 6.3.

- **No locatable optimum for `C` at any privacy level.** No arg max is separable
  from both of its ladder neighbours. We report usable ranges, and the declared
  `C = 8` is a choice inside an unresolved range, never an optimum.
- **The penalty for keeping the conventional `C = 1` is real but small, and it is
  the least stable finding here.** It is separably worse than the arg max at
  `eps_t >= 0.5` by 0.012 to 0.017 macro-F1, and not separable at `eps_t = 0.1`.
  This reversed when the seed set went from ten to twelve, so treat it as the
  first thing to re-test. The actionable error remains choosing a norm too
  large, which costs about four times as much.
- **One dataset.** Whether the sign reversal transfers to other
  intrusion-detection corpora is untested, and is the most important open question
  left. CICIDS-2017 data is in the tree but the second-dataset study was not run.
- **`beta_2` was never swept.** Every optimizer result is scoped to Adam at
  `beta_2 = 0.999`. It is the most consequential untested setting in the paper.
- **`q` was held fixed at 0.05.** Deliberate, but every reported epsilon is
  conditional on it.
- **The hyperparameter search is not privacy-accounted.** The reported epsilon
  covers a single training run. Naive composition over the private candidate runs
  is two orders of magnitude larger, and is reported separately.

At three seeds the exact two-sided Wilcoxon test has a p-value floor of 0.25, so
no distribution-free claim of any effect size is possible. Several of this
project's own earlier conclusions were three-seed results and did not survive.

---

## Environment

    python -m pip install -r requirements.txt

Python 3.11. `venv/` in this tree is broken; the scripts were run against the
system interpreter. LaTeX builds need `acmart.cls` and `ACM-Reference-Format.bst`
(both ship with a full MiKTeX or TeX Live), plus `tikz`, `pgfplots`, `libertine`,
`algorithm`, `algpseudocode` and `array`.

## Datasets

Edge-IIoTset and CICIDS-2017 are not redistributed here. See `data/` for the
preparation code and the expected paths.

One caution, because it affects how published numbers on Edge-IIoTset should be
read: a known serialisation artifact lets a distributed preprocessing recipe
separate attack from normal traffic at accuracy 1.0000 through the spelling of a
placeholder for an absent protocol field. Our features were screened for it rather
than assumed clean — over all 157,800 rows the best single feature and threshold
reaches 0.8781 accuracy against a 0.8460 majority-class base rate, and the highest
balanced accuracy from any single feature on any one-versus-rest target is 0.8201.
Consistently, our tuned centralized random forest reaches 0.9347, close to the
leakage-free reference and well below the published cluster above 99%.
