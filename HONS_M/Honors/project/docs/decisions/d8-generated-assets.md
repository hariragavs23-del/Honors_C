# D8 — No number in the paper is typed by hand

**Status:** pre-registered as a rule; enforced retroactively after three
violations were found.

## The rule

> Every figure, every table and every count quoted in the prose is generated from
> a stored result artifact by `experiments/emit_paper_assets.py`. If a number
> appears in the paper it appears in that script, and it traces to a run with a
> recorded seed and configuration.

## Why, concretely

The rule is not hygiene. Each of the following was a live defect in the paper, and
none would have been caught by reading the text:

**Hand-typed cell means went stale.** The optimizer figure and table carried the
`C = 1` arm means as literals in the source. They were correct when typed, at ten
seeds. When the seed set grew to twelve the literals stayed at their ten-seed
values while every other number in the same table moved. Now read from the run
artifacts.

**A hand-typed run count was unverifiable.** The prose said "573 federated
training runs". No script computed it and no artifact recorded it; a census of the
run directories gives a different number, and it changes every time the seed set
grows. It is also the `K` in a composition bound the paper quotes, so it is not a
decorative figure. Now computed by `experiments/p4_run_census.py`, which opens
every artifact and classifies it, and consumed as a macro.

**A string comparison silently emptied a table.** The sweep writer formats the
privacy column with `%f`, so the value is `0.100000`; the emitter filtered on the
literal `'0.1'`. Three of the four columns of the paper's main sweep table
rendered as a full column of em dashes, and two figures lost their private curves
entirely. Nothing raised, nothing warned, and the PDF compiled cleanly. The
comparison is numeric now, and `preflight()` in the emitter fails loudly on an
empty series rather than emitting a blank.

**A bar chart plotted a different comparison from the one on its axis label.** The
sign-reversal panel selected rows with `startswith("C=64 ")`, which also matched
`C=64 vs C=1`. Since that row comes first for the non-private level, the bar
labelled `C=64 vs C=8` was drawing +0.0565 — the `C = 1` baseline effect — instead
of +0.0287. Now matched on the full comparison string.

## How it is enforced

`experiments/emit_paper_assets.py`:

- reads only completed artifacts under `results/`; it computes no result;
- runs `preflight()` before writing anything, which requires every series the
  paper plots to be non-empty and every optimizer cell to resolve to real runs or
  to have genuinely diverged, and raises otherwise;
- takes the intersection of seeds across all cells of a table via
  `common_seeds()`, so a table is either wholly at the larger seed count or
  wholly at the smaller one, never a mixture — reading the run directory
  mid-extension otherwise produces cells averaged over different seed sets, which
  breaks the pairing every test depends on;
- writes `paper/tables/generated_constants.tex`, defining every count the prose
  quotes (`\nsd`, `\nsdw`, `\nfam`, `\nsignfam`, `\pfloor`, `\nfammax`, `\nruns`,
  `\ndpruns`, `\epssearch`, `\epsonerun`), so the prose and the tables cannot
  disagree;
- declares the target ACM geometry in each filename (`_1col` = 3.33 in,
  `_2col` = 7.00 in), because the earlier figure/table overlaps all came from
  putting a 7 in asset in a single-column float or vice versa.

## Rebuild order

    python experiments/p4_run_census.py        # counts runs from artifacts
    python experiments/p3_search_privacy.py    # needs the census for K
    python experiments/emit_paper_assets.py    # needs both
    cd paper && pdflatex -> bibtex -> pdflatex x2

Running the emitter without the census leaves `\epssearch` undefined rather than
wrong, which is the intended failure mode.
