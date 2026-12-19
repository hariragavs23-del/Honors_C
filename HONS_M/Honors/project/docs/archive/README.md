# Archive — superseded material, preserved, not deleted

Nothing in this directory is current. It is kept because the project rule is to
preserve every artifact and mark what has been superseded, never to delete. If a
number here disagrees with the paper in `paper/icsca2027.tex`, **the paper is
right and the file here is stale**; several of these documents predate
corrections that withdrew claims.

Do not cite, reuse, or copy numbers out of this directory.

## `papers/`

Earlier paper drafts and their build products.

| File | Status |
|---|---|
| `ICSCA2027_v3.tex` (+ `.aux/.log/.out/.pdf`) | **Superseded** by `paper/icsca2027.tex`. Predates the title change, the architecture figure, the generated-asset pipeline, and 13 claim withdrawals. |
| `IEEE_Access_Paper_Final.*` | **Superseded and mis-scoped.** Written for IEEE Access; the venue is now ICSCA 2027 (ACM sigconf). Contains pre-rebuild numbers. |
| `IEEE_Access_v2_corrected.*` | **Superseded.** An intermediate correction pass on the above. |
| `IEEE_Submission.*` | **Superseded.** The earliest submission attempt. |
| `test_minimal.*`, `texput.log`, `_tex*.log` | Build scratch from LaTeX debugging. No content. |

The IEEE drafts report accuracies from the pre-rebuild pipeline. Those numbers
were produced before the uncalibrated-sigma defect was found (see
`results/tables/archive_uncalibrated_sigma/`), before the validation shard
existed, and before the seed count rose above three — at three seeds the exact
Wilcoxon test cannot reject anything, so no significance claim in those drafts
was supportable. They are here as provenance only.

## `presentations/`

| File | Status |
|---|---|
| `PROJECT_PRESENTATION_MAY2026.tex`, `..._overleaf.zip` | Superseded slide deck. |
| `presentation_april2026.pdf` | Superseded slide deck. |
| `SECOND_EVALUATION_PRESENTATION.{tex,md}`, `..._FINAL.md` | Superseded review material. |
| `system_architecture_diagram.{pdf,png}` | Superseded raster diagram. Replaced by `paper/figures/fig_architecture.tex`, which is TikZ so it scales to the ACM column exactly and cannot overflow. |

## `notes/`

Status, progress and how-to documents from earlier phases. All superseded by
`docs/reports/` (what was measured) and `docs/decisions/` (what was decided and
why). Retained because several record the state of the project at the moment a
defect was found, which is the only place that history exists.

Particular warnings:

- `PUBLICATION_READY_RESULTS.md`, `PROJECT_COMPLETION_SUMMARY.md`,
  `PUBLICATION_PROCESS_COMPLETE.md` — assert readiness that did not hold. They
  predate the audits that withdrew claims.
- `EXPERIMENTAL_STRENGTHENING_STATUS.md`, `PROGRESS_REPORT.md` — status at a
  point in time, not conclusions.
- `STOP_AND_REDIRECT.md` — the decision to stop and rebuild. Historically the
  most important file here, and the reason the current pipeline exists.
- `ENVIRONMENT_CORRECTION_SPEC.md` — the environment fix that made runs
  reproducible.
- `QUICKSTART*.md`, `EXECUTION_GUIDE.md`, `LATEX_COMPILATION_GUIDE.md` — command
  recipes for paths that have since moved. Use the root `README.md` instead.

## `scripts/`

Root-level scripts from the superseded pipeline. Verified before archiving that
no module in the live tree imports any of them, so moving them broke nothing.
They are not maintained and are not expected to run against the current layout.

| File | Was |
|---|---|
| `main.py` | Entry point of the pre-rebuild pipeline. |
| `analyze_results.py`, `analyze_all_runs.py`, `analyze_multirun.py` | Analysis over the v2 result format. |
| `statistical_analysis.py` | Superseded by the paired-test code inside the `p3b_*` scripts, which pairs at the seed level. |
| `generate_publication_plots.py` | Superseded by `experiments/emit_paper_assets.py`. |
| `generate_architecture_diagram.py` | Superseded by the TikZ figure. |
| `phase1_threat_diagnostic.py` | Early diagnostic. |
| `complete_final_runs.py`, `run_remaining_3.py` | One-off run completers for the old pipeline. |
| `check_dataset.py`, `verify_setup.py`, `verify_rl_setup.py` | Superseded by `experiments/verify_dpsgd_v2.py`, which asserts 48 numerical properties as a precondition of every experiment. |
