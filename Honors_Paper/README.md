# Hyperparameter interactions in private federated intrusion detection — submission draft (8 pages)

A venue-neutral condensation of the 13-page working paper in
[`../paper/`](../paper/). **No experiment was re-run and no reported value was
changed** except two typos corrected against the artifacts (see *Corrections*
below). Every figure, table and quoted constant is generated from the stored run
records under `../results/tables/v3/`.

## Build

```
python make_assets.py          # figures + tables + constants, from the artifacts
latexmk -pdf icsca2027_short.tex
python verify_numbers.py       # every hand-written number vs its source
python check_compliance.py     # the project's ACM sigconf checks
```

`make_assets.py` needs `matplotlib`, `numpy` and `scipy`. `build.ps1` runs the
first two steps and warns if the page count exceeds the budget.

## Layout

| File | What it is |
|---|---|
| `icsca2027_short.tex` | the paper |
| `references.bib` | bibliography, a copy of the master in `../paper/` |
| `make_assets.py` | regenerates every figure, table and quoted constant |
| `verify_numbers.py` | recomputes each typed number from the artifacts; non-zero exit on any mismatch |
| `char_audit.py` | full inventory of non-ASCII characters in the PDF text layer, by page |
| `char_forensics.py` | the three questions a "replaced characters" integrity flag actually asks |
| `check_compliance.py` | wrapper that points `experiments/p4_acm_compliance.py` at this paper |
| `figures/fig_architecture.tex` | Fig. 1, TikZ pipeline, two-row full-width layout scaled to `\textwidth` in a `figure*` |
| `figures/fig_main_3col.pdf` | Fig. 2 — (a) sweep, (b) sign reversal, (c) optimizer × clipping |
| `figures/fig_diag_3col.pdf` | Fig. 3 — (a,b) gradient norms, (c) per-class F1 at ε_t=0.1 |
| `tables/tab_optimizer.tex` | Table 1, optimizer × clipping norm |
| `tables/tab_audit.tex` | Table 2, the asserted-claim register |
| `tables/constants.tex` | every count and derived value the prose quotes |
| `tables/tab_sweep.tex`, `tables/tab_sign.tex` | generated but **not** `\input` — restorable if a page frees up |

## Venue neutrality

The paper is submitted, not published, so it asserts no venue. `\acmConference`,
`\setcopyright`, `\acmDOI`, `\acmISBN` and `\acmPrice` are all removed, the ACM
reference block and copyright strip are suppressed, and no running head carries a
venue name. The document class is unmodified.

`\pagestyle{plain}` must come **after** `\maketitle`. acmart installs its own
page style inside `\maketitle`, so a preamble setting is silently overwritten and
the class's placeholder venue reappears in every running head.

## Statistical conventions

One correction family, stated once and used consistently:

- **Asserted claims** — the 14 in Table 2. Every Holm-adjusted *p* attached to an
  asserted claim is corrected over that family and no other, giving *p* = 0.0068.
  Table 2 is test-scored.
- **Reported but not asserted** — labelled wherever they appear, carrying either
  an uncorrected *p* or one corrected only within their own arm. This covers the
  four *C*=8→128 comparisons in Fig. 2(b), the *C*=1 optimizer block in §5.3, the
  within-level sweep tests in §5.1, the rare-class results in §5.6, and the joint
  (optimizer, *C*) comparison in §5.3.
- **Scoring** — selection and every separability test use the validation shard;
  Table 1 and Table 2 print test macro-F1. Each section says which it is using.

## Revision pass (presentation only)

One editing pass reworked how the results are presented. **No number, test,
figure or table changed**; the prose around them did.

- **Abstract** rewritten as a narrative — what the work is, how it started,
  what it found — with the effect sizes left to the introduction and results
  rather than repeated from them. The opening claim about one-at-a-time
  hyperparameter practice is now *sourced in §1* (`andrew2021`,
  `ranaweera2025`, `cui2025`, `de2022`), since an abstract carries no
  citations.
- **Self-references consolidated.** The paper referred to "an earlier phase of
  our own work" in a dozen places, mostly to withdraw superseded statements.
  Those are now stated positively as what the data shows at twelve seeds, and
  the self-correction narrative appears only where it does work: a pointer in
  §1, the dedicated §6.1, and one clause in §8.
- **Framing.** §4.1 (selection audit), §5.1, §5.7 (search accounting) and the
  whole of §6 previously read as an inventory of shortfalls. They now state the
  same facts as scope and validation. Nothing was softened away — the
  unresolved optima, the search-level ε and every limitation are still there.
- **More interpretation, fewer figures.** Mechanism and consequence discussion
  was added to §5.1, §5.2, §5.3, §5.5 and §5.6; number-dense passages in §2,
  §3.2, §4.2 and §5.4 were cut back to the values that carry a point.
- **Section titles** are now formal noun phrases throughout.
- **Figure 1** was redrawn as a wide two-row diagram and promoted to a
  full-width `figure*`, so it is set at `\scriptsize` across the full text
  width instead of `\tiny` in one column. The `\Description` was rewritten to
  match the new layout.
- **Figure 1, calibration dependency.** The redraw *added* the arrow from
  `calibrate z` into `add N(0, z²C²I)`, which the single-column original did
  not have — there, `cal.north` pointed at the **global model**, so the
  original was the version that read as "calibration happens after
  aggregation". A later pass reversed `cal → acc` to **`acc → cal`**, since
  §3.1 says *z* is binary-searched *against* the accountant, making the
  accountant the oracle the search queries rather than its output; and labelled
  the upward arrow **"z solved first"** so the precedence cannot be misread.
  The chain now reads: Rényi accountant → calibrate *z* → add noise.

The paper still builds to 8 pages. The added interpretation was paid for by
tightening prose elsewhere, not by dropping evidence.

## Character-integrity flag (Turnitin): false positive, with evidence

A Turnitin check reported **"14 swapped characters across 4 pages."** It was
run down with `char_audit.py` and `char_forensics.py`. The finding:

- **The `.tex` source contains zero non-standard characters.** Every character
  is a plain keystroke. Nothing was substituted, by anyone, at any point.
- **Zero Cyrillic characters in the PDF**, which is the definitive test — a
  homoglyph evasion attempt is Cyrillic `а` where Latin `a` belongs, and there
  is not one in the document.
- **The flagged class is identifiable exactly.** `U+1D6FF MATHEMATICAL ITALIC
  SMALL DELTA` occurs **14 times on exactly 4 pages** — the privacy parameter
  δ, typed `$\delta$`. No other character class in the document has that
  count-and-page signature.
- **Cause:** pdfTeX embeds the Libertine/newtx math fonts with their own
  `ToUnicode` CMaps, which map math italics into the Unicode Mathematical
  Alphanumeric block — italic *C* extracts as `U+1D436`, not `U+0043`. This is
  how *every* LaTeX paper containing math extracts. It is a property of the
  typesetting engine, not of the manuscript.
- **It predates this draft.** The identical signature (14 δ, 4 pages, 0
  Cyrillic) is present in `../HONS_M/Honors/project/icsca2027_short.pdf` and in
  `../Raising_the_Clipping_Norm.pdf`, both built before the revision pass.

**No change was made to the manuscript for this.** A `\input{glyphtounicode}`
+ `\pdfgentounicode=1` preamble fix was tried and measured: it is *inert* here,
because pdfTeX will not override a `ToUnicode` CMap the font already supplies —
byte-identical character counts with and without it. It was reverted rather
than left in as a dead preamble line. Rewriting the CMaps in the output PDF
would reduce the count but risks the text layer of a verified, submission-ready
file for a cosmetic gain against one checker's heuristic.

To reproduce the evidence: `python char_forensics.py`.

## Corrections made against the artifacts

Two typed numbers did not match their source and were corrected. Both are now
generated rather than typed, so they cannot drift again.

| Where | Was | Is | Source |
|---|---|---|---|
| §5.1, ε_t=0.5 within-level Holm *p* for *C*=1 | 0.0049 | **0.0059** | recomputed from `p3b_clipping_seeds10.csv`; 0.0049 is the adjacent *C*=32 row |
| §5.4, degenerate unclipped macro-F1 | 0.0954 | **0.0955** | `p3_runs/V_sgd_lr2_m0p9_C1e+09_nodp_seed*.json`, mean 0.09546277 |

## References removed

Two citations, both decorative — the sentences carrying them stand unchanged.

| Key | Sentence it had supported |
|---|---|
| `fu2024` | "…and recent surveys map the design space." (§2, Federated DP) |
| `liu2026` | "Cui and Wu and Liu et al. set thresholds from norm statistics for the same reason." (§2, Clipping thresholds), and the list of online adaptive methods in §5.5 |

Twenty citations remain. Both removed keys are still in `references.bib`, which
mirrors the master; `check_compliance.py` flags them as uncited, which is
expected and invisible in the PDF.

## Compliance status

`check_compliance.py`: **29 pass, 3 fail, 0 warnings**. All three failures are
intended:

- `\acmConference present` and `\setcopyright present` — the script was written
  for a camera-ready with venue metadata. Removing both is required for a
  venue-neutral submission, so these checks are inverted here by design.
- `no uncited bib entries` — `fu2024`, `li2022`, `liu2026`, `nasr2019`,
  `sharafaldin2018` remain in the bib copy. Uncited entries never reach the PDF.

Zero LaTeX errors, zero overfull boxes, zero undefined references or citations,
no `TODO` anywhere in source or output.

## Before submitting

The front matter is complete: title, both authors, shared affiliation, emails.
Nothing is left to fill in. If you add an acknowledgements section, note that the
paper is at 8 pages of an 8-page budget; the cheapest give-back is the last
paragraph of §5.6.
