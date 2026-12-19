"""
Check paper/icsca2027.tex against the ACM sigconf requirements, mechanically.

Why this is a script and not a checklist
---------------------------------------
Every item below is something a human reading the source will confirm as "yes,
looks fine" and be wrong about. A missing \\Description on one figure out of five,
a \\vspace left over from a layout fight, a table caption that drifted below its
tabular -- all are invisible in the rendered PDF and all are compliance failures.
The two that actually happened in this project were a figure sized for the wrong
column (a 7 in asset in a 3.33 in float) and a \\midrule used as a decorative rule
inside a table body.

Checks are run against the .tex source, and against the .log for the ones only
LaTeX can answer (undefined references, overfull boxes, page count).

Exit code 0 if every check passes, 1 otherwise.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent
PAPER = _ROOT / "paper"
TEX = PAPER / "icsca2027.tex"
LOG = PAPER / "_p3.log"
BIB = PAPER / "references.bib"

# Packages that break acmart. amssymb redefines \Bbbk, which acmart already
# defines; lmodern/ltimes/times replace the mandated Libertine; geometry and
# fullpage change the margins, which is explicitly forbidden.
FORBIDDEN_PKGS = ["amssymb", "lmodern", "ltimes", "times", "geometry",
                  "fullpage", "setspace", "titlesec", "fancyhdr"]

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
results: List[Tuple[str, str, str]] = []


def check(name: str, ok: Optional[bool], detail: str = "") -> None:
    results.append((PASS if ok else (WARN if ok is None else FAIL), name, detail))


def expand(path: Path, seen=None) -> str:
    """Source with \\input files spliced in, so checks see generated tables too."""
    seen = seen or set()
    if path in seen or not path.exists():
        return ""
    seen.add(path)
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = re.match(r"\s*\\input\{([^}]+)\}", line)
        if m:
            t = m.group(1)
            p = PAPER / (t if t.endswith(".tex") else t + ".tex")
            out.append(expand(p, seen))
        else:
            out.append(line)
    return "\n".join(out)


def strip_comments(s: str) -> str:
    return re.sub(r"(?<!\\)%.*", "", s)


def read_log(p: Path) -> Optional[str]:
    """Decode a build log whatever the shell wrote it as.

    PowerShell's `>` redirection produces UTF-16LE. Reading that as UTF-8 with
    errors='ignore' yields text with a NUL between every character, so every
    pattern silently fails to match -- which made the log checks below report
    PASS because they could not find the problems, not because there were none.
    A check that cannot read its input must fail, not pass.
    """
    raw = p.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "utf-16-le", "latin-1"):
        try:
            t = raw.decode(enc)
        except (UnicodeDecodeError, UnicodeError):
            continue
        # sentinel: every pdflatex log names the engine on its first line
        if "This is pdfTeX" in t or "pdfTeX" in t:
            return t
    return None


def main() -> int:
    if not TEX.exists():
        print(f"missing {TEX}")
        return 1
    raw = TEX.read_text(encoding="utf-8")
    src = strip_comments(raw)
    full = strip_comments(expand(TEX))

    # ---------------------------------------------------------------- class
    check("documentclass is [sigconf]{acmart}",
          bool(re.search(r"\\documentclass\[sigconf\]\{acmart\}", src)))
    check("no format option smuggled in (review/anonymous/manuscript)",
          not re.search(r"\\documentclass\[[^\]]*"
                        r"(review|anonymous|manuscript|authordraft)", src))

    # ------------------------------------------------------------- packages
    loaded = re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", src)
    loaded = [p.strip() for grp in loaded for p in grp.split(",")]
    bad = sorted(set(loaded) & set(FORBIDDEN_PKGS))
    check("no forbidden packages", not bad,
          f"found {bad}" if bad else f"{len(loaded)} packages: "
                                     f"{', '.join(sorted(set(loaded)))}")

    # --------------------------------------------------- no layout tampering
    for cmd, label in ((r"\\vspace", r"no \vspace"),
                       (r"\\hspace\*", r"no \hspace*"),
                       (r"\\setlength\s*\{\\(?:text|odd|even|top|paper)",
                        "no page-dimension changes"),
                       (r"\\renewcommand\s*\{?\\(?:baselinestretch|normalsize|"
                        r"small|footnotesize)", "no font/leading redefinition"),
                       (r"\\fontsize", r"no \fontsize"),
                       (r"\\enlargethispage", r"no \enlargethispage")):
        hits = re.findall(cmd, full)
        check(label, not hits, f"{len(hits)} occurrence(s)" if hits else "")

    # ------------------------------------------------------------- metadata
    for pat, label in (
        (r"\\begin\{CCSXML\}", "CCS concepts XML block present"),
        (r"\\ccsdesc", r"\ccsdesc present"),
        (r"\\keywords\{", "keywords present"),
        (r"\\begin\{abstract\}", "abstract present"),
        (r"\\acmConference", r"\acmConference present"),
        (r"\\setcopyright", r"\setcopyright present"),
        (r"\\bibliographystyle\{ACM-Reference-Format\}",
         "ACM-Reference-Format bibliography style"),
        (r"\\maketitle", r"\maketitle present"),
    ):
        check(label, bool(re.search(pat, src)))

    # ------------------------------------------- every figure has \Description
    figs = re.findall(r"\\begin\{(figure\*?)\}(.*?)\\end\{\1\}", full, re.S)
    missing_desc = [i + 1 for i, (_, b) in enumerate(figs)
                    if r"\Description" not in b]
    check(f"every figure has a \\Description ({len(figs)} figures)",
          not missing_desc,
          f"figures without one: {missing_desc}" if missing_desc else "")

    missing_lab = [i + 1 for i, (_, b) in enumerate(figs) if r"\label" not in b]
    check("every figure has a \\label", not missing_lab,
          f"unlabelled: {missing_lab}" if missing_lab else "")

    # ------------------------------------------ caption above tables / below figs
    bad_tab, bad_fig = [], []
    for env in ("table", "table*"):
        for i, b in enumerate(re.findall(
                r"\\begin\{" + re.escape(env) + r"\}(.*?)\\end\{"
                + re.escape(env) + r"\}", full, re.S)):
            ic, it = b.find(r"\caption"), b.find(r"\begin{tabular")
            if ic >= 0 and it >= 0 and ic > it:
                bad_tab.append(f"{env}#{i+1}")
    for i, (env, b) in enumerate(figs):
        ic = b.find(r"\caption")
        ig = max(b.find(r"\includegraphics"), b.find(r"\input"),
                 b.find(r"\resizebox"))
        if ic >= 0 and ig >= 0 and ic < ig:
            bad_fig.append(f"{env}#{i+1}")
    check("table captions are above the tabular", not bad_tab,
          f"below in {bad_tab}" if bad_tab else "")
    check("figure captions are below the graphic", not bad_fig,
          f"above in {bad_fig}" if bad_fig else "")

    # ------------------------------------------------- booktabs discipline
    nb = []
    for env in ("table", "table*"):
        for i, b in enumerate(re.findall(
                r"\\begin\{" + re.escape(env) + r"\}(.*?)\\end\{"
                + re.escape(env) + r"\}", full, re.S)):
            if r"\hline" in b:
                nb.append(f"{env}#{i+1} uses \\hline")
            nmid = b.count(r"\midrule")
            if nmid > 1:
                nb.append(f"{env}#{i+1} has {nmid} midrules")
    check("booktabs only, one \\midrule per table", not nb, "; ".join(nb))

    # --------------------------------------------- float geometry vs filename
    geo = []
    for env, b in figs:
        for stem in re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", b):
            if "_2col" in stem and env == "figure":
                geo.append(f"{stem} (7in) in a single-column figure")
            if "_1col" in stem and env == "figure*":
                geo.append(f"{stem} (3.33in) in a full-width figure*")
    check("figure width matches its float environment", not geo,
          "; ".join(geo))

    # ------------------------------------------------------ bibliography
    if BIB.exists():
        btxt = BIB.read_text(encoding="utf-8")
        entries = re.findall(r"@\w+\{([^,]+),", btxt)
        cited = set()
        for grp in re.findall(r"\\cite[a-z]*\{([^}]+)\}", full):
            cited |= {c.strip() for c in grp.split(",")}
        unused = sorted(set(entries) - cited)
        undef = sorted(cited - set(entries))
        check(f"every \\cite key exists in references.bib "
              f"({len(cited)} cited, {len(entries)} entries)", not undef,
              f"missing keys: {undef}" if undef else "")
        check("no uncited bib entries", not unused,
              f"uncited: {unused}" if unused else "")
        # ACM-Reference-Format wants given names spelled out. The test is NOT
        # "contains an initial": `H. Brendan McMahan` and `Ali A. Ghorbani` are
        # the forms those authors publish under, and a middle initial is not an
        # abbreviated given name. Flag only authors whose every name token before
        # the surname is a bare initial, e.g. `J. Smith`.
        def initialised(author: str) -> bool:
            toks = author.replace("{", "").replace("}", "").split()
            if len(toks) < 2:
                return False
            return all(re.fullmatch(r"[A-Z]\.?", t) for t in toks[:-1])

        abbrev = []
        for grp in re.findall(r"author\s*=\s*\{(.*?)\},\s*\n", btxt, re.S):
            for a in re.split(r"\s+and\s+", " ".join(grp.split())):
                if a.strip() and a.strip() != "others" and initialised(a):
                    abbrev.append(a.strip())
        check("author given names are spelled out, not initialised",
              not abbrev, f"initialised: {sorted(set(abbrev))}" if abbrev else
              "middle initials present and allowed")
    else:
        check("references.bib present", False, "file missing")

    # -------------------------------------------------------------- the log
    lg = read_log(LOG) if LOG.exists() else None
    if lg is None:
        check("build log is readable", False,
              f"{LOG.name} missing or undecodable; the log checks below cannot "
              "run, so they are reported as failures rather than passes")
        for label in ("zero LaTeX errors", "no overfull box above 5pt",
                      "no undefined references or citations",
                      "page count recorded"):
            check(label, False, "not checked: log unreadable")
    if lg is not None:
        check("build log is readable", True, f"{len(lg)} chars")
        errs = re.findall(r"^! .*", lg, re.M)
        check("zero LaTeX errors", not errs, f"{len(errs)} error(s)")
        over = re.findall(r"Overfull \\[hv]box \(([\d.]+)pt", lg)
        big = [o for o in over if float(o) > 5.0]
        check("no overfull box above 5pt", not big,
              f"{len(over)} overfull total, worst {max(over, key=float)}pt"
              if over else "")
        check("no undefined references or citations",
              not re.search(r"(There were undefined references|"
                            r"Citation .* undefined|Reference .* undefined)", lg))
        m = re.search(r"Output written on \S+ \((\d+) pages", lg)
        check("page count recorded", bool(m),
              f"{m.group(1)} pages" if m else "no output line")
    check("no TODO placeholders left in the source",
          not re.search(r"TODO-AFFIL", src),
          "TODO-AFFIL present: author block, rights and acknowledgements are "
          "structurally correct but the strings must be supplied before "
          "submission. Nothing has been invented.")

    # ------------------------------------------------------------- report
    w = max(len(n) for _, n, _ in results)
    print("=" * (w + 24))
    print("ACM sigconf compliance — paper/icsca2027.tex")
    print("=" * (w + 24))
    nf = nw = 0
    for st, name, detail in results:
        nf += st == FAIL
        nw += st == WARN
        print(f"  [{st}] {name:<{w}}  {detail}")
    print("=" * (w + 24))
    print(f"  {len(results) - nf - nw} passed, {nf} failed, {nw} warnings")
    return 1 if nf else 0


if __name__ == "__main__":
    sys.exit(main())
