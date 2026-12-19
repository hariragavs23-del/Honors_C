# -*- coding: utf-8 -*-
"""Audit the PDF text layer for characters a plagiarism checker treats as
"swapped": anything that is not a plain keyboard character.

Turnitin's character-replacement integrity flag fires on glyphs that defeat a
literal text match -- homoglyphs (Cyrillic a, Greek omicron), typographic
ligatures (fi, fl, ffi), non-breaking or figure spaces, and the various
non-ASCII dashes and quotes. This lists every one with its page, so each can be
traced to a cause and fixed at the source.

Run:  python char_audit.py
Exit code is non-zero if any ligature, homoglyph or odd space is present.
"""
from __future__ import annotations

import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import fitz  # PyMuPDF

HERE = Path(__file__).resolve().parent
PDF = HERE / "icsca2027_short.pdf"
TEX = HERE / "icsca2027_short.tex"

LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl",
             "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}

# Cyrillic and Greek letters whose glyphs are indistinguishable from Latin ones,
# plus the space and hyphen variants that are invisible in print.
HOMOGLYPHS = set(
    "АВЕКМНОРСТХ"
    "аеорсух"
    "ΑΒΕΖΗΙΚΜΝΟΡ"
    "ΤΥΧ"
)
ODD_SPACE = set("     ​ ⁠﻿")
ODD_DASH = set("‐‑‒−")

# Characters that are legitimate published typography, not evasion. An en dash
# in a page range and a real accented letter in an author's name are what a
# correct manuscript is supposed to contain.
BENIGN = set("–—‘’“”ééíè"
             "üöäçñáóúÉÖ"
             "…°×→≤≥±·§")


def describe(ch: str) -> str:
    try:
        name = unicodedata.name(ch)
    except ValueError:
        name = "<unnamed control>"
    return "U+%04X %s" % (ord(ch), name)


def classify(ch: str) -> str:
    if ch in LIGATURES:
        return "LIGATURE -> type as '%s'" % LIGATURES[ch]
    if ch in HOMOGLYPHS:
        return "HOMOGLYPH (non-Latin letter shaped like a Latin one)"
    if ch in ODD_SPACE:
        return "ODD SPACE (invisible, not U+0020)"
    if ch in ODD_DASH:
        return "NON-ASCII HYPHEN/MINUS"
    if ch in BENIGN:
        return "ok: normal publishing typography"
    if unicodedata.category(ch).startswith("L"):
        return "REVIEW: non-ASCII letter"
    return "ok: symbol/math glyph"


def context(text: str, idx: int, span: int = 34) -> str:
    lo, hi = max(0, idx - span), min(len(text), idx + span)
    return text[lo:hi].replace("\n", " ")


def main() -> int:
    doc = fitz.open(PDF)
    per_char: Counter = Counter()
    per_page: defaultdict = defaultdict(Counter)
    examples: dict = {}

    for pno in range(doc.page_count):
        text = doc[pno].get_text()
        for i, ch in enumerate(text):
            if ord(ch) < 128:
                continue
            per_char[ch] += 1
            per_page[pno + 1][ch] += 1
            examples.setdefault(ch, (pno + 1, context(text, i)))

    print("=== non-ASCII characters in the PDF text layer ===")
    if not per_char:
        print("  (none)")
    flagged_total = 0
    flagged_pages = set()
    for ch, n in sorted(per_char.items(), key=lambda kv: -kv[1]):
        kind = classify(ch)
        pages = sorted(p for p in per_page if ch in per_page[p])
        mark = "  " if kind.startswith("ok:") else ">>"
        print("%s %-40s x%-4d pages %-16s %s"
              % (mark, describe(ch), n, ",".join(map(str, pages)), kind))
        if not kind.startswith("ok:"):
            flagged_total += n
            flagged_pages.update(pages)
            pg, ctx = examples[ch]
            print("      e.g. p%d: ...%s..." % (pg, ctx))

    print("\n=== verdict ===")
    print("  characters a checker would call 'swapped': %d" % flagged_total)
    print("  pages affected                           : %s"
          % (", ".join(map(str, sorted(flagged_pages))) or "none"))

    src = TEX.read_text(encoding="utf-8")
    bad_src = Counter(c for c in src
                      if ord(c) > 127 and not classify(c).startswith("ok:"))
    print("  same classes present in the .tex source  : %d"
          % sum(bad_src.values()))
    for ch, n in bad_src.items():
        print("      %s x%d" % (describe(ch), n))
    return 1 if flagged_total else 0


if __name__ == "__main__":
    sys.exit(main())
