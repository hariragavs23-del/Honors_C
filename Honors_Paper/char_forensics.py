# -*- coding: utf-8 -*-
"""Decide whether the PDF text layer contains anything a reviewer could fairly
call a deliberately swapped character.

Three questions, in order of how damning a "yes" would be:

  1. Invisible or zero-width characters   -- the classic evasion signature.
  2. Non-Latin letters sitting INSIDE a word -- the homoglyph signature; this
     is what "replaced characters" detectors actually look for.
  3. Which character class matches the reported count of 14 across 4 pages.

Anything that is a standalone math symbol between spaces is none of these: it
is a mathematical variable, and every LaTeX paper with math contains them.
"""
from __future__ import annotations

import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import fitz

PDF = Path(__file__).resolve().parent / "icsca2027_short.pdf"

INVISIBLE = {
    0x00AD: "SOFT HYPHEN", 0x200B: "ZERO WIDTH SPACE",
    0x200C: "ZERO WIDTH NON-JOINER", 0x200D: "ZERO WIDTH JOINER",
    0x2060: "WORD JOINER", 0xFEFF: "ZERO WIDTH NO-BREAK SPACE",
    0x00A0: "NO-BREAK SPACE", 0x2007: "FIGURE SPACE",
    0x202F: "NARROW NO-BREAK SPACE", 0x2009: "THIN SPACE",
}
CYRILLIC = range(0x0400, 0x0500)
GREEK = range(0x0370, 0x0400)


def name(ch: str) -> str:
    try:
        return unicodedata.name(ch)
    except ValueError:
        return "<unnamed>"


def main() -> int:
    doc = fitz.open(PDF)
    pages = [doc[i].get_text() for i in range(doc.page_count)]

    print("=" * 70)
    print("1. INVISIBLE / ZERO-WIDTH CHARACTERS  (evasion signature)")
    print("=" * 70)
    found_invisible = Counter()
    for pno, text in enumerate(pages, 1):
        for ch in text:
            cp = ord(ch)
            if cp in INVISIBLE or (unicodedata.category(ch) in ("Cf", "Mn")
                                   and cp > 127):
                found_invisible[(cp, pno)] += 1
    if not found_invisible:
        print("  NONE. No zero-width, soft-hyphen or joiner characters.")
    else:
        for (cp, pno), n in sorted(found_invisible.items()):
            print("  U+%04X %-32s page %d  x%d"
                  % (cp, name(chr(cp)), pno, n))

    print()
    print("=" * 70)
    print("2. NON-LATIN LETTERS INSIDE A WORD  (homoglyph signature)")
    print("=" * 70)
    embedded = []
    for pno, text in enumerate(pages, 1):
        for i, ch in enumerate(text):
            cp = ord(ch)
            if cp < 128 or not unicodedata.category(ch).startswith("L"):
                continue
            prev = text[i - 1] if i else " "
            nxt = text[i + 1] if i + 1 < len(text) else " "
            # "inside a word" = an ASCII letter immediately on either side
            if (prev.isascii() and prev.isalpha()) or \
               (nxt.isascii() and nxt.isalpha()):
                embedded.append((pno, ch, text[max(0, i - 28):i + 28]
                                 .replace("\n", " ")))
    if not embedded:
        print("  NONE. Every non-ASCII letter stands alone as a math symbol;")
        print("  not one is embedded in an English word.")
    else:
        for pno, ch, ctx in embedded[:25]:
            print("  p%d  U+%04X %-30s  ...%s..."
                  % (pno, ord(ch), name(ch), ctx))
        print("  (%d total)" % len(embedded))

    print()
    print("=" * 70)
    print("3. WHICH CLASS MATCHES '14 characters across 4 pages'")
    print("=" * 70)
    per_char_pages = defaultdict(set)
    per_char_count = Counter()
    for pno, text in enumerate(pages, 1):
        for ch in text:
            if ord(ch) > 127:
                per_char_count[ch] += 1
                per_char_pages[ch].add(pno)
    hits = [(ch, n) for ch, n in per_char_count.items()
            if n == 14 and len(per_char_pages[ch]) == 4]
    if hits:
        for ch, n in hits:
            print("  EXACT MATCH: U+%04X %s" % (ord(ch), name(ch)))
            print("               %d occurrences on pages %s"
                  % (n, sorted(per_char_pages[ch])))
    else:
        print("  no class with exactly 14 occurrences on exactly 4 pages")
    print()
    print("  nearby classes (count, pages):")
    for ch, n in sorted(per_char_count.items(), key=lambda kv: -kv[1]):
        if 8 <= n <= 20:
            print("    U+%04X %-38s x%-3d pages %s"
                  % (ord(ch), name(ch), n, sorted(per_char_pages[ch])))

    print()
    print("=" * 70)
    print("SCRIPT CENSUS")
    print("=" * 70)
    cyr = sum(n for ch, n in per_char_count.items() if ord(ch) in CYRILLIC)
    grk = sum(n for ch, n in per_char_count.items() if ord(ch) in GREEK)
    mth = sum(n for ch, n in per_char_count.items()
              if 0x1D400 <= ord(ch) <= 0x1D7FF)
    print("  Cyrillic characters (pure evasion marker): %d" % cyr)
    print("  Greek letters (legitimate in math)       : %d" % grk)
    print("  Math alphanumeric italics (from LaTeX)   : %d" % mth)
    return 0


if __name__ == "__main__":
    sys.exit(main())
