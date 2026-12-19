"""Run the project's ACM sigconf compliance checks against THIS paper.

experiments/p4_acm_compliance.py hardcodes the 13-page paper's paths. Rather
than edit that script (it is the long paper's gate and should keep working
unchanged), this wrapper imports it and repoints TEX/LOG/BIB at the short
version before calling main().

Run:  python check_compliance.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPT = HERE.parent / "experiments" / "p4_acm_compliance.py"

spec = importlib.util.spec_from_file_location("p4_acm_compliance", SCRIPT)
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

mod.TEX = HERE / "icsca2027_short.tex"
mod.LOG = HERE / "icsca2027_short.log"
mod.BIB = HERE / "references.bib"
mod.PAPER = HERE

sys.exit(mod.main())
