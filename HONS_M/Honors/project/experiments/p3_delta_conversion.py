"""
P3 addition 2: delta conversion table.

delta = 1e-5 exceeds 1/n = 7.92e-6 for this dataset (n = 126,237 training
examples), which violates the conventional delta << 1/n guidance: at
delta >= 1/n a mechanism can satisfy (epsilon, delta)-DP while permitting a
small number of records to leak outright. delta = 1e-6 therefore becomes the
PRIMARY reported value and this table is the appendix conversion.

No retraining is involved. RDP composition is delta-independent -- only the final
RDP -> (epsilon, delta) conversion uses delta -- so epsilon at any delta is
recomputed exactly from the composed RDP vector of a run that already happened.
Note what this does and does not change:

  * The noise multiplier z was CALIBRATED so that each round's exact composed
    cost equals eps_t at delta = 1e-5. The per-round eps_t labels are therefore
    nominal at delta = 1e-5 and are left unchanged; recalibrating z at
    delta = 1e-6 would require re-running every experiment and would not change
    any ordering, so it is deliberately not done.
  * The CUMULATIVE epsilon reported for a run is recomputed at delta = 1e-6 and
    carries the inflation tabulated here.

Every budget the paper quotes is covered so that no table can silently mix the
two deltas.

Outputs: results/tables/v3/p3_delta_conversion.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np

from experiments.dpsgd_v2 import (
    ExampleLevelAccountant, calibrate_noise_multiplier, eps_from_rdp,
)

V3 = _ROOT / "results" / "tables" / "v3"
CSV = V3 / "p3_delta_conversion.csv"

Q = 0.05
N_TRAIN = 126237
CALIB_DELTA = 1e-5          # delta at which z was calibrated (unchanged)
DELTAS = [1e-5, 1.0 / N_TRAIN, 1e-6, 1e-7]
BUDGETS = [(20, 50), (100, 50), (20, 250), (100, 100)]
EPS_T = [0.1, 0.5, 1.0]


def main() -> None:
    print("=" * 78)
    print("P3: DELTA CONVERSION (no retraining; RDP composition is "
          "delta-independent)")
    print("=" * 78)
    print(f"n = {N_TRAIN}, 1/n = {1.0/N_TRAIN:.3e}; "
          f"z calibrated at delta = {CALIB_DELTA:g}")
    rows: List[Dict[str, Any]] = []
    hdr = f"{'steps':>6}{'rounds':>7}{'eps_t':>7}{'z':>9}"
    for d in DELTAS:
        hdr += f"{'d=' + format(d, '.2e'):>14}"
    hdr += f"{'inflation':>11}"
    print(hdr)
    for steps, rounds in BUDGETS:
        for e in EPS_T:
            z = calibrate_noise_multiplier(e, Q, steps, CALIB_DELTA)
            acct = ExampleLevelAccountant(delta=CALIB_DELTA)
            for _ in range(rounds):
                acct.add_round(Q, z, steps)
            rdp = np.asarray(acct.rdp_vector(), dtype=np.float64)
            row: Dict[str, Any] = {"steps_per_round": steps, "rounds": rounds,
                                   "total_steps": steps * rounds,
                                   "epsilon_t_nominal_at_1e5": e,
                                   "noise_multiplier_z": z}
            line = f"{steps:>6}{rounds:>7}{e:>7}{z:>9.4f}"
            for d in DELTAS:
                ev = float(eps_from_rdp(rdp, d))
                row[f"cum_eps_at_delta_{d:.3e}"] = ev
                line += f"{ev:>14.4f}"
            infl = (row[f"cum_eps_at_delta_{1e-6:.3e}"]
                    / row[f"cum_eps_at_delta_{1e-5:.3e}"])
            row["inflation_1e5_to_1e6"] = infl
            line += f"{infl:>11.3f}"
            print(line)
            rows.append(row)

    cols = list(rows[0].keys())
    lines = [",".join(cols)]
    for r in rows:
        lines.append(",".join(f"{r[c]:.6f}" if isinstance(r[c], float)
                              else str(r[c]) for c in cols))
    CSV.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {CSV}")
    print("\nPrimary reporting delta is 1e-6. eps_t labels remain nominal at "
          "1e-5 because z was calibrated there; z is NOT recalibrated, since "
          "the ordering is unaffected and re-running every experiment is not "
          "justified by a 1.1x change in a reported bound.")


if __name__ == "__main__":
    main()
