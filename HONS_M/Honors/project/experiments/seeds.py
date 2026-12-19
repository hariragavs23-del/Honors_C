"""
The canonical seed list for the paper, defined in exactly one place.

Why this module exists
----------------------
The seed set was written out as a literal in p3b_clipping_seeds10.py,
p3b_optimizer_seeds10.py and p3b_optimizer_C1.py. Extending the study from ten
seeds to twelve therefore meant editing three lists that had to stay identical,
and any one of them drifting would silently break the pairing that every test in
the paper depends on -- paired tests over different seed sets are not paired.

Order matters and must not be sorted or reordered: it is the order in which the
seeds were introduced, and the run artifacts are named by seed value, so keeping
the original prefix intact is what lets a twelve-seed analysis reuse the ten
already computed.

`SEEDS` is the set the analyses use. `SEEDS_10` is preserved so a ten-seed result
can still be reproduced exactly for comparison.
"""

from __future__ import annotations

from typing import List

# The original ten. Kept for reproducing the ten-seed numbers.
SEEDS_10: List[int] = [42, 123, 456, 789, 2024, 1011, 1213, 1415, 1617, 1819]

# The two added for the n=12 extension, chosen before any result was inspected.
SEEDS_ADDED: List[int] = [2021, 2223]

# What the paper reports.
SEEDS: List[int] = SEEDS_10 + SEEDS_ADDED

N_SEEDS: int = len(SEEDS)


def wilcoxon_p_floor(n: int = N_SEEDS) -> float:
    """Smallest attainable p from the exact two-sided Wilcoxon signed-rank test.

    All 2^n sign assignments are equally likely under the null, and the two most
    extreme are the all-positive and all-negative ones, so the two-sided floor is
    2 * 2^-n = 2^-(n-1). This is why the seed count is a hard constraint on how
    many claims a study may assert: at alpha=0.05 a Holm family can reject only
    while its size is at most alpha / floor.
    """
    return 2.0 ** (-(n - 1))


def max_holm_family(n: int = N_SEEDS, alpha: float = 0.05) -> int:
    return int(alpha / wilcoxon_p_floor(n))


if __name__ == "__main__":
    print(f"SEEDS ({N_SEEDS}) = {SEEDS}")
    for n in (3, 5, 10, 12, 15):
        print(f"  n={n:<3} exact two-sided Wilcoxon floor = "
              f"{wilcoxon_p_floor(n):.6f}   max Holm family = "
              f"{max_holm_family(n)}")
