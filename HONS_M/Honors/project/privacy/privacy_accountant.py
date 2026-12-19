"""
Rényi Differential Privacy accountant utilities.

This module tracks cumulative RDP across repeated Gaussian mechanism steps
and converts the accumulated RDP to an (epsilon, delta)-DP guarantee.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence


@dataclass
class RdpStepRecord:
    step_index: int
    sigma: float
    sampling_rate: float


class RenyiPrivacyAccountant:
    """Simple RDP accountant for Gaussian mechanism composition."""

    def __init__(
        self,
        orders: Sequence[float] | None = None,
        delta: float = 1e-5,
    ) -> None:
        if orders is None:
            orders = [1.25, 1.5, 2, 3, 4, 5, 8, 16, 32, 64]
        self.orders = [float(order) for order in orders if float(order) > 1.0]
        if not self.orders:
            raise ValueError("At least one RDP order > 1.0 is required")
        self.delta = float(delta)
        if not (0.0 < self.delta < 1.0):
            raise ValueError("delta must be in (0,1)")

        self._rdp_sums: Dict[float, float] = {order: 0.0 for order in self.orders}
        self._steps: List[RdpStepRecord] = []

    @staticmethod
    def _gaussian_rdp(order: float, sigma: float, sampling_rate: float) -> float:
        if math.isinf(sigma):
            return 0.0
        if sigma <= 0.0:
            raise ValueError("sigma must be > 0")
        q = min(1.0, max(0.0, float(sampling_rate)))
        if q == 0.0:
            return 0.0
        if q == 1.0:
            return order / (2.0 * sigma * sigma)
        return (q * q) * (order / (2.0 * sigma * sigma))

    def step(self, sigma: float, sampling_rate: float = 1.0) -> None:
        sigma = float(sigma)
        sampling_rate = float(sampling_rate)
        step_idx = len(self._steps) + 1
        self._steps.append(RdpStepRecord(step_idx, sigma, sampling_rate))

        for order in self.orders:
            self._rdp_sums[order] += self._gaussian_rdp(order, sigma, sampling_rate)

    def get_epsilon(self, delta: float | None = None) -> float:
        target_delta = self.delta if delta is None else float(delta)
        if not (0.0 < target_delta < 1.0):
            raise ValueError("delta must be in (0,1)")

        eps_candidates = []
        for order in self.orders:
            rdp_val = self._rdp_sums[order]
            eps = rdp_val + math.log(1.0 / target_delta) / (order - 1.0)
            eps_candidates.append(eps)
        return float(min(eps_candidates))

    def get_state(self) -> Dict:
        return {
            "orders": list(self.orders),
            "delta": float(self.delta),
            "steps": [
                {
                    "step": record.step_index,
                    "sigma": float(record.sigma),
                    "sampling_rate": float(record.sampling_rate),
                }
                for record in self._steps
            ],
            "rdp_by_order": {str(order): float(val) for order, val in self._rdp_sums.items()},
            "epsilon": self.get_epsilon(),
        }
