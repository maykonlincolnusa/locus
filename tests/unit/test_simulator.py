"""Unit tests for the deterministic Urban Event Simulator."""

from __future__ import annotations

import pytest
from tools.simulator.simulate import SimulatorConfig, generate, run_simulation


@pytest.mark.parametrize(
    "scenario",
    ["baseline", "hotspot_burst", "multi_type_convergence", "duplicate_burst"],
)
def test_simulator_reproducible_across_scenarios(scenario: str) -> None:
    cfg = SimulatorConfig(seed=42, rate_per_s=20.0, duration_s=2, cells=50, scenario=scenario)  # type: ignore[arg-type]
    s1 = list(generate(cfg))
    s2 = list(generate(cfg))
    assert s1 == s2
    assert len(s1) == 40


def test_simulator_stdout_summary() -> None:
    cfg = SimulatorConfig(seed=7, rate_per_s=25.0, duration_s=2, cells=30, target="stdout")
    summary = run_simulation(cfg)
    assert summary["generated"] == 50
    assert summary["delivered"] == 50
