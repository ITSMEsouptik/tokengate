"""The gate scripts (scripts/gate/): their arithmetic, and the budget-burst check run
end to end on every CI push (real gateway and fake backend processes, a few seconds).

The overhead check is timing-sensitive on shared CI runners, so it runs by hand only.
"""
import subprocess
import sys

import pytest

from scripts.gate.servers import ROOT, percentile


@pytest.mark.parametrize("p, expected", [(50, 5), (95, 10), (99, 10), (10, 1), (100, 10)])
def test_percentile_is_nearest_rank(p, expected):
    assert percentile([float(v) for v in range(10, 0, -1)], p) == expected


def test_percentile_of_nothing_is_an_error():
    with pytest.raises(ValueError):
        percentile([], 50)


def test_budget_burst_gate_passes():
    r = subprocess.run([sys.executable, "-m", "scripts.gate.budget_burst", "--cap", "60", "--waves", "2",
                        "--wave-size", "20"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "GATE budget burst: PASS" in r.stdout
