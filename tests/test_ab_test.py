import csv
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import norm
from statsmodels.stats.proportion import proportions_ztest

from framework.ab_test import (
    calculate_mde,
    calculate_sample_size,
    check_srm,
    generate_report,
    run_chi_square,
    run_ztest,
)

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_ztest_matches_hand_calculation():
    r = run_ztest(500, 5000, 560, 5000)
    pooled = 1060 / 10000
    z = 0.012 / np.sqrt(pooled * (1 - pooled) * 2 / 5000)
    assert r["z_stat"] == pytest.approx(z, abs=1e-4)
    assert r["p_value"] == pytest.approx(2 * norm.sf(z), rel=1e-4)
    assert r["absolute_lift"] == pytest.approx(0.012)
    assert r["relative_lift"] == pytest.approx(0.12)


def test_lift_interval_matches_hand_calculation():
    r = run_ztest(500, 5000, 560, 5000)
    se = np.sqrt(0.1 * 0.9 / 5000 + 0.112 * 0.888 / 5000)
    assert r["ci_lift"] == pytest.approx([0.012 - 1.959964 * se, 0.012 + 1.959964 * se], abs=1e-6)


def test_direction_of_one_sided_test():
    assert run_ztest(500, 5000, 560, 5000, alternative="larger")["significant"]
    assert not run_ztest(560, 5000, 500, 5000, alternative="larger")["significant"]


def test_tiny_p_value_is_not_rounded_to_zero():
    assert 0 < run_ztest(1000, 20000, 2000, 20000)["p_value"] < 1e-50


def test_chi_square_is_z_squared():
    args = (500, 5000, 560, 5000)
    z, chi = run_ztest(*args), run_chi_square(*args)
    assert chi["chi2_stat"] == pytest.approx(z["z_stat"] ** 2, abs=1e-3)
    assert chi["p_value"] == pytest.approx(z["p_value"], rel=1e-4)


def test_srm():
    assert not check_srm([5000, 5050])["mismatch"]
    assert check_srm([5000, 5500])["mismatch"]
    assert not check_srm([9000, 1000], expected_shares=[0.9, 0.1])["mismatch"]
    with pytest.raises(ValueError):
        check_srm([100, 100], expected_shares=[0.9, 0.2])


def test_sample_size_delivers_the_requested_power():
    plan = calculate_sample_size(0.10, 0.02, power=0.80)
    rng = np.random.default_rng(0)
    n = plan["n_per_group"]
    a, b = rng.binomial(n, 0.10, 4000), rng.binomial(n, 0.12, 4000)
    wins = np.mean([proportions_ztest([y, x], [n, n])[1] < 0.05 for x, y in zip(a, b)])
    assert wins == pytest.approx(0.80, abs=0.025)


def test_mde_shrinks_with_the_square_root_of_n():
    small, large = calculate_mde(0.1, 1000), calculate_mde(0.1, 4000)
    assert small["mde_absolute"] == pytest.approx(2 * large["mde_absolute"], abs=2e-6)


@pytest.mark.parametrize("call", [
    lambda: run_ztest(11, 10, 1, 10),
    lambda: run_ztest(1, 0, 1, 10),
    lambda: run_ztest(1, 10, 1, 10, alternative="greater"),
    lambda: run_chi_square(1, 10, -1, 10),
    lambda: calculate_mde(0, 100),
    lambda: calculate_sample_size(0.1, 0),
    lambda: calculate_sample_size(0.9, 0.2),
])
def test_bad_inputs_are_rejected(call):
    with pytest.raises(ValueError):
        call()


def test_report_is_written(tmp_path):
    path = tmp_path / "out" / "report.json"
    generate_report("demo", {"a": 1}, path=str(path), metadata={"b": 2})
    saved = json.loads(path.read_text())
    assert saved["experiment"] == "demo" and saved["results"] == {"a": 1} and saved["metadata"] == {"b": 2}


def test_committed_results_follow_from_the_counts():
    with open(RESULTS / "arm_counts.csv") as f:
        counts = {row["segment"]: row for row in csv.DictReader(f)}
    assert sum(int(row["customers"]) for row in counts.values()) == 64000
    control = counts["No E-Mail"]
    with open(RESULTS / "email_vs_control.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4
    for row in rows:
        arm, outcome = counts[row["email"]], row["outcome"]
        r = run_ztest(int(control[outcome]), int(control["customers"]), int(arm[outcome]), int(arm["customers"]))
        assert float(row["lift_pts"]) == pytest.approx(r["absolute_lift"] * 100, abs=1e-4)
        assert float(row["p_value"]) == pytest.approx(r["p_value"], rel=1e-4)
