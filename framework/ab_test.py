from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from scipy.stats import chi2_contingency, chisquare, norm
from statsmodels.stats.proportion import proportions_ztest, proportion_confint


def _round_p(p_value: float) -> float:
    # Significant digits, not decimals, so a very small p-value is not stored as 0.
    return float(f"{float(p_value):.6g}")


def _check_counts(conversions: int, size: int, group: str) -> None:
    if size < 1:
        raise ValueError(f"{group}_size must be a positive integer.")
    if not 0 <= conversions <= size:
        raise ValueError(f"{group}_conversions must be between 0 and {group}_size.")


def run_ztest(
    control_conversions: int,
    control_size: int,
    treatment_conversions: int,
    treatment_size: int,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> dict:
    _check_counts(control_conversions, control_size, "control")
    _check_counts(treatment_conversions, treatment_size, "treatment")

    control_cvr = control_conversions / control_size
    treatment_cvr = treatment_conversions / treatment_size

    if alternative not in ("two-sided", "larger", "smaller"):
        raise ValueError("alternative must be 'two-sided', 'larger', or 'smaller'")

    count = np.array([treatment_conversions, control_conversions])
    nobs = np.array([treatment_size, control_size])

    z_stat, p_value = proportions_ztest(count, nobs, alternative=alternative)

    ci_control = proportion_confint(control_conversions, control_size, alpha=alpha, method="normal")
    ci_treatment = proportion_confint(treatment_conversions, treatment_size, alpha=alpha, method="normal")

    absolute_lift = treatment_cvr - control_cvr
    se_diff = np.sqrt(
        control_cvr * (1 - control_cvr) / control_size
        + treatment_cvr * (1 - treatment_cvr) / treatment_size
    )
    margin = norm.ppf(1 - alpha / 2) * se_diff
    relative_lift = absolute_lift / control_cvr if control_cvr > 0 else float("nan")

    return {
        "test": "two-proportion z-test",
        "alternative": alternative,
        "alpha": alpha,
        "control_cvr": round(control_cvr, 6),
        "treatment_cvr": round(treatment_cvr, 6),
        "absolute_lift": round(absolute_lift, 6),
        "relative_lift": round(relative_lift, 6),
        "z_stat": round(float(z_stat), 4),
        "p_value": _round_p(p_value),
        "significant": bool(p_value < alpha),
        "ci_lift": [round(float(absolute_lift - margin), 6), round(float(absolute_lift + margin), 6)],
        "ci_control": [round(ci_control[0], 6), round(ci_control[1], 6)],
        "ci_treatment": [round(ci_treatment[0], 6), round(ci_treatment[1], 6)],
        "control_n": control_size,
        "treatment_n": treatment_size,
    }


def run_chi_square(
    control_conversions: int,
    control_size: int,
    treatment_conversions: int,
    treatment_size: int,
    alpha: float = 0.05,
) -> dict:
    _check_counts(control_conversions, control_size, "control")
    _check_counts(treatment_conversions, treatment_size, "treatment")

    contingency = np.array([
        [treatment_conversions, treatment_size - treatment_conversions],
        [control_conversions, control_size - control_conversions],
    ])

    chi2_stat, p_value, dof, expected = chi2_contingency(contingency, correction=False)

    n = contingency.sum()
    cramers_v = np.sqrt(chi2_stat / (n * (min(contingency.shape) - 1)))

    return {
        "test": "chi-square test of independence",
        "alpha": alpha,
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": _round_p(p_value),
        "dof": int(dof),
        "significant": bool(p_value < alpha),
        "cramers_v": round(float(cramers_v), 6),
        "contingency_table": contingency.tolist(),
        "expected_table": [[round(v, 2) for v in row] for row in expected.tolist()],
    }


def check_srm(
    group_sizes: list[int],
    expected_shares: Optional[list[float]] = None,
    alpha: float = 0.01,
) -> dict:
    """Sample ratio mismatch: do the group sizes fit the planned split?"""
    sizes = np.array(group_sizes)
    shares = np.full(len(sizes), 1 / len(sizes)) if expected_shares is None else np.array(expected_shares)
    if len(shares) != len(sizes) or not np.isclose(shares.sum(), 1):
        raise ValueError("expected_shares must have one share per group and sum to 1.")

    chi2_stat, p_value = chisquare(sizes, f_exp=shares * sizes.sum())

    return {
        "test": "sample ratio mismatch",
        "alpha": alpha,
        "group_sizes": sizes.tolist(),
        "chi2_stat": round(float(chi2_stat), 4),
        "p_value": _round_p(p_value),
        "mismatch": bool(p_value < alpha),
    }


def calculate_mde(
    baseline_rate: float,
    n_per_group: int,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    if not (0 < baseline_rate < 1):
        raise ValueError("baseline_rate must be between 0 and 1 (exclusive).")
    if n_per_group < 1:
        raise ValueError("n_per_group must be a positive integer.")

    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)
    p = baseline_rate
    se = np.sqrt(2 * p * (1 - p) / n_per_group)
    mde = (z_alpha + z_beta) * se

    return {
        "mde_absolute": round(float(mde), 6),
        "mde_relative": round(float(mde / baseline_rate), 6),
        "baseline_rate": baseline_rate,
        "n_per_group": n_per_group,
        "alpha": alpha,
        "power": power,
    }


def calculate_sample_size(
    baseline_rate: float,
    mde: float,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict:
    if not (0 < baseline_rate < 1):
        raise ValueError("baseline_rate must be between 0 and 1 (exclusive).")
    if mde <= 0:
        raise ValueError("mde must be a positive number.")
    if baseline_rate + mde >= 1:
        raise ValueError("baseline_rate + mde must be below 1.")

    z_alpha = norm.ppf(1 - alpha / 2)
    z_beta = norm.ppf(power)

    p1 = baseline_rate
    p2 = baseline_rate + mde
    p_bar = (p1 + p2) / 2

    numerator = (z_alpha * np.sqrt(2 * p_bar * (1 - p_bar)) +
                 z_beta * np.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    denominator = (p2 - p1) ** 2
    n = int(np.ceil(numerator / denominator))

    return {
        "n_per_group": n,
        "total_n": n * 2,
        "baseline_rate": baseline_rate,
        "treatment_rate": round(p2, 6),
        "mde": mde,
        "alpha": alpha,
        "power": power,
    }


def generate_report(
    experiment_name: str,
    results: dict | list[dict],
    path: str = "results/report.json",
    metadata: Optional[dict] = None,
) -> str:
    os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)

    report = {
        "experiment": experiment_name,
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results": results,
    }

    if metadata:
        report["metadata"] = metadata

    with open(path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"Report saved: {path}")
    return path


if __name__ == "__main__":
    print("Running self-test...\n")

    z = run_ztest(500, 5000, 560, 5000, alpha=0.05, alternative="larger")
    print("Z-test result:")
    print(json.dumps(z, indent=2))

    chi = run_chi_square(500, 5000, 560, 5000)
    print("\nChi-square result:")
    print(json.dumps(chi, indent=2))

    mde = calculate_mde(baseline_rate=0.10, n_per_group=5000)
    print("\nMDE result:")
    print(json.dumps(mde, indent=2))

    ss = calculate_sample_size(baseline_rate=0.10, mde=0.02)
    print("\nSample size result:")
    print(json.dumps(ss, indent=2))

    generate_report(
        experiment_name="self-test",
        results={"ztest": z, "chi_square": chi, "mde": mde, "sample_size": ss},
        path="results/self_test_report.json",
    )
    print("\nSelf-test complete.")
