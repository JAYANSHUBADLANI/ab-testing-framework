# A/B Testing Framework

[![tests](https://github.com/JAYANSHUBADLANI/ab-testing-framework/actions/workflows/tests.yml/badge.svg)](https://github.com/JAYANSHUBADLANI/ab-testing-framework/actions/workflows/tests.yml)

A small Python module for conversion rate experiments: two-proportion z-test, chi-square test, sample ratio check, minimum detectable effect, sample size planning and JSON reports. It is applied here to a real email experiment on 64,000 customers.

## Result: both emails worked, the men's email worked better

An online retailer randomly sent customers a men's merchandise email, a women's merchandise email, or nothing, and tracked them for two weeks.

| Compared with no email | Outcome | No email | Email | Lift (points) | 95% CI | Holm p-value |
|---|---|---|---|---|---|---|
| Men's email | Site visit | 10.62% | 18.28% | +7.66 | 7.00 to 8.32 | < 0.0001 |
| Men's email | Purchase | 0.57% | 1.25% | +0.68 | 0.50 to 0.86 | < 0.0001 |
| Women's email | Site visit | 10.62% | 15.14% | +4.52 | 3.89 to 5.16 | < 0.0001 |
| Women's email | Purchase | 0.57% | 0.88% | +0.31 | 0.15 to 0.47 | 0.0002 |

![Lift from each email with 95% confidence intervals](visuals/email_lift.png)

- **Head to head:** the men's email beat the women's by 3.14 points on visits (95% CI 2.43 to 3.84) and 0.37 points on purchases (0.17 to 0.56).
- **The split looks sound:** groups of 21,306, 21,307 and 21,387 fit the planned equal split (p = 0.90).
- **The test behaves as it should:** splitting the no email customers at random 5,000 times gave false alarms 4.5% of the time on visits and 5.7% on purchases, against a target of 5%.
- **Purchases need far more traffic than visits:** detecting the women's email lift with 80% power takes 860 customers per group for visits and 11,723 for purchases.

**Limits.** Two weeks of outcomes cannot separate new purchases from ones brought forward. There is no email cost or product margin in the data, so this does not show that the emails were profitable. It is a single campaign from 2008.

## Data

Kevin Hillstrom's [MineThatData email experiment](http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv) (2008). The CSV is not stored in this repo; `scripts/download_data.py` fetches it and checks that it is the same file used here.

## How to run

```bash
git clone https://github.com/JAYANSHUBADLANI/ab-testing-framework.git
cd ab-testing-framework
pip install -r requirements.txt
python scripts/download_data.py
jupyter notebook
```

| Notebook | What it does |
|---|---|
| `01_ab_test_analysis.ipynb` | Checks the split, tests both emails on visits and purchases, compares the two emails |
| `02_framework_demo.ipynb` | A/A check, sample size planning, JSON report |

Run the tests with `python -m pytest tests`. They do not need the dataset.

## Project structure

```
ab-testing-framework/
├── framework/ab_test.py      # the reusable module
├── notebooks/                # the two notebooks above
├── scripts/download_data.py
├── tests/test_ab_test.py
├── results/                  # CSV tables and report.json
├── visuals/                  # charts
└── requirements.txt
```

## Framework API - `framework/ab_test.py`

### `run_ztest()`
Two-proportion z-test for conversion rate experiments.

```python
from framework.ab_test import run_ztest

result = run_ztest(
    control_conversions   = 500,
    control_size          = 5000,
    treatment_conversions = 560,
    treatment_size        = 5000,
    alpha                 = 0.05,
    alternative           = "larger"   # "two-sided" | "larger" | "smaller"
)
# Returns: z_stat, p_value, significant, absolute_lift, relative_lift,
#          ci_lift (always two-sided), ci_control, ci_treatment
```

### `run_chi_square()`
Chi-square test of independence on a 2×2 contingency table.

```python
from framework.ab_test import run_chi_square

result = run_chi_square(
    control_conversions   = 500,
    control_size          = 5000,
    treatment_conversions = 560,
    treatment_size        = 5000,
)
# Returns: chi2_stat, p_value, dof, significant, cramers_v
```

### `check_srm()`
Sample ratio mismatch check: do the group sizes fit the planned split?

```python
from framework.ab_test import check_srm

result = check_srm([21306, 21307, 21387])   # equal split unless expected_shares is given
# Returns: chi2_stat, p_value, mismatch
```

### `calculate_mde()`
Minimum detectable effect for a given experiment size (two-sided test).

```python
from framework.ab_test import calculate_mde

result = calculate_mde(
    baseline_rate = 0.10,    # 10% baseline CVR
    n_per_group   = 5000,
    alpha         = 0.05,
    power         = 0.80,
)
# Returns: mde_absolute, mde_relative
```

### `calculate_sample_size()`
Required sample size per group to detect a target lift (two-sided test).

```python
from framework.ab_test import calculate_sample_size

result = calculate_sample_size(
    baseline_rate = 0.10,
    mde           = 0.02,    # detect a 2pp absolute lift
    alpha         = 0.05,
    power         = 0.80,
)
# Returns: n_per_group, total_n
```

### `generate_report()`
Save experiment results as a structured JSON report.

```python
from framework.ab_test import generate_report

generate_report(
    experiment_name = "Homepage Redesign Q2",
    results         = {"ztest": result, "chi_square": chi_result},
    path            = "results/report.json",
    metadata        = {"analyst": "Jayanshu Badlani"}
)
```

## Related

[landing-page-ab-test](https://github.com/JAYANSHUBADLANI/landing-page-ab-test) is a full write-up of one landing page test, from data cleaning to the final call.

## Author

**Jayanshu Badlani**
[GitHub](https://github.com/JAYANSHUBADLANI) | [LinkedIn](https://www.linkedin.com/in/jayanshu-badlani-b77478185)
