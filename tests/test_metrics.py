import pandas as pd
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_rate_empty_dataframe_returns_zero():
    df = pd.DataFrame(columns=["employee_id", "attrition"])
    assert attrition_rate(df) == 0.0


def test_attrition_rate_all_leavers():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["Yes", "Yes"]})
    assert attrition_rate(df) == 100.0


def test_attrition_rate_no_leavers():
    df = pd.DataFrame({"employee_id": [1, 2], "attrition": ["No", "No"]})
    assert attrition_rate(df) == 0.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_calculates_correct_rates():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5],
            "department": ["Sales", "Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "Yes", "No", "No", "No"],
        }
    )
    result = attrition_by_department(df)
    sales = result[result["department"] == "Sales"].iloc[0]
    hr = result[result["department"] == "HR"].iloc[0]
    assert sales["attrition_rate"] == 66.67
    assert hr["attrition_rate"] == 0.0


def test_attrition_by_department_sorted_descending_by_rate():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "HR", "HR", "IT", "IT"],
            "attrition": ["Yes", "No", "Yes", "Yes", "No", "No"],
        }
    )
    result = attrition_by_department(df)
    rates = list(result["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "overtime": ["Yes", "Yes", "No", "No"],
            "attrition": ["Yes", "No", "No", "No"],
        }
    )
    result = attrition_by_overtime(df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_calculates_correct_rates():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "overtime": ["Yes", "Yes", "No", "No"],
            "attrition": ["Yes", "No", "No", "No"],
        }
    )
    result = attrition_by_overtime(df)
    yes_row = result[result["overtime"] == "Yes"].iloc[0]
    no_row = result[result["overtime"] == "No"].iloc[0]
    assert yes_row["attrition_rate"] == 50.0
    assert no_row["attrition_rate"] == 0.0


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2],
            "monthly_income": [4000, 6000],
            "attrition": ["Yes", "No"],
        }
    )
    result = average_income_by_attrition(df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_calculates_correct_means():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "monthly_income": [3000, 5000, 6000, 8000],
            "attrition": ["Yes", "Yes", "No", "No"],
        }
    )
    result = average_income_by_attrition(df)
    yes_row = result[result["attrition"] == "Yes"].iloc[0]
    no_row = result[result["attrition"] == "No"].iloc[0]
    assert yes_row["avg_monthly_income"] == 4000.0
    assert no_row["avg_monthly_income"] == 7000.0


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 2, 3, 4],
            "attrition": ["Yes", "No", "No", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_attrition_rate_is_within_tier_not_share_of_leavers():
    # Tier 1 has 2 employees, both left  → rate must be 100%, not 66.67%
    # Tier 2 has 2 employees, none left  → rate must be 0%
    # If the old bug (dividing by total leavers=2) were present:
    #   tier 1 would show 100% and tier 2 would show 0% only by coincidence here,
    #   so we pick numbers that distinguish the two formulas clearly.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 1, 2, 2, 2],
            "attrition": ["Yes", "No", "No", "Yes", "Yes", "No"],
        }
    )
    result = satisfaction_summary(df)
    tier1 = result[result["job_satisfaction"] == 1].iloc[0]
    tier2 = result[result["job_satisfaction"] == 2].iloc[0]
    # Within-tier rates: tier1 = 1/3 = 33.33%, tier2 = 2/3 = 66.67%
    # Share-of-leavers (old bug): tier1 = 1/3 = 33.33%, tier2 = 2/3 = 66.67%
    # Those happen to coincide here, so use a case where they differ:
    # tier1: 2 employees, 2 leavers → 100%; tier2: 4 employees, 1 leaver → 25%
    df2 = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 2, 2, 2, 2],
            "attrition": ["Yes", "Yes", "Yes", "No", "No", "No"],
        }
    )
    result2 = satisfaction_summary(df2)
    tier1 = result2[result2["job_satisfaction"] == 1].iloc[0]
    tier2 = result2[result2["job_satisfaction"] == 2].iloc[0]
    assert tier1["attrition_rate"] == 100.0   # 2 leavers / 2 employees
    assert tier2["attrition_rate"] == 25.0    # 1 leaver / 4 employees
    # Old bug would give: tier1 = 2/3*100 = 66.67, tier2 = 1/3*100 = 33.33


def test_satisfaction_summary_sorted_ascending_by_satisfaction():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [3, 1, 4, 2],
            "attrition": ["No", "Yes", "No", "No"],
        }
    )
    result = satisfaction_summary(df)
    assert list(result["job_satisfaction"]) == [1, 2, 3, 4]
