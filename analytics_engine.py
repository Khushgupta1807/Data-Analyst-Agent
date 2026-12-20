"""Validated, declarative operations for the CSV analysis graph."""

import operator
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Calculation(Spec):
    name: str = Field(min_length=1)
    left: str
    op: Literal["+", "-", "*", "/"]
    right: str | float


class Filter(Spec):
    column: str
    op: Literal["=", "!=", ">", ">=", "<", "<=", "in", "contains"]
    value: str | float | bool | list[str | float]


class Ranking(Spec):
    by: str
    direction: Literal["top", "bottom"]
    n: int = Field(ge=1, le=1000)


class Plan(Spec):
    metrics: list[str] = Field(default_factory=list, max_length=20)
    operation: Literal["sum", "mean", "median", "min", "max", "count"] = "sum"
    group: str | None = None
    calculations: list[Calculation] = Field(default_factory=list, max_length=20)
    filters: list[Filter] = Field(default_factory=list, max_length=20)
    margin: tuple[str, str] | None = None
    date: str | None = None
    period: Literal["day", "month", "quarter", "year"] = "year"
    change: Literal["previous", "yoy", "endpoints"] | None = None
    years: tuple[int, int] | None = None
    rank: Ranking | None = None
    mode: Literal["summary", "correlation", "outliers", "rows"] = "summary"

    @model_validator(mode="after")
    def check(self):
        if len(set(self.metrics)) != len(self.metrics):
            raise ValueError("Duplicate metrics")
        if (self.change or self.years) and not self.date:
            raise ValueError("Time comparisons require a date or year column")
        if self.years and self.years[0] >= self.years[1]:
            raise ValueError("Use two increasing years")
        if self.mode != "summary" and (self.date or self.margin or self.change):
            raise ValueError("Date and margin require summary mode")
        if self.mode == "correlation" and (
            len(self.metrics) < 2 or self.group or self.rank
        ):
            raise ValueError(
                "Use at least two metrics without grouping or ranking for correlation"
            )
        if self.mode != "summary" and not self.metrics:
            raise ValueError("Specify numeric metrics")
        return self


GUIDE = """Return only one JSON object. Choose exact column names. Omit unused keys.
metrics: array of numeric column names. operation: sum (default), mean, median, min, max, count.
group: optional category. For text-only data use metrics:[], operation:count and a group.
calculations: ordered row formulas [{"name":"Profit","left":"Revenue","op":"-","right":"Cost"}]
using + - * / and a column or numeric constant on right. Include new names in metrics.
filters: AND list [{"column":"Region","op":"=","value":"West"}], ops = != > >= < <= in (list) contains.
mode: summary (default), rows (individual records), correlation (Pearson, 2+ metrics, no group),
outliers (IQR on each metric, optionally within group).
margin: ["Profit","Revenue"] computes aggregate Margin % separately.
date: date or year column. period: day/month/quarter/year. change: previous (adjacent calendar
period), yoy (same period last year), endpoints (first to last). years:[2024,2025] inclusive.
For year-over-year growth and margin by region use
{"metrics":["Revenue"],"group":"Region","margin":["Profit","Revenue"],"date":"Year",
"period":"year","change":"yoy","years":[2024,2025]}.
rank: {"by":"Revenue","direction":"top","n":5} or bottom. Use rows for individual rankings.
Change columns are named Revenue growth %, Margin change pp. For multiple competing
extremes omit rank so all groups can be compared. Never invent columns or calculate the answer."""


def subset(data, condition):
    series = data[condition.column]
    value = condition.value
    if condition.op == "contains":
        return series.astype("string").str.contains(
            str(value), regex=False, na=False, case=False
        )
    if isinstance(value, list) != (condition.op == "in"):
        raise ValueError("Only in accepts a list of values")
    if pd.api.types.is_numeric_dtype(series):
        value = pd.to_numeric(value)
    if condition.op == "in":
        return series.isin(value)
    ops = {
        "=": operator.eq,
        "!=": operator.ne,
        ">": operator.gt,
        "<": operator.lt,
        ">=": operator.ge,
        "<=": operator.le,
    }
    return series.notna() & ops[condition.op](series, value)


def time_index(series, period):
    freq = {"day": "D", "month": "M", "quarter": "Q", "year": "Y"}[period]
    text = series.astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    years = text.str.fullmatch(r"\d{4}").fillna(False)
    if years.any() and period != "year":
        raise ValueError("Year-only values require annual periods")
    dates = pd.to_datetime(text, format="mixed", errors="coerce", utc=True)
    if (series.notna() & dates.isna()).any():
        raise ValueError("Unparseable dates. Select a valid date or year column.")
    return dates.dt.tz_localize(None).dt.to_period(freq)


def compare(table, plan, keys):
    groups = keys[:-1]
    if plan.change == "endpoints":
        first, last = table.Period.min(), table.Period.max()
        if first == last:
            raise ValueError("Two distinct periods are required")
        offset = last.ordinal - first.ordinal
        table = table[table.Period.isin([first, last])]
    else:
        offset = {"year": 1, "quarter": 4, "month": 12, "day": 1}[plan.period]
        if plan.change == "previous":
            offset = 1
    base = table.copy()
    base["Base period"] = base.Period
    if plan.change == "yoy" and plan.period == "day":
        shifted = base.Period.dt.to_timestamp() + pd.DateOffset(years=1)
        base = base[shifted.dt.day == base.Period.dt.day].copy()
        base["Period"] = shifted.loc[base.index].dt.to_period("D")
    else:
        base["Period"] = base.Period + offset
    values = [col for col in table if col not in groups + ["Period"]]
    joined = table.merge(
        base, on=keys, suffixes=("", " baseline"), validate="one_to_one"
    )
    for col in values:
        before = joined[col + " baseline"]
        delta = joined[col] - before
        if col == "Margin %":
            joined["Margin change pp"] = delta
        else:
            joined[col + " growth %"] = 100 * delta / before.replace(0, np.nan)
    return joined


def summarize(data, plan):
    keys = [plan.group] if plan.group else []
    if plan.date:
        if "Period" in data and plan.date != "Period":
            raise ValueError("Period is reserved for time grouping")
        data = data.assign(Period=time_index(data[plan.date], plan.period))
        if plan.years:
            data = data[data.Period.dt.year.between(*plan.years)]
        keys.append("Period")
    if not keys:
        data = data.assign(__overall=0)
    grouped = data.groupby(keys or ["__overall"], observed=True)
    selected = grouped[plan.metrics]
    if plan.operation == "sum":
        result = selected.sum(min_count=1)
    else:
        result = selected.agg(plan.operation)
    if plan.margin:
        profit, revenue = plan.margin
        paired = data.dropna(subset=[profit, revenue]).groupby(
            keys or ["__overall"], observed=True
        )
        result["Margin %"] = (
            100 * paired[profit].sum() / paired[revenue].sum().replace(0, np.nan)
        )
    elif not plan.metrics:
        result["Count"] = grouped.size()
    table = result.reset_index(drop=not keys)
    if plan.change:
        table = compare(table, plan, keys)
    if plan.date:
        table["Period"] = table.Period.astype(str)
        if plan.change:
            table["Base period"] = table["Base period"].astype(str)
    return table


def outliers(data, plan):
    frames = []
    for metric in plan.metrics:
        values = data[metric]
        if plan.group:
            grouped = data.groupby(plan.group, observed=True)[metric]
            low = grouped.transform("quantile", q=0.25)
            high = grouped.transform("quantile", q=0.75)
        else:
            low, high = values.quantile([0.25, 0.75])
        spread = 1.5 * (high - low)
        bounds = pd.DataFrame(
            {"Value": values, "Lower": low - spread, "Upper": high + spread}
        )
        bounds["Metric"] = metric
        bounds["Record"] = data.index + 1
        if plan.group:
            bounds[plan.group] = data[plan.group]
        frames.append(bounds[(values < bounds.Lower) | (values > bounds.Upper)])
    return pd.concat(frames, ignore_index=True)


def calculate(data, plan):
    data = data.copy()
    arithmetic = {
        "+": operator.add,
        "-": operator.sub,
        "*": operator.mul,
        "/": operator.truediv,
    }
    for calc in plan.calculations:
        if calc.name in data:
            raise ValueError("Calculated names must be new")
        left = pd.to_numeric(data[calc.left]).astype(float)
        right = (
            pd.to_numeric(data[calc.right])
            if isinstance(calc.right, str)
            else calc.right
        )
        data[calc.name] = arithmetic[calc.op](left, right).replace(
            [np.inf, -np.inf], np.nan
        )
    for condition in plan.filters:
        data = data.loc[subset(data, condition)]
    if plan.group and (plan.group not in data or plan.group in plan.metrics):
        raise ValueError("Use a separate existing grouping column")
    for col in [*plan.metrics, *(plan.margin or ())]:
        if col not in data.select_dtypes(include="number"):
            raise ValueError(f"Expected numeric column: {col}")
    if not plan.metrics and not plan.margin and plan.operation != "count":
        raise ValueError("Select metrics or use count")
    if plan.mode == "summary":
        table = summarize(data, plan)
    elif plan.mode == "correlation":
        table = data[plan.metrics].corr(min_periods=2)
    elif plan.mode == "outliers":
        table = outliers(data, plan)
    else:
        table = data[([plan.group] if plan.group else []) + plan.metrics].copy()
        table.insert(0, "Record", data.index + 1)
    if plan.rank:
        rank = plan.rank
        if rank.by not in table.select_dtypes(include="number"):
            raise ValueError(
                f"Rank by a numeric result column from {list(table.columns)}"
            )
        table = (
            table.dropna(subset=[rank.by])
            .sort_values(rank.by, ascending=rank.direction == "bottom", kind="stable")
            .head(rank.n)
        )
    return table
