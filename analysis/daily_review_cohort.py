"""Fast, in-memory cohort rendering for Daily Animal Review."""
from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import Pipeline.biased_blocks as bb
from analysis.training_forecast import (
    DEFAULT_TRAINING_REQUIREMENTS,
    forecast_training_completion,
    non_training_dates_from_config,
)


def filter_daily_review_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the same session-23 unbiased-block RT filter as Notebook 2."""
    out = df.copy()
    session_type = pd.to_numeric(out.get("session_type"), errors="coerce")
    short_duration = pd.to_numeric(out.get("short_duration"), errors="coerce")
    keep_non_23 = ~session_type.eq(23)
    keep_23 = pd.Series(False, index=out.index, dtype=bool)
    type23 = out[session_type.eq(23)].copy()
    if not type23.empty:
        labeled = bb.add_biased_block_condition(
            type23, biased_session_types=(23,), unbiased_rt_session_types=(),
            short_duration_value=None,
        )
        keep_23 = out.index.isin(labeled.index[labeled["block_condition"].eq("unbiased")])
    block = pd.to_numeric(out.get("block"), errors="coerce")
    stim_dur = pd.to_numeric(out.get("stim_dur"), errors="coerce")
    keep_23_block1_rt = session_type.eq(23) & block.eq(1) & (
        short_duration.eq(0) | stim_dur.eq(6000)
    )
    return out[keep_non_23 | (keep_23 & short_duration.eq(0)) | keep_23_block1_rt].copy()


def _date_column(df: pd.DataFrame) -> str | None:
    return next((c for c in ("source_date", "session_date", "date") if c in df.columns), None)


def make_forecast_timeline(
    df: pd.DataFrame,
    *,
    line: str,
    holiday_dates,
    requirements=DEFAULT_TRAINING_REQUIREMENTS,
    deceased_animals: set[str] | None = None,
    complete_animals: set[str] | None = None,
):
    """Return the Notebook 6-style observed/projected session timeline."""
    if df.empty or "animal" not in df.columns:
        return None
    date_col = _date_column(df)
    if date_col is None:
        return None
    work = df.copy()
    work["animal"] = work["animal"].astype(str).str.strip()
    work["date"] = pd.to_datetime(work[date_col], errors="coerce", format="mixed").dt.normalize()
    work["session_num"] = pd.to_numeric(work.get("session"), errors="coerce")
    work["stype"] = pd.to_numeric(work.get("session_type"), errors="coerce")
    work["level_num"] = pd.to_numeric(work.get("training_level"), errors="coerce")
    sessions = (work.dropna(subset=["date", "session_num"])
        .groupby(["animal", "session_num"], as_index=False)
        .agg(date=("date", "min"), stype=("stype", "first"), max_level=("level_num", "max")))
    forecasts = forecast_training_completion(work, requirements=requirements, holiday_dates=holiday_dates)
    if forecasts.empty:
        return None
    forecasts["animal"] = forecasts["animal"].astype(str).str.strip()
    forecasts["_n"] = pd.to_numeric(forecasts["animal"].str.extract(r"(\d+)")[0], errors="coerce")
    forecasts = forecasts.sort_values(["_n", "animal"], na_position="last").reset_index(drop=True)
    colors = {1: "#2F80ED", 2: "#F28E2B", 23: "#8E5BB7"}
    names = {1: "Type 1 at level 16", 2: "Type 2", 23: "Type 23"}
    holidays = {pd.Timestamp(x).normalize() for x in (holiday_dates or [])}
    deceased_animals = {str(a).strip() for a in (deceased_animals or set())}
    complete_animals = {str(a).strip() for a in (complete_animals or set())}
    fig, ax = plt.subplots(figsize=(16, max(7, .34 * len(forecasts) + 2)))
    for i, row in forecasts.iterrows():
        animal = row["animal"]
        observed = sessions[sessions["animal"].eq(animal)]
        for _, item in observed.iterrows():
            stype = pd.to_numeric(item["stype"], errors="coerce")
            if pd.notna(stype) and int(stype) in colors:
                observed_color = colors[int(stype)]
                if int(stype) == 1 and pd.to_numeric(item["max_level"], errors="coerce") < 16:
                    observed_color = "#A0A0A0"
                ax.barh(i, .82, left=mdates.date2num(item["date"]), height=.58,
                        color=observed_color, alpha=.98)
        for key, typ in (("type1_level16", 1), ("type2", 2), ("type23", 23)):
            if animal in deceased_animals or animal in complete_animals:
                continue
            n = pd.to_numeric(row.get(f"{key}_remaining"), errors="coerce")
            start = row.get(f"{key}_start_date")
            if pd.isna(n) or int(n) <= 0 or pd.isna(start):
                continue
            day, made = pd.Timestamp(start).normalize(), 0
            while made < int(n):
                if day.weekday() < 5 and day not in holidays:
                    ax.barh(i, .82, left=mdates.date2num(day), height=.58,
                            color=colors[typ], alpha=.22)
                    made += 1
                day += pd.Timedelta(days=1)
        if animal not in deceased_animals and (animal in complete_animals or pd.to_numeric(row.get("remaining_sessions_total"), errors="coerce") == 0):
            last = pd.to_datetime(row.get("predicted_last_training_date"), errors="coerce")
            if pd.notna(last):
                ax.text(mdates.date2num(last) + 1, i, "Complete", va="center")
    ax.set_yticks(range(len(forecasts)), forecasts["animal"])
    line_color = {"CNTNAP2": "#168C8C", "SHANK3": "#9B2948"}.get(str(line).strip(), "#333333")
    for tick in ax.get_yticklabels(): tick.set_color(line_color)
    ax.invert_yaxis(); ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b %Y")); ax.tick_params(axis="x", rotation=45)
    ax.set_xlabel("Training date"); ax.set_ylabel("Animal")
    ax.set_title("Observed and projected training sessions"); ax.grid(axis="x", alpha=.25, linestyle="--")
    handles = ([Patch(color=colors[t], alpha=.98, label=f"{names[t]} — observed") for t in (1, 2, 23)]
               + [Patch(color="#A0A0A0", alpha=.98, label="Type 1 before level 16 — observed")]
               + [Patch(color=colors[t], alpha=.22, label=f"{names[t]} — projected") for t in (1, 2, 23)])
    ax.legend(handles=handles, bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    fig.tight_layout()
    return fig
