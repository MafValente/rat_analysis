"""Forecast remaining training sessions from configurable requirements."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_TRAINING_REQUIREMENTS = {
    "type1_level16": {
        "label": "type 1 at level 16",
        "session_type": 1,
        "minimum_training_level": 16,
        "required_sessions": 20,
    },
    "type2": {
        "label": "type 2",
        "session_type": 2,
        "minimum_training_level": None,
        "required_sessions": 20,
    },
    "type23": {
        "label": "type 23",
        "session_type": 23,
        "minimum_training_level": None,
        "required_sessions": 20,
    },
}


def portuguese_public_holidays(
    years,
    *,
    include_christmas_shutdown: bool = True,
) -> list[pd.Timestamp]:
    """Return Portuguese holidays and the configured Christmas shutdown.

    National holidays are included, but not municipal holidays.  When enabled,
    the Christmas shutdown runs from the Monday before Christmas through
    New Year's Day.  The first weekday after New Year's Day is available for
    training; for the current training year, training resumes on 4 January
    2027.
    """
    try:
        from dateutil.easter import easter
    except ImportError as exc:  # pragma: no cover - dateutil is a pandas dependency
        raise ImportError("Portuguese holiday dates require python-dateutil") from exc

    holidays = []
    for year in sorted({int(year) for year in years}):
        easter_day = pd.Timestamp(easter(year))
        holidays.extend(
            [
                pd.Timestamp(date(year, 1, 1)),
                easter_day - pd.Timedelta(days=2),  # Good Friday
                easter_day,
                pd.Timestamp(date(year, 4, 25)),
                pd.Timestamp(date(year, 5, 1)),
                easter_day + pd.Timedelta(days=60),  # Corpus Christi
                pd.Timestamp(date(year, 6, 10)),
                pd.Timestamp(date(year, 8, 15)),
                pd.Timestamp(date(year, 10, 5)),
                pd.Timestamp(date(year, 11, 1)),
                pd.Timestamp(date(year, 12, 1)),
                pd.Timestamp(date(year, 12, 8)),
                pd.Timestamp(date(year, 12, 25)),
            ]
        )
        if include_christmas_shutdown:
            shutdown_start = pd.Timestamp(date(year, 12, 25)) - pd.Timedelta(
                days=(pd.Timestamp(date(year, 12, 25)).weekday())
            )
            new_year = pd.Timestamp(date(year + 1, 1, 1))
            shutdown_end = new_year
            holidays.extend(pd.date_range(shutdown_start, shutdown_end, freq="D"))
    return holidays


def non_training_dates_from_config(
    config_path,
    *,
    years,
    data=None,
):
    """Return public holidays plus configured closure dates for ``data``.

    The CSV must contain ``date``, ``scope`` and optionally ``reason``.
    Supported scopes are ``all`` and ``experimenter:<name>``.  When ``data``
    contains an ``experimenter`` column, experimenter-specific dates are
    included only when that experimenter is present in the data.
    """
    dates = set(portuguese_public_holidays(years))
    config_path = Path(config_path)
    if not config_path.exists():
        return dates

    config = pd.read_csv(config_path)
    required = {"date", "scope"}
    missing = required.difference(config.columns)
    if missing:
        raise ValueError(
            f"Non-training date config is missing columns: {sorted(missing)}"
        )

    config["date"] = pd.to_datetime(
        config["date"], errors="coerce", format="mixed"
    ).dt.normalize()
    config["scope"] = config["scope"].astype(str).str.strip().str.lower()
    config = config[config["date"].notna()]

    dates.update(config.loc[config["scope"].eq("all"), "date"].tolist())

    experimenters = set()
    if data is not None and "experimenter" in data.columns:
        experimenters = set(
            data["experimenter"]
            .dropna()
            .astype(str)
            .str.strip()
            .str.lower()
        )

    for experimenter in experimenters:
        scope = f"experimenter:{experimenter}"
        dates.update(config.loc[config["scope"].eq(scope), "date"].tolist())

    return dates


def _working_day_after(date, working_days: int, holiday_dates=None):
    if pd.isna(date):
        return pd.NaT
    offset = (
        pd.offsets.CustomBusinessDay(holidays=holiday_dates)
        if holiday_dates is not None
        else pd.offsets.BDay()
    )
    return pd.Timestamp(date).normalize() + int(working_days) * offset


def _session_summary(df: pd.DataFrame) -> pd.DataFrame:
    required = {"animal", "session", "session_type", "training_level"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"Training forecast requires columns: {sorted(missing)}")

    work = df.copy()
    work["animal"] = work["animal"].astype(str).str.strip()
    work["session_num"] = pd.to_numeric(work["session"], errors="coerce")
    work["session_type_num"] = pd.to_numeric(work["session_type"], errors="coerce")
    work["training_level_num"] = pd.to_numeric(work["training_level"], errors="coerce")

    date_col = next(
        (column for column in ("source_date", "session_date", "date") if column in work.columns),
        None,
    )
    if date_col is None:
        work["session_date"] = pd.NaT
    else:
        work["session_date"] = pd.to_datetime(
            work[date_col], errors="coerce", format="mixed"
        ).dt.normalize()

    work = work.dropna(subset=["animal", "session_num"])
    return (
        work.groupby(["animal", "session_num"], as_index=False)
        .agg(
            session_type_num=("session_type_num", "first"),
            max_training_level=("training_level_num", "max"),
            session_date=("session_date", "min"),
        )
    )


def level16_schedule_summary(
    df: pd.DataFrame,
    *,
    expected_sessions: int = 10,
    holiday_dates=None,
) -> pd.DataFrame:
    """Summarize actual or expected progress to the first level-16 session."""
    sessions = _session_summary(df)
    rows = []
    for animal, animal_sessions in sessions.groupby("animal", sort=True):
        animal_sessions = animal_sessions.sort_values("session_num")
        first = animal_sessions.iloc[0]
        qualifying = animal_sessions[
            animal_sessions["session_type_num"].eq(1)
            & animal_sessions["max_training_level"].ge(16)
        ]
        if qualifying.empty:
            rows.append({
                "animal": animal,
                "sessions_to_level16": pd.NA,
                "level16_status": "not yet reached",
                "level16_schedule_session": int(first["session_num"]) + expected_sessions - 1,
                "level16_schedule_date": _working_day_after(
                    first["session_date"], expected_sessions - 1, holiday_dates
                ),
            })
        else:
            reached = qualifying.iloc[0]
            rows.append({
                "animal": animal,
                "sessions_to_level16": int(reached["session_num"] - first["session_num"] + 1),
                "level16_status": "reached",
                "level16_schedule_session": int(reached["session_num"]),
                "level16_schedule_date": reached["session_date"],
            })
    return pd.DataFrame(rows)


def forecast_training_completion(
    df: pd.DataFrame,
    requirements: Mapping[str, Mapping] | None = None,
    holiday_dates=None,
    as_of_date=None,
) -> pd.DataFrame:
    """Return per-animal progress and forecasted training milestones.

    Requirements are evaluated in dictionary order. Each requirement must
    contain ``session_type`` and ``required_sessions``; an optional
    ``minimum_training_level`` restricts which sessions count. Forecast dates
    are anchored at the later of the last observed session date and
    ``as_of_date`` (today by default), so missing days are not treated as
    completed training sessions.
    """
    requirements = requirements or DEFAULT_TRAINING_REQUIREMENTS
    if not requirements:
        raise ValueError("At least one training requirement is needed.")

    sessions = _session_summary(df)
    rows = []
    for animal, animal_sessions in sessions.groupby("animal", sort=True):
        animal_sessions = animal_sessions.sort_values("session_num")
        current_session = int(animal_sessions["session_num"].max())
        observed_date = animal_sessions["session_date"].dropna().max()
        requested_as_of = (
            pd.Timestamp(as_of_date).normalize()
            if as_of_date is not None
            else pd.Timestamp.now().normalize()
        )
        if pd.isna(observed_date):
            forecast_date = requested_as_of
        else:
            forecast_date = max(pd.Timestamp(observed_date).normalize(), requested_as_of)
        row = {
            "animal": animal,
            "current_session": current_session,
            "current_date": observed_date,
            "forecast_as_of_date": forecast_date,
        }
        remaining_total = 0
        completed_before = 0

        for key, requirement in requirements.items():
            session_type = float(requirement["session_type"])
            minimum_level = requirement.get("minimum_training_level")
            required = int(requirement["required_sessions"])

            mask = animal_sessions["session_type_num"].eq(session_type)
            if minimum_level is not None:
                mask &= animal_sessions["max_training_level"].ge(float(minimum_level))

            matching_sessions = animal_sessions.loc[mask].sort_values("session_num")
            completed = int(len(matching_sessions))
            remaining = max(required - completed, 0)
            row[f"{key}_completed"] = completed
            row[f"{key}_required"] = required
            row[f"{key}_remaining"] = remaining

            if completed >= required:
                milestone = matching_sessions.iloc[required - 1]
                row[f"{key}_start_session"] = pd.NA
                row[f"{key}_complete_session"] = int(milestone["session_num"])
                row[f"{key}_start_date"] = pd.NaT
                row[f"{key}_complete_date"] = milestone["session_date"]
            else:
                start_session = current_session + completed_before + 1
                end_session = start_session + remaining - 1
                row[f"{key}_start_session"] = start_session
                row[f"{key}_complete_session"] = end_session
                row[f"{key}_start_date"] = _working_day_after(
                    forecast_date, completed_before + 1, holiday_dates
                )
                row[f"{key}_complete_date"] = _working_day_after(
                    forecast_date, completed_before + remaining, holiday_dates
                )

            completed_before += remaining
            remaining_total += remaining

        row["remaining_sessions_total"] = remaining_total
        row["predicted_last_training_session"] = current_session + remaining_total
        row["predicted_last_training_date"] = _working_day_after(
            forecast_date, remaining_total, holiday_dates
        )
        row["predicted_last_training_day"] = (
            "Complete"
            if remaining_total == 0
            else row["predicted_last_training_date"]
        )
        rows.append(row)

    return pd.DataFrame(rows)


def resolve_forecast_baselines(
    forecast_input: pd.DataFrame,
    current_forecast: pd.DataFrame,
    *,
    baseline_date,
    baseline_path=None,
    requirements=None,
    holiday_dates=None,
) -> pd.DataFrame:
    """Return one immutable comparison forecast per animal.

    Existing animals are reconstructed from sessions available on or before
    ``baseline_date``.  Animals first seen after that date receive a baseline
    from their first run and retain it in ``baseline_path``.  The path is a
    separate local CSV so the detailed forecast history is never rewritten or
    used as the current status source.
    """
    baseline_date = pd.Timestamp(baseline_date).normalize()
    current = current_forecast.copy()
    current["animal"] = current["animal"].astype(str).str.strip()

    stored = pd.DataFrame()
    if baseline_path is not None and Path(baseline_path).exists():
        try:
            stored = pd.read_csv(baseline_path)
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError):
            stored = pd.DataFrame()
        if not stored.empty and "animal" in stored.columns:
            stored["animal"] = stored["animal"].astype(str).str.strip()
            stored["baseline_predicted_last_training_date"] = pd.to_datetime(
                stored.get("baseline_predicted_last_training_date"),
                errors="coerce", format="mixed",
            )
            stored = stored.drop_duplicates("animal", keep="first")

    date_col = next(
        (c for c in ("source_date", "session_date", "date") if c in forecast_input.columns),
        None,
    )
    if date_col is not None:
        dates = pd.to_datetime(forecast_input[date_col], errors="coerce", format="mixed").dt.normalize()
        historical_input = forecast_input.loc[dates.le(baseline_date)].copy()
    else:
        historical_input = forecast_input.iloc[0:0].copy()

    reconstructed = forecast_training_completion(
        historical_input,
        requirements=requirements,
        holiday_dates=holiday_dates,
        as_of_date=baseline_date,
    ) if not historical_input.empty else pd.DataFrame()
    if not reconstructed.empty:
        reconstructed = reconstructed[["animal", "predicted_last_training_date", "remaining_sessions_total"]].copy()
        reconstructed = reconstructed.rename(columns={
            "predicted_last_training_date": "baseline_predicted_last_training_date",
            "remaining_sessions_total": "baseline_remaining_sessions_total",
        })

    rows = []
    for _, row in current.iterrows():
        animal = str(row["animal"]).strip()
        old = stored.loc[stored["animal"].eq(animal)] if not stored.empty else pd.DataFrame()
        if not old.empty:
            baseline_date_value = old.iloc[0].get("baseline_predicted_last_training_date", pd.NaT)
            remaining_value = old.iloc[0].get("baseline_remaining_sessions_total", pd.NA)
            source = old.iloc[0].get("baseline_source", "stored")
        else:
            rebuilt = reconstructed.loc[reconstructed["animal"].eq(animal)] if not reconstructed.empty else pd.DataFrame()
            if not rebuilt.empty:
                baseline_date_value = rebuilt.iloc[0]["baseline_predicted_last_training_date"]
                remaining_value = rebuilt.iloc[0]["baseline_remaining_sessions_total"]
                source = "reconstructed_to_baseline_date"
            else:
                # A genuinely new animal has no pre-baseline sessions.
                baseline_date_value = row.get("predicted_last_training_date", pd.NaT)
                remaining_value = row.get("remaining_sessions_total", pd.NA)
                source = "first_run"
        rows.append({
            "animal": animal,
            "baseline_date": baseline_date,
            "baseline_predicted_last_training_date": baseline_date_value,
            "baseline_remaining_sessions_total": remaining_value,
            "baseline_source": source,
        })

    result = pd.DataFrame(rows)
    if baseline_path is not None and not result.empty:
        path = Path(baseline_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not stored.empty:
            result = pd.concat([stored, result], ignore_index=True, sort=False)
            result = result.drop_duplicates("animal", keep="first")
        result.to_csv(path, index=False)
    return result


def compare_forecast_to_baseline(current_forecast: pd.DataFrame, baselines: pd.DataFrame) -> pd.DataFrame:
    """Attach a fresh schedule status by comparing current dates to fixed baselines."""
    out = current_forecast.copy()
    out["animal"] = out["animal"].astype(str).str.strip()
    base = baselines.copy()
    base["animal"] = base["animal"].astype(str).str.strip()
    out = out.merge(
        base[["animal", "baseline_predicted_last_training_date"]],
        on="animal", how="left",
    )
    out["baseline_predicted_last_training_date"] = pd.to_datetime(
        out["baseline_predicted_last_training_date"], errors="coerce", format="mixed"
    )
    current_dates = pd.to_datetime(out["predicted_last_training_date"], errors="coerce", format="mixed")
    remaining = pd.to_numeric(out.get("remaining_sessions_total"), errors="coerce")
    statuses = []
    for new_date, old_date, remaining_value in zip(current_dates, out["baseline_predicted_last_training_date"], remaining):
        if pd.notna(remaining_value) and remaining_value <= 0:
            statuses.append("COMPLETE")
        elif pd.isna(old_date) or pd.isna(new_date):
            statuses.append("baseline")
        elif new_date < old_date:
            statuses.append("ahead")
        elif new_date > old_date:
            statuses.append("behind")
        else:
            statuses.append("on schedule")
    out["forecast_status"] = statuses
    out["previous_predicted_last_training_date"] = out["baseline_predicted_last_training_date"]
    return out
