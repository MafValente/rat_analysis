"""Animal-level post-event analyses for ASD group comparisons.

The functions in this module deliberately keep abort rows in the input.  A
post-event observation is the first completed trial later in the *same
animal/session* with matching ABL and ILD (and matching short duration when
both rows have one), so intervening fixation aborts do not break a repetition.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from analysis import psychometric as Psychometric
from Helpers import DataHelpers
from GroupComparison.plots import apply_50_tick_labels
from Pipeline.group_comparison import GENOTYPE_COLORS


def _numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def prepare_post_event_data(
    df: pd.DataFrame,
    *,
    training_min: int | None = 16,
    session_min: int | None = 0,
    session_type_values: Sequence[int] | None = (1,),
    short_duration_values: Sequence[int] | None = (0,),
    stim_dur_values: Sequence[int] | None = None,
    filter_mode: str = "or",
    drop_repeat_trials: bool = False,
) -> pd.DataFrame:
    """Apply Notebook 03 filters without removing abort rows."""
    out = df.copy()
    if training_min is not None and "training_level" in out:
        out = out[_numeric(out["training_level"]) >= training_min]
    if session_min is not None and "session" in out:
        out = out[_numeric(out["session"]) >= session_min]
    if drop_repeat_trials and "trial_is_repeat" in out:
        out = out[~out["trial_is_repeat"].astype(bool)]

    masks = []
    if session_type_values is not None:
        masks.append(_numeric(out["session_type"]).isin(list(session_type_values)))
    if short_duration_values is not None:
        wanted = set(_numeric(pd.Series(list(short_duration_values))).dropna())
        duration = pd.Series(False, index=out.index)
        if "short_duration" in out:
            duration |= _numeric(out["short_duration"]).isin(wanted)
        if 0 in wanted and "stim_dur" in out:
            duration |= _numeric(out["stim_dur"]).eq(6000)
        masks.append(duration)
    if stim_dur_values is not None:
        masks.append(_numeric(out["stim_dur"]).isin(list(stim_dur_values)))
    if masks:
        mask = masks[0]
        for other in masks[1:]:
            mask = mask | other if filter_mode.lower() == "or" else mask & other
        out = out[mask]

    for col in ("ABL", "ILD", "trial", "session", "success", "timed_rt", "timed_mt", "cnp_time"):
        if col in out:
            out[col] = _numeric(out[col])
    if "abort_type" not in out:
        out["abort_type"] = ""
    out["abort_type"] = out["abort_type"].fillna("").astype(str).str.strip()
    # In these datasets, success==1 means correct; any non-zero success value
    # is a completed response (incorrect responses are retained as completed).
    out["completed"] = out["success"].ne(0) if "success" in out else False
    out["correct"] = out["success"].eq(1) if "success" in out else False
    out["initiated"] = ~out["abort_type"].str.upper().eq("CNP")
    if "animal" not in out:
        raise KeyError("post-event analysis requires an 'animal' column")
    if "genotype" not in out:
        out["genotype"] = "all"
    sort_cols = [c for c in ("line", "cohort", "animal", "session", "trial") if c in out]
    if sort_cols:
        out = out.sort_values(sort_cols, kind="stable")
    return out.reset_index(drop=True)


def _same_stimulus(event: pd.Series, candidate: pd.Series) -> bool:
    for col in ("ABL", "ILD"):
        a, b = event.get(col, np.nan), candidate.get(col, np.nan)
        if pd.isna(a) or pd.isna(b) or float(a) != float(b):
            return False
    # Duration is an additional guard when both rows report it.  If it is
    # unavailable on either row, ABL+ILD remain the reliable repetition keys.
    if "short_duration" in event.index and "short_duration" in candidate.index:
        a, b = event["short_duration"], candidate["short_duration"]
        if pd.notna(a) and pd.notna(b) and float(a) != float(b):
            return False
    return True


def _event_mask(df: pd.DataFrame, condition: str) -> pd.Series:
    abort = df["abort_type"].str.upper()
    if condition == "mistake":
        known_abort = {"CNP", "RT-", "FIXATION", "MT+", "MT-", "ABORT"}
        return df["completed"] & ~df["correct"] & ~abort.isin(known_abort)
    if condition in {"correct", "success"}:
        return df["correct"]
    if condition in {"RT-", "rt_abort"}:
        return abort.eq("RT-")
    if condition in {"all_abort", "any_abort"}:
        return abort.ne("")
    if condition == "CNP":
        return abort.eq("CNP")
    raise ValueError(f"Unknown post-event condition: {condition}")


def match_following_trials(df: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Return event rows paired with the first matching completed trial."""
    if "trial" not in df:
        raise KeyError("post-event matching requires a numeric 'trial' column")
    group_cols = [c for c in ("line", "cohort", "animal", "session") if c in df]
    key_cols = group_cols + ["ABL", "ILD"]
    work = df.copy()
    work = work[_event_mask(work, condition) | work["completed"]].copy()
    work = work[work["ABL"].notna() & work["ILD"].notna() & work["trial"].notna()].copy()
    if work.empty:
        return pd.DataFrame()
    work["__row_id"] = work.index
    events = work[_event_mask(work, condition)].copy()
    completed = work[work["completed"]].copy()
    if events.empty or completed.empty:
        return pd.DataFrame()

    sort_cols = key_cols + ["trial"]
    completed = completed.sort_values(sort_cols, kind="stable")
    events = events.sort_values(sort_cols, kind="stable")

    def _forward_match(left: pd.DataFrame, right: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        """Find the next completed trial in each stimulus/session group.

        This is equivalent to the previous ``merge_asof`` implementation but
        avoids repeatedly sorting and materialising the full right-hand table
        for every event condition.
        """
        result = []
        right_small = right[by + ["trial", "__row_id"]].copy()
        for key, right_group in right_small.groupby(by, dropna=False, sort=False):
            if not isinstance(key, tuple):
                key = (key,)
            left_mask = np.ones(len(left), dtype=bool)
            for col, value in zip(by, key):
                left_mask &= left[col].eq(value).to_numpy()
            left_group = left.loc[left_mask, by + ["trial", "__row_id"]]
            if left_group.empty:
                continue
            right_group = right_group.sort_values("trial", kind="stable")
            right_trials = right_group["trial"].to_numpy()
            left_trials = left_group["trial"].to_numpy()
            positions = np.searchsorted(right_trials, left_trials, side="right")
            valid = positions < len(right_group)
            if not valid.any():
                continue
            left_ids = left_group["__row_id"].to_numpy()[valid]
            following_ids = right_group["__row_id"].to_numpy()[positions[valid]]
            result.append(pd.DataFrame({
                "__row_id": left_ids,
                "__following_id": following_ids,
            }))
        return pd.concat(result, ignore_index=True) if result else pd.DataFrame(
            columns=["__row_id", "__following_id"]
        )

    # Prefer an exact short-duration match when both rows report duration;
    # otherwise fall back to the requested ABL+ILD match.
    exact = pd.DataFrame(index=events.index)
    if "short_duration" in events and "short_duration" in completed:
        e_exact = events[events["short_duration"].notna()].copy()
        c_exact = completed[completed["short_duration"].notna()].copy()
        if not e_exact.empty and not c_exact.empty:
            exact = _forward_match(e_exact, c_exact, key_cols + ["short_duration"])[["__row_id", "__following_id"]]
            exact = exact.set_index("__row_id")

    base = _forward_match(events, completed, key_cols)[["__row_id", "__following_id"]].set_index("__row_id")
    matched = base.copy()
    if not exact.empty:
        matched.loc[exact.index, "__following_id"] = exact["__following_id"]
    matched = matched.dropna(subset=["__following_id"])
    if matched.empty:
        return pd.DataFrame()

    event_rows = df.loc[matched.index].copy()
    following_rows = df.loc[matched["__following_id"].astype(int)].copy()
    event_rows.index = matched.index
    following_rows.index = matched.index
    records = []
    for event, following in zip(event_rows.to_dict("records"), following_rows.to_dict("records")):
        record = {f"event_{k}": v for k, v in event.items()}
        record.update({f"following_{k}": v for k, v in following.items()})
        record["following_accuracy"] = float(bool(following.get("correct", False)))
        for key in ("animal", "genotype", "line", "cohort", "dataset_key", "session"):
            if key in event:
                record[key] = event[key]
        record["condition"] = condition
        records.append(record)
    return pd.DataFrame(records)


def _animal_metric(rows: pd.DataFrame, value_col: str, condition: str) -> pd.DataFrame:
    if rows.empty or value_col not in rows:
        return pd.DataFrame(columns=["animal", "genotype", "condition", "ILD", "value"])
    work = rows.copy()
    work["ILD"] = _numeric(work["following_ILD"] if "following_ILD" in work else work["ILD"])
    work["value"] = _numeric(work[value_col])
    keys = [c for c in ("animal", "genotype", "line", "cohort", "dataset_key") if c in work]
    keys += ["ILD"]
    out = work.dropna(subset=["value", "ILD"]).groupby(keys, dropna=False)["value"].mean().reset_index()
    out["condition"] = condition
    return out


def _same_psychometric_points(rows: pd.DataFrame, condition: str) -> pd.DataFrame:
    """Use the established project psychometric calculation per animal."""
    if rows.empty:
        return pd.DataFrame(columns=["animal", "genotype", "line", "cohort", "condition", "ILD", "value"])
    points = []
    for animal_key, sub in rows.groupby("animal", sort=False, dropna=False):
        try:
            # Reuse the established point calculation exactly, but skip the
            # expensive individual curve fits because this diagnostic figure
            # plots points and genotype means rather than fitted curves.
            results = Psychometric.compute_psychometrics_by_ABL(
                sub, model="my_psycho", min_ilds_for_fit=10**9
            )
        except (KeyError, TypeError, ValueError):
            continue
        for abl, result in results.items():
            ilds = np.asarray(result.get("ILDs", []), dtype=float)
            values = np.asarray(result.get("PropLeft", []), dtype=float)
            for ild, value in zip(ilds, values):
                if not np.isfinite(ild) or not np.isfinite(value):
                    continue
                row = {
                    "animal": animal_key,
                    "genotype": sub["genotype"].iloc[0] if "genotype" in sub else "all",
                    "condition": condition,
                    "ABL": abl,
                    "ILD": ild,
                    "value": value,
                }
                for col in ("line", "cohort", "dataset_key"):
                    if col in sub:
                        row[col] = sub[col].iloc[0]
                points.append(row)
    if not points:
        return pd.DataFrame(columns=["animal", "genotype", "condition", "ILD", "value"])
    points = pd.DataFrame(points)
    # First average ABLs within each animal, then average animals by genotype.
    keys = [c for c in ("animal", "genotype", "line", "cohort", "dataset_key", "condition", "ILD") if c in points]
    return points.groupby(keys, dropna=False)["value"].mean().reset_index()


def analyze_post_events(df: pd.DataFrame, conditions: Iterable[str] = ("baseline", "correct", "mistake", "RT-", "any_abort")) -> dict[str, pd.DataFrame]:
    """Compute animal-level performance and trial-volume tables."""
    conditions = list(dict.fromkeys(conditions))
    performance = []
    event_counts = []
    baseline = df[df["completed"]].copy()
    baseline["following_ILD"] = baseline["ILD"]
    baseline["following_success"] = baseline["success"]
    baseline["following_accuracy"] = baseline["correct"].astype(float)
    baseline["following_timed_rt"] = baseline.get("timed_rt", np.nan)
    baseline["following_timed_mt"] = baseline.get("timed_mt", np.nan)
    baseline["animal"] = baseline["animal"].astype(str)
    if "genotype" not in baseline:
        baseline["genotype"] = "all"
    for condition in conditions:
        rows = baseline if condition == "baseline" else match_following_trials(df, condition)
        if condition != "baseline" and rows.empty:
            continue
        # Psychometric points use the same established calculation as the
        # main group-comparison notebook, rather than treating success as a
        # left/right response or fitting a simplified accuracy curve.
        if condition == "baseline":
            psycho_source = rows.copy()
        else:
            following_cols = [col for col in rows.columns if col.startswith("following_")]
            psycho_source = rows[following_cols].rename(columns={
                col: col.removeprefix("following_")
                for col in following_cols
            }).copy()
            for identity in ("animal", "genotype", "line", "cohort", "dataset_key"):
                if identity in rows:
                    psycho_source[identity] = rows[identity].to_numpy()
        psycho = _same_psychometric_points(psycho_source, condition)
        if not psycho.empty:
            psycho["metric"] = "accuracy"
            performance.append(psycho)

        for source, target in (("following_timed_rt", "RT"), ("following_timed_mt", "MT")):
            if source in rows:
                table = _animal_metric(rows, source, condition)
                if not table.empty:
                    table["metric"] = target
                    performance.append(table)
        if condition != "baseline":
            keys = [c for c in ("event_animal", "event_genotype", "event_line", "event_cohort") if c in rows]
            if keys:
                counts = rows.groupby(keys, dropna=False).size().reset_index(name="n_following")
                counts = counts.rename(columns={"event_animal": "animal", "event_genotype": "genotype", "event_line": "line", "event_cohort": "cohort"})
                counts["condition"] = condition
                event_counts.append(counts)

    performance_df = pd.concat(performance, ignore_index=True) if performance else pd.DataFrame()
    group_performance = (
        performance_df.groupby(["genotype", "condition", "metric", "ILD"], dropna=False)["value"]
        .agg(mean="mean", sem=lambda x: x.std(ddof=1) / np.sqrt(x.notna().sum()) if x.notna().sum() > 1 else np.nan, n="count")
        .reset_index() if not performance_df.empty else pd.DataFrame()
    )

    # Trial counts and initiation latency are always computed from raw filtered rows.
    count_keys = [c for c in ("animal", "genotype", "line", "cohort") if c in df]
    session_keys = count_keys + (["session"] if "session" in df else [])
    session_counts = df.groupby(session_keys, dropna=False).agg(
        initiated=("initiated", "sum"), completed=("completed", "sum"), trials=("animal", "size")
    ).reset_index()
    if "cnp_time" in df:
        cnp = df[df["cnp_time"].notna()].groupby(session_keys)["cnp_time"].median().reset_index(name="median_cnp_time")
        session_counts = session_counts.merge(cnp, on=session_keys, how="left")
    else:
        session_counts["median_cnp_time"] = np.nan
    counts = session_counts.groupby(count_keys, dropna=False).agg(
        initiated=("initiated", "mean"), completed=("completed", "mean"), trials=("trials", "mean"),
        n_sessions=("trials", "size"), median_cnp_time=("median_cnp_time", "median"),
    ).reset_index()
    return {
        "animal_performance": performance_df,
        "group_performance": group_performance,
        "event_counts": pd.concat(event_counts, ignore_index=True) if event_counts else pd.DataFrame(),
        "animal_trial_counts": counts,
        "session_trial_counts": session_counts,
    }


def plot_post_event_performance(
    result: dict,
    *,
    conditions: Sequence[str] | None = None,
    genotypes: Sequence[str] | None = None,
    figsize=(16, 12),
):
    """Plot animal-level genotype means for accuracy, RT and MT."""
    data = result["group_performance"].copy()
    if genotypes is not None:
        selected = {str(value).strip().lower() for value in genotypes}
        data = data[data["genotype"].astype(str).str.strip().str.lower().isin(selected)]
    conditions = list(conditions or data["condition"].drop_duplicates())
    metrics = [("accuracy", "Psychometric accuracy"), ("RT", "Reaction time"), ("MT", "Movement time")]
    # Keep the psychometric panel square and place the three metrics in one
    # row so the psychometric, RT, and MT panels are directly comparable.
    fig, axes = plt.subplots(1, len(metrics), figsize=(18, 6), constrained_layout=False)
    axes = np.atleast_1d(axes)
    colors = {
        str(g): GENOTYPE_COLORS.get(str(g).lower(), f"C{i % 10}")
        for i, g in enumerate(data["genotype"].dropna().unique())
    }
    condition_styles = {
        "baseline": ("-", "o"),
        "correct": ("--", "s"),
        "mistake": (":", "^"),
        "RT-": ("-.", "D"),
        "rt_abort": ("-.", "D"),
        "any_abort": ((0, (5, 2, 1, 2)), "X"),
        "all_abort": ((0, (5, 2, 1, 2)), "X"),
        "CNP": ((0, (1, 1)), "P"),
    }
    for ax, (metric, title) in zip(axes, metrics):
        for genotype, sub in data[data["metric"].eq(metric)].groupby("genotype", dropna=False):
            for condition in conditions:
                cur = sub[sub["condition"].eq(condition)].sort_values("ILD")
                if cur.empty: continue
                style, marker = condition_styles.get(condition, ("--", "o"))
                display_ild = DataHelpers.shift_ILD_for_ABL50(cur["ILD"])
                ax.plot(
                    display_ild, cur["mean"], marker=marker, linestyle=style,
                    color=colors.get(str(genotype), "0.5"), label=f"{genotype} — {condition}",
                )
            
        ax.set_box_aspect(1)
        ax.set_title(title); ax.grid(alpha=.25)
        ax.set_ylabel("Accuracy" if metric == "accuracy" else metric)
        if metric == "accuracy":
            ax.set_ylim(0, 1.05)
        ax.set_xlim(-19, 19)
        apply_50_tick_labels(ax, xlim=(-19, 19))
        ax.set_xlabel("ILD (dB)")
    # One shared legend keeps the square panels unobstructed.  Labels are
    # collected from the first panel because the same genotype/condition
    # traces are drawn in each metric panel.
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles, labels, loc="center left", bbox_to_anchor=(0.81, 0.5),
            fontsize=9, frameon=False, borderaxespad=0.0,
        )
    fig.subplots_adjust(left=0.07, right=0.79, bottom=0.14, top=0.88, wspace=0.35)
    return fig


def plot_post_event_trial_metrics(
    result: dict,
    *,
    genotypes: Sequence[str] | None = None,
    figsize=(14, 7),
):
    data = result["animal_trial_counts"].copy()
    if genotypes is not None:
        selected = {str(value).strip().lower() for value in genotypes}
        data = data[data["genotype"].astype(str).str.strip().str.lower().isin(selected)]
    metrics = [
        ("initiated", "Initiated trials", "Mean trials per session (trials)"),
        ("completed", "Completed trials", "Mean trials per session (trials)"),
        ("median_cnp_time", "Median time to CNP", "Median time to CNP (s)"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (col, title, ylabel) in zip(axes, metrics):
        if col not in data: continue
        groups = data.groupby("genotype", dropna=False)[col].apply(list)
        ax.boxplot(groups.tolist(), labels=[str(x) for x in groups.index])
        ax.set_title(title); ax.set_xlabel("Genotype"); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=.25)
    return fig
