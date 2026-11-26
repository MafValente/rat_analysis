#!/usr/bin/env python3
"""Create one StimDur PDF with compact animal pages followed by group pages."""
from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from io import StringIO, BytesIO
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import matplotlib.image as mpimg
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Helpers.DataHelpers as DataHelpers
from Pipeline.stimdur import (
    DEFAULT_STIM_DURS,
    build_stimdur_views,
    build_view_colors,
    build_view_labels,
    load_stimdur_data,
    prepare_unbiased_stimdur_comparison,
    plot_stimdur_comparison,
)
from StimDur.config import FilterConfig, PlotStyle, StimDurComparisonConfig

SESSION_TARGET = 20


def _parse_args():
    parser = argparse.ArgumentParser(
        description="Create a compact-animal plus group StimDur PDF."
    )
    parser.add_argument("--line", required=True)
    parser.add_argument("--cohort", nargs="+", required=True)
    parser.add_argument("--dataset", nargs="*", default=None,
                        help="Optional dataset keys such as SHANK3:cohort2.")
    parser.add_argument("--comparison", default="genotypes",
                        choices=("genotypes", "datasets", "lines", "cohorts", "experimentor"))
    parser.add_argument("--split-by", default="none",
                        choices=("none", "dataset", "line", "cohort"))
    parser.add_argument("--genotypes", nargs="+", default=("wt", "het", "hom"))
    parser.add_argument(
        "--include-kreg",
        action="store_true",
        help="Include the slower kernel-regression group figures.",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _ensure_duration_fields_by_dataset(df):
    """Match Notebook 04's duration-field normalization."""
    out = df.copy()
    groups = (
        out.groupby("dataset_key", dropna=False).groups
        if "dataset_key" in out.columns
        else {"all": out.index}
    )

    for _, idx in groups.items():
        sub = out.loc[idx].copy()
        short = (
            pd.to_numeric(sub["short_duration"], errors="coerce")
            if "short_duration" in sub.columns
            else pd.Series(np.nan, index=sub.index, dtype=float)
        )
        stim = (
            pd.to_numeric(sub["stim_dur"], errors="coerce")
            if "stim_dur" in sub.columns
            else pd.Series(np.nan, index=sub.index, dtype=float)
        )

        if stim.notna().sum() == 0 and "sound_index" in sub.columns:
            sub = DataHelpers.add_stim_dur(
                sub,
                sound_col="sound_index",
                session_col="session_type",
                out_col="stim_dur",
                type1_value=6000,
            )
            stim = pd.to_numeric(sub["stim_dur"], errors="coerce")

        session2 = pd.to_numeric(
            sub["session_type"], errors="coerce"
        ).eq(2)
        stim_as_short = stim.copy()
        stim_as_short.loc[session2 & stim.eq(6000)] = 0
        stim_as_short.loc[~session2] = np.nan

        out.loc[idx, "short_duration"] = short.fillna(stim_as_short)
        if "stim_dur" not in out.columns:
            out["stim_dur"] = np.nan
        out.loc[idx, "stim_dur"] = stim

    out["short_duration"] = pd.to_numeric(out["short_duration"], errors="coerce")
    out["stim_dur"] = pd.to_numeric(out["stim_dur"], errors="coerce")
    return out


def _prepare(df, views, view_colors, view_pretty):
    # The preparation helpers can print one line per JND.  Keep the terminal
    # output focused on report progress instead.
    with redirect_stdout(StringIO()):
        return prepare_unbiased_stimdur_comparison(
            df=df,
            views=views,
            stim_durs=DEFAULT_STIM_DURS,
            cfg=StimDurComparisonConfig(
                error_mode="individuals",
                skip_psy_fits=(50,),
                ild_shift_for_abl50=True,
            ),
            fcfg=FilterConfig(
                training_min=16,
                session_min=13,
                session_min_datasets=(("CNTNAP2", "cohort2"),),
                drop_repeat_trials=True,
                session_type_values=[2],
            ),
            style=PlotStyle(
                title_fs=24,
                label_fs=25,
                tick_fs=24,
                legend_fs=16,
            ),
            view_colors=view_colors,
            view_pretty=view_pretty,
            unbiased_session_types=(2,),
            biased_session_types=(),
        )


def _write_animal_page(pdf, animal, detailed, performance, session_count):
    """Write one animal page containing both figure families."""
    page = Figure(figsize=(24, 28), facecolor="white")
    FigureCanvasAgg(page)
    page.text(
        0.04,
        0.975,
        f"Stimulus-duration review — {animal}",
        ha="left",
        va="top",
        fontsize=26,
        fontweight="bold",
        color="#222222",
    )
    page.text(
        0.04,
        0.945,
        f"Sessions analysed: {session_count}/{SESSION_TARGET}",
        ha="left",
        va="top",
        fontsize=18,
        color="#444444",
    )

    detailed_ax = page.add_axes([0.035, 0.505, 0.93, 0.41])
    performance_ax = page.add_axes([0.035, 0.075, 0.93, 0.35])

    detailed_ax.text(
        0.0, 1.015, "RT, MT, and psychometric measures",
        transform=detailed_ax.transAxes,
        ha="left", va="bottom", fontsize=18, fontweight="bold",
        color="#333333",
    )
    performance_ax.text(
        0.0, 1.015, "Accuracy across stimulus durations",
        transform=performance_ax.transAxes,
        ha="left", va="bottom", fontsize=18, fontweight="bold",
        color="#333333",
    )

    for ax, source in (
        (detailed_ax, detailed),
        (performance_ax, performance),
    ):
        ax.set_axis_off()
        buffer = BytesIO()
        source.savefig(
            buffer,
            format="png",
            dpi=180,
            bbox_inches="tight",
        )
        buffer.seek(0)
        ax.imshow(mpimg.imread(buffer))
        buffer.close()

    pdf.savefig(page, dpi=200)
    page.clear()
    plt.close(page)
    plt.close(detailed)
    plt.close(performance)


def main():
    args = _parse_args()
    selections = (
        [(args.line, cohort) for cohort in args.cohort]
        if args.dataset is None
        else [tuple(item.split(":", 1)) for item in args.dataset]
    )

    data = load_stimdur_data(
        lines=[args.line],
        cohorts=args.cohort,
        dataset_selections=selections,
    )
    df = _ensure_duration_fields_by_dataset(data["df_plot"])

    group_views = build_stimdur_views(
        df,
        comparison=args.comparison,
        split_by=args.split_by,
        genotypes=args.genotypes,
    )
    group_labels = build_view_labels(group_views)
    group_colors = build_view_colors(group_views)
    print(
        f"Loaded {len(df):,} rows from {len(data['selections'])} dataset(s).",
        flush=True,
    )
    print("Preparing group analysis...", flush=True)
    group_bundle = _prepare(df, group_views, group_colors, group_labels)
    group_out = plot_stimdur_comparison(
        bundle=group_bundle,
        views=group_views,
        # Include per-view genotype figures, per-stimulus-duration group
        # figures, and performance summaries. K-regression is opt-in.
        plot_mode="all" if args.include_kreg else "report",
        show=False,
        abls=(20, 40, 60),
        absilds=(1, 2, 4, 8, 16),
    )

    animals = sorted(df["animal"].dropna().astype(str).str.strip().unique())
    print("Preparing individual-animal RT/MT/psychometric analysis...", flush=True)
    animal_views = build_stimdur_views(
        df,
        comparison="animals",
        genotypes=None,
    )
    animal_labels = build_view_labels(animal_views)
    animal_colors = build_view_colors(animal_views)
    animal_bundle = _prepare(df, animal_views, animal_colors, animal_labels)

    # Some animals are present in the merged cohort but have no usable type-2
    # rows after the Notebook 04 filters.  Do not let one such animal abort
    # the entire report.
    eligible_animal_views = []
    skipped_animals = []
    for view in animal_views:
        prepared_for_animal = animal_bundle["prepared"].get(view.name, {})
        has_abl_data = any(
            isinstance(tables.get(key), pd.DataFrame)
            and not tables[key].empty
            and "ABL" in tables[key].columns
            for tables in prepared_for_animal.values()
            for key in ("rt_group", "mt_group", "psy_group")
        )
        if has_abl_data:
            eligible_animal_views.append(view)
        else:
            skipped_animals.append(view.name)

    if skipped_animals:
        print(
            "Skipping animals without usable type-2 ABL data: "
            + ", ".join(skipped_animals),
            flush=True,
        )

    animal_views = eligible_animal_views
    animals = [view.name for view in animal_views]
    animal_out = plot_stimdur_comparison(
        bundle=animal_bundle,
        views=animal_views,
        # One 4x3 figure per animal: RT, MT, and psychometric panels
        # across the active stimulus durations.
        plot_mode="by_view",
        show=False,
        abls=(20, 40, 60),
        absilds=(1, 2, 4, 8, 16),
    )
    animal_performance_out = plot_stimdur_comparison(
        bundle=animal_bundle,
        views=animal_views,
        plot_mode="performance_by_view",
        show=False,
        abls=(20, 40, 60),
        absilds=(1, 2, 4, 8, 16),
    )

    output = args.output or (
        ROOT / "outputs" / "stim_duration" / args.line
        / "_".join(args.cohort) / "stim_duration_report.pdf"
    )
    output.parent.mkdir(parents=True, exist_ok=True)

    with PdfPages(output) as pdf:
        pdf.infodict()["Title"] = (
            f"Stimulus duration report — {args.line} / {', '.join(args.cohort)}"
        )

        print(f"Writing {len(animals)} individual animal page(s)...", flush=True)
        for index, animal in enumerate(animals, start=1):
            print(
                f"  animal {index}/{len(animals)}: {animal}",
                flush=True,
            )
            detailed = animal_out["figures"]["by_view"].get(animal)
            performance = animal_performance_out["figures"]["performance_by_view"].get(animal)
            if detailed is None or performance is None:
                continue
            animal_data = animal_bundle["df_by_view"].get(animal)
            if animal_data is not None and "session" in animal_data.columns:
                session_count = animal_data["session"].nunique()
            else:
                session_count = "unknown"
            _write_animal_page(
                pdf,
                animal,
                detailed,
                performance,
                session_count,
            )

        print("Entering group-analysis pages...", flush=True)
        for family_name, family in group_out["figures"].items():
            if isinstance(family, dict):
                for figure in family.values():
                    pdf.savefig(figure, bbox_inches="tight")
                    plt.close(figure)
            else:
                pdf.savefig(family, bbox_inches="tight")
                plt.close(family)

    print(f"StimDur PDF: {output}")
    print(f"Animal pages: {len(animals)}")
    print("Group figures appended.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
