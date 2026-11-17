from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

os.environ.setdefault("JUPYTER_CONFIG_DIR", str(ROOT / ".jupyter"))
os.environ.setdefault("JUPYTER_DATA_DIR", str(ROOT / ".jupyter_data"))
os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(ROOT / ".jupyter_runtime"))

from analysis.daily_merge import get_animals_for_cohort, get_base_dir
from analysis.training_forecast import (
    DEFAULT_TRAINING_REQUIREMENTS,
    forecast_training_completion,
    non_training_dates_from_config,
)
from Pipeline.daily_review_report import save_cohort_report


DEFAULT_NOTEBOOK = ROOT / "notebooks" / "ASD" / "02_daily_animal_review.ipynb"


def subject_file_for_animal(animal: str) -> str:
    return f"merged_{animal}.csv"


def level16_type1_bouts(line: str, cohort: str, animal: str) -> str:
    """Return consecutive qualifying level-16/type-1 session counts."""
    path = Path(get_base_dir(line, cohort)) / subject_file_for_animal(animal)
    try:
        data = pd.read_csv(
            path,
            usecols=["session", "session_type", "training_level"],
        )
    except (OSError, ValueError, pd.errors.ParserError):
        return "unknown", None, None, None
    sessions = (
        data.assign(
            session_num=pd.to_numeric(data["session"], errors="coerce"),
            session_type_num=pd.to_numeric(data["session_type"], errors="coerce"),
            training_level_num=pd.to_numeric(data["training_level"], errors="coerce"),
        )
        .dropna(subset=["session_num"])
        .groupby("session_num", as_index=False)
        .agg(
            session_type_num=("session_type_num", "first"),
            max_training_level=("training_level_num", "max"),
        )
        .sort_values("session_num")
    )
    qualifying = sessions.loc[
        sessions["session_type_num"].eq(1)
        & sessions["max_training_level"].ge(16),
        "session_num",
    ].astype(int).tolist()
    type2_count = int(sessions["session_type_num"].eq(2).sum())
    type23_count = int(sessions["session_type_num"].eq(23).sum())
    if not qualifying:
        return "none", 0, type2_count, type23_count
    bouts = []
    start = previous = qualifying[0]
    for session in qualifying[1:]:
        if session != previous + 1:
            bouts.append(previous - start + 1)
            start = session
        previous = session
    bouts.append(previous - start + 1)
    return " + ".join(str(value) for value in bouts), len(qualifying), type2_count, type23_count


def load_forecast_texts(line: str, cohort: str) -> dict[str, str]:
    """Load the latest cohort forecast as text for the vector PDF overlay."""
    history_path = ROOT / "outputs" / "training_forecast_history.csv"
    if not history_path.exists():
        return {}
    try:
        history = pd.read_csv(history_path)
    except (pd.errors.ParserError, OSError):
        return {}
    required = {"animal", "calculated_on"}
    if not required.issubset(history.columns):
        return {}
    # Notebook 2 history rows predate line/cohort columns.  The batch command
    # supplies the line/cohort context, so all rows in this history file are
    # treated as belonging to the current report.
    history["calculated_on"] = pd.to_datetime(
        history["calculated_on"], errors="coerce", format="mixed"
    )
    history = history.loc[
        history["calculated_on"].notna()
        & history.get("forecast_status", pd.Series(index=history.index)).notna()
    ].copy()
    history = history.sort_values("calculated_on").drop_duplicates(
        "animal", keep="last"
    )
    texts = {}
    for _, row in history.iterrows():
        animal = str(row["animal"]).strip()
        current_forecast = row
        current_path = Path(get_base_dir(line, cohort)) / subject_file_for_animal(animal)
        try:
            current_data = pd.read_csv(current_path, low_memory=False)
            current_forecast = forecast_training_completion(
                current_data,
                requirements=DEFAULT_TRAINING_REQUIREMENTS,
                holiday_dates=non_training_dates_from_config(
                    ROOT / "config" / "non_training_dates.csv",
                    years=range(pd.Timestamp.now().year - 1, pd.Timestamp.now().year + 6),
                    data=current_data,
                ),
            ).iloc[0]
        except (OSError, ValueError, pd.errors.ParserError, IndexError):
            pass
        day = current_forecast.get(
            "predicted_last_training_day",
            current_forecast.get("predicted_last_training_date", ""),
        )
        sequence, current_type1_count, current_type2_count, current_type23_count = level16_type1_bouts(
            line, cohort, str(row["animal"]).strip()
        )
        if current_type1_count is None:
            sequence = str(row.get("type1_level16_completed", ""))
        type2_count = (
            current_type2_count
            if current_type2_count is not None
            else row.get("type2_completed", "")
        )
        type23_count = (
            current_type23_count
            if current_type23_count is not None
            else row.get("type23_completed", "")
        )
        main_text = (
            f"Training forecast — type 1 at level 16: "
            f"{sequence}/{current_forecast.get('type1_level16_required', row.get('type1_level16_required', ''))}; "
            f"type 2: {type2_count}/{current_forecast.get('type2_required', row.get('type2_required', ''))}; "
            f"type 23: {type23_count}/{current_forecast.get('type23_required', row.get('type23_required', ''))}; "
            f"remaining: {current_forecast.get('remaining_sessions_total', row.get('remaining_sessions_total', ''))}; "
            f"predicted final day: {day}"
        )
        status = str(row.get("forecast_status", "")).strip()
        remaining = pd.to_numeric(current_forecast.get("remaining_sessions_total"), errors="coerce")
        if pd.notna(remaining) and remaining <= 0:
            status = "COMPLETE"
        status_color = {
            "ahead": "#16803A",
            "behind": "#C62828",
            "COMPLETE": "#16803A",
        }.get(status, "black")
        texts[str(row["animal"]).strip()] = (
            main_text,
            f"Schedule status: {status}",
            status_color,
        )
    return texts


def latest_training_level_for_animal(line: str, cohort: str, animal: str) -> int:
    path = Path(get_base_dir(line, cohort)) / subject_file_for_animal(animal)
    if not path.exists():
        raise FileNotFoundError(f"Subject file not found: {path}")

    try:
        df = pd.read_csv(path, usecols=["training_level"])
    except ValueError as exc:
        raise ValueError(f"{path} does not contain a training_level column") from exc

    levels = pd.to_numeric(df["training_level"], errors="coerce").dropna()
    if levels.empty:
        raise ValueError(f"No numeric training_level values found in {path}")

    return int(levels.max())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the Daily Animal Review notebook once per animal in a cohort "
            "using papermill, saving the figures and optionally the executed notebooks."
        )
    )
    parser.add_argument("--line", default="CNTNAP2")
    parser.add_argument("--cohort", default="cohort4")
    parser.add_argument(
        "--animals",
        nargs="+",
        help="Animal IDs to run, for example ASD0053 ASD0054. Omit to run the whole cohort.",
    )
    parser.add_argument(
        "--notebook",
        type=Path,
        default=DEFAULT_NOTEBOOK,
        help="Notebook to execute.",
    )
    parser.add_argument(
        "--kernel",
        default="python3",
        help="Kernel name to use for papermill execution. Default: python3",
    )
    parser.add_argument("--training-level", type=int, default=None)
    parser.add_argument("--training-level-min", type=int, default=None)
    parser.add_argument("--training-level-max", type=int, default=None)
    parser.add_argument(
        "--latest-training-level",
        action="store_true",
        help=(
            "For each animal, use its highest numeric training_level and analyze "
            "all sessions at that level. This is also the default when no training-level filters are supplied."
        ),
    )
    parser.add_argument(
        "--abl-filter",
        type=float,
        nargs="+",
        default=None,
        help="Optional ABL filter. Pass one value or several values.",
    )
    parser.add_argument(
        "--sound-ramp-filter",
        type=float,
        nargs="+",
        default=None,
        help="Optional sound ramp filter in seconds. Pass one value or several values.",
    )
    parser.add_argument(
        "--sound-ramp-exclude",
        type=float,
        nargs="+",
        default=None,
        help="Optional sound ramp values to exclude, in seconds.",
    )
    parser.add_argument("--figure-dpi", type=int, default=250)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "outputs" / "daily_animal_review",
        help="Root folder for saved figures.",
    )
    parser.add_argument(
        "--executed-notebook-dir",
        type=Path,
        default=ROOT / "outputs" / "executed_notebooks" / "daily_animal_review",
        help="Where to save the executed notebook for each animal.",
    )
    parser.add_argument(
        "--no-save-executed",
        action="store_true",
        help="Execute the notebook without keeping the executed .ipynb outputs.",
    )
    parser.add_argument(
        "--no-reference",
        action="store_true",
        help="Skip loading reference data inside the notebook.",
    )
    return parser.parse_args()


def main() -> int:
    try:
        import papermill as pm
    except ImportError as exc:
        raise SystemExit(
            "papermill is not installed in this environment. "
            "Install it in the notebook kernel environment to use notebook batch execution."
        ) from exc

    args = parse_args()
    notebook_path = args.notebook.resolve()
    animals = args.animals or get_animals_for_cohort(args.line, args.cohort)

    if not notebook_path.exists():
        raise SystemExit(f"Notebook not found: {notebook_path}")

    if not animals:
        raise SystemExit(f"No animals found for {args.line} {args.cohort}")

    if args.latest_training_level and any(
        value is not None
        for value in (args.training_level, args.training_level_min, args.training_level_max)
    ):
        raise SystemExit(
            "--latest-training-level cannot be combined with --training-level, "
            "--training-level-min, or --training-level-max."
        )

    use_latest_training_level = args.latest_training_level or all(
        value is None
        for value in (args.training_level, args.training_level_min, args.training_level_max)
    )

    report_pages = []
    total = 0
    for animal in animals:
        subject_id = animal
        training_level = (
            latest_training_level_for_animal(args.line, args.cohort, subject_id)
            if use_latest_training_level
            else args.training_level
        )
        figure_dir = (args.out_dir / args.line / args.cohort / subject_id).resolve()
        figure_dir.mkdir(parents=True, exist_ok=True)

        temp_output_path: Path | None = None
        if args.no_save_executed:
            with tempfile.NamedTemporaryFile(suffix=".ipynb", delete=False) as tmp:
                temp_output_path = Path(tmp.name)
            output_notebook = temp_output_path
        else:
            output_notebook = (
                args.executed_notebook_dir / args.line / args.cohort / f"{subject_id}.ipynb"
            ).resolve()
            output_notebook.parent.mkdir(parents=True, exist_ok=True)

        parameters = {
            "LINE": args.line,
            "COHORT": args.cohort,
            "SUBJECT_FILE": subject_file_for_animal(subject_id),
            "TRAINING_LEVEL": training_level,
            "TRAINING_LEVEL_MIN": args.training_level_min,
            "TRAINING_LEVEL_MAX": args.training_level_max,
            "USE_LATEST_TRAINING_LEVEL": use_latest_training_level,
            "ABL_FILTER": args.abl_filter[0] if args.abl_filter and len(args.abl_filter) == 1 else args.abl_filter,
            "SOUND_RAMP_FILTER": (
                args.sound_ramp_filter[0]
                if args.sound_ramp_filter and len(args.sound_ramp_filter) == 1
                else args.sound_ramp_filter
            ),
            "SOUND_RAMP_EXCLUDE": (
                args.sound_ramp_exclude[0]
                if args.sound_ramp_exclude and len(args.sound_ramp_exclude) == 1
                else args.sound_ramp_exclude
            ),
            "LOAD_REFERENCE": not args.no_reference,
            "SAVE_FIGURES": True,
            "OUTPUT_DIR": str(figure_dir),
            "FIGURE_DPI": args.figure_dpi,
        }

        print(f"Running notebook for {subject_id}")
        print(
            "  filters:",
            {
                "TRAINING_LEVEL": parameters["TRAINING_LEVEL"],
                "TRAINING_LEVEL_MIN": parameters["TRAINING_LEVEL_MIN"],
                "TRAINING_LEVEL_MAX": parameters["TRAINING_LEVEL_MAX"],
                "ABL_FILTER": parameters["ABL_FILTER"],
                "SOUND_RAMP_FILTER": parameters["SOUND_RAMP_FILTER"],
                "SOUND_RAMP_EXCLUDE": parameters["SOUND_RAMP_EXCLUDE"],
            },
        )
        previous_figures = {
            path: (path.stat().st_mtime_ns, path.stat().st_size)
            for path in figure_dir.glob("*.png")
        }
        pm.execute_notebook(
            input_path=str(notebook_path),
            output_path=str(output_notebook),
            parameters=parameters,
            cwd=str(ROOT),
            kernel_name=args.kernel,
            request_save_on_cell_execute=not args.no_save_executed,
            progress_bar=False,
        )
        print(f"  figures: {figure_dir}")
        figure_files = [
            path for path in sorted(figure_dir.glob("*.png"))
            if previous_figures.get(path) != (path.stat().st_mtime_ns, path.stat().st_size)
        ]
        report_pages.append((subject_id, figure_files))
        if not figure_files:
            print(f"  WARNING: no PNG figures were saved to {figure_dir}")
        if not args.no_save_executed:
            print(f"  notebook: {output_notebook}")
        elif temp_output_path and temp_output_path.exists():
            temp_output_path.unlink()
        total += 1

    report_path = save_cohort_report(
        args.out_dir / args.line / args.cohort / "daily_animal_review.pdf",
        report_pages,
        line=args.line,
        cohort=args.cohort,
        forecast_texts=load_forecast_texts(args.line, args.cohort),
    )
    print(f"PDF report: {report_path}")
    print(f"Completed {total} animal(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
