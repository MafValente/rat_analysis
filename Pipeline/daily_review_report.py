"""Assemble saved daily review plots into a cohort PDF."""
from __future__ import annotations

import math
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import matplotlib.image as mpimg


def save_cohort_report(
    path: Path,
    pages: list[tuple[str, list[Path]]],
    *,
    line: str,
    cohort: str,
    forecast_texts: dict[str, str] | None = None,
) -> Path:
    """Write one landscape page per animal, using only this run's saved plots."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        pdf.infodict()["Title"] = f"Daily animal review — {line} / {cohort}"
        for animal, plots in pages:
            rows = max(1, math.ceil(len(plots) / 2))
            fig = Figure(figsize=(24, 18), facecolor="white")
            FigureCanvasAgg(fig)
            fig.suptitle(f"{line} / {cohort} — {animal}", fontsize=24, y=0.99)
            axes = fig.subplots(rows, 2, squeeze=False).flat
            fig.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.88,
                                wspace=0.03, hspace=0.04)
            forecast_text = (forecast_texts or {}).get(animal)
            if forecast_text:
                if isinstance(forecast_text, tuple):
                    forecast_main, forecast_status, status_color = forecast_text
                else:
                    forecast_main = forecast_text
                    forecast_status = ""
                    status_color = "black"
                # This is written directly into the PDF canvas, so it remains
                # selectable/copyable text rather than rasterized PNG content.
                fig.text(
                    0.03,
                    0.955,
                    forecast_main,
                    ha="left",
                    va="top",
                    fontsize=16,
                    color="black",
                )
                if forecast_status:
                    is_complete = forecast_status.strip().upper() == "COMPLETE"
                    fig.text(
                        0.03,
                        0.925,
                        forecast_status,
                        ha="left",
                        va="top",
                        fontsize=19 if is_complete else 16,
                        fontweight="bold" if is_complete else "normal",
                        color=status_color,
                    )
            for index, ax in enumerate(axes):
                ax.set_axis_off()
                if index < len(plots):
                    ax.imshow(mpimg.imread(plots[index]))
            if not plots:
                fig.text(0.5, 0.5, "No plots generated for this animal.", ha="center")
            pdf.savefig(fig, dpi=200)
            fig.clear()
    return path
