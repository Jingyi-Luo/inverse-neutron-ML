"""Generate J scatter and scaled-relative-error histogram PDFs from the export CSV."""

import argparse
import os
import re
from pathlib import Path

MPLCONFIGDIR = Path(".mplconfig").resolve()
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


NROWS, NCOLS = 4, 2
FIGURE_WIDTH = 3.5
FIGURE_HEIGHT = 16.0 * FIGURE_WIDTH / 11.0
OUTPUT_DPI = 600
TICK_NBINS = 5
SCATTER_PADDING = 0.04
HISTOGRAM_BINS = 40
DEFAULT_X_MAX = 0.5
PARAMETER_REGEX = re.compile(r"^J(?P<index>[1-9][0-9]*)$")
SCRIPT_DIRECTORY = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = SCRIPT_DIRECTORY / "J_vs_Jhat_and_parameter_scaled_relative_error_data.csv"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.5, "savefig.facecolor": "white",
})


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv_path",
        nargs="?",
        type=Path,
        default=DEFAULT_CSV_PATH,
        help=f"CSV made by the export script (default: {DEFAULT_CSV_PATH}).",
    )
    parser.add_argument("--scatter-output-path", type=Path, default=None)
    parser.add_argument("--histogram-output-path", type=Path, default=None)
    parser.add_argument("--x-max", type=float, default=DEFAULT_X_MAX)
    return parser.parse_args()


def parameter_columns(df):
    columns = sorted(
        (int(match.group("index")), column)
        for column in df.columns
        if (match := PARAMETER_REGEX.match(column)) is not None
    )
    if [index for index, _ in columns] != list(range(1, len(columns) + 1)):
        raise ValueError("CSV must contain consecutive true J columns starting at J1.")
    parameters = [column for _, column in columns]
    required = [f"{p}_hat" for p in parameters] + [
        f"{p}_scaled_relative_error" for p in parameters[1:]
    ]
    missing = [column for column in required if column not in df]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")
    return parameters


def axes_grid(n_panels):
    if n_panels > NROWS * NCOLS:
        raise ValueError(f"At most {NROWS * NCOLS} panels are supported.")
    fig, axes = plt.subplots(NROWS, NCOLS, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
                             sharex=True, sharey=True, constrained_layout=False)
    fig.subplots_adjust(left=0.13, right=0.99, bottom=0.07, top=0.96,
                        wspace=0.18, hspace=0.15)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n_panels:]:
        ax.axis("off")
    return fig, axes


def finish_axes(ax):
    ax.tick_params(axis="both", labelsize=7, length=2, width=0.5,
                   direction="out", pad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)


def save_scatter(df, parameters, output_path):
    plotted = parameters[1:]
    values = df.loc[:, plotted + [f"{p}_hat" for p in plotted]].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("CSV contains non-finite scatter values.")
    minimum, maximum = float(values.min()), float(values.max())
    padding = max(SCATTER_PADDING, (maximum - minimum) * SCATTER_PADDING)
    limits = (minimum - padding, maximum + padding)
    fig, axes = axes_grid(len(plotted))
    for index, parameter in enumerate(plotted):
        ax = axes[index]
        ax.scatter(df[parameter], df[f"{parameter}_hat"], color="black", s=1.5,
                   alpha=0.16, linewidths=0)
        ax.plot((-1, 1), (-1, 1), color="red", linestyle="--", linewidth=0.75, zorder=3)
        ax.text(-0.15 if index % NCOLS == 0 else -0.08, 1.02,
                f"({chr(ord('a') + index)})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7, clip_on=False)
        ax.text(0.04, 0.96, parameter, transform=ax.transAxes, ha="left", va="top", fontsize=7)
        row, column = divmod(index, NCOLS)
        bottom = row == NROWS - 1 or index + NCOLS >= len(plotted)
        ax.set_xlabel("True J" if bottom else "", fontsize=7)
        ax.set_ylabel("Predicted $\\hat{J}$" if column == 0 else "", fontsize=7)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=TICK_NBINS))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=TICK_NBINS))
        if bottom:
            ax.tick_params(axis="x", labelbottom=True)
            for label in ax.get_xticklabels(): label.set_in_layout(False)
            ax.xaxis.label.set_in_layout(False)
        finish_axes(ax)
        ax.set_xlim(limits); ax.set_ylim(limits)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=OUTPUT_DPI); plt.close(fig)


def save_histograms(df, parameters, output_path, x_max):
    columns = [f"{p}_scaled_relative_error" for p in parameters[1:]]
    values = df.loc[:, columns].to_numpy(float)
    if not np.isfinite(values).all():
        raise ValueError("CSV contains non-finite histogram values.")
    min_error = min(-0.001, float(values.min()))
    bin_edges = np.linspace(min_error, x_max, HISTOGRAM_BINS + 1)
    fig, axes = axes_grid(len(columns))
    for index, column in enumerate(columns):
        ax = axes[index]
        ax.hist(df[column], bins=bin_edges, color="#7F7F7F", alpha=0.8,
                edgecolor="black", linewidth=0.4)
        parameter = column.removesuffix("_scaled_relative_error")
        ax.text(-0.16 if index % NCOLS == 0 else -0.12, 1.02,
                f"({chr(ord('a') + index)})", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=7, clip_on=False)
        row, col = divmod(index, NCOLS)
        # The seven-panel publication layout also exposes the J7 x-axis on
        # the right-hand side of the third row.
        bottom = row == NROWS - 1 or index == 5
        ax.set_xlabel("Relative error (RE)" if bottom else "", fontsize=7)
        ax.set_ylabel("Counts" if col == 0 else "", fontsize=7)
        ax.grid(alpha=0.2, linewidth=0.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=TICK_NBINS))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=TICK_NBINS))
        if index == 5:
            ax.tick_params(axis="x", labelbottom=True)
            for label in ax.get_xticklabels(): label.set_in_layout(False)
            ax.xaxis.label.set_in_layout(False)
        finish_axes(ax); ax.set_xlim(min_error, x_max)
        ax.text(0.97, 0.94, f"{parameter} RE = {df[column].mean():.2%}",
                transform=ax.transAxes, ha="right", va="top", fontsize=7)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=OUTPUT_DPI); plt.close(fig)


def main():
    args = parse_args()
    if args.x_max <= 0: raise ValueError("x-max must be positive.")
    df = pd.read_csv(args.csv_path)
    parameters = parameter_columns(df)
    scatter = args.scatter_output_path or args.csv_path.with_name("J_vs_Jhat_scatter.png")
    histogram = args.histogram_output_path or args.csv_path.with_name(
        "parameter_scaled_relative_error_histograms.pdf"
    )
    save_scatter(df, parameters, scatter)
    save_histograms(df, parameters, histogram, args.x_max)
    print(f"Saved scatter plot to {scatter}")
    print(f"Saved scaled-relative-error histograms to {histogram}")


if __name__ == "__main__":
    main()
