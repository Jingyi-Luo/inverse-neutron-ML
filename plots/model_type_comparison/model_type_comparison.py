"""Create the model-type comparison figure from its paired CSV data."""

import argparse
import os
from pathlib import Path

MPLCONFIGDIR = Path(".mplconfig").resolve()
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


FIGURE_WIDTH = 3.5
FIGURE_HEIGHT = 2.0
HATCH_DENSITY = 6
HATCH_LINEWIDTH = 0.35
MODEL_TYPES = ("CNN2D", "CNN1D", "FFNN")
DATASETS = ("test_split", "random")
DATASET_LABELS = {"test_split": "Test Set", "random": "Random Set"}

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "hatch.linewidth": HATCH_LINEWIDTH,
    }
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path(__file__).with_suffix(".csv"),
        help="Path to the figure-data CSV.",
    )
    parser.add_argument(
        "--png-output-path",
        type=Path,
        default=Path(__file__).with_suffix(".png"),
        help="Path for the PNG figure.",
    )
    parser.add_argument(
        "--pdf-output-path",
        type=Path,
        default=Path(__file__).with_suffix(".pdf"),
        help="Path for the PDF figure.",
    )
    return parser.parse_args()


def load_figure_data(csv_path):
    df = pd.read_csv(csv_path)
    required = {
        "model_type",
        "dataset",
        "overall_scaled_relative_error",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{csv_path} is missing columns: {sorted(missing)}")

    expected_pairs = {(model, dataset) for model in MODEL_TYPES for dataset in DATASETS}
    present_pairs = set(zip(df["model_type"], df["dataset"]))
    if present_pairs != expected_pairs or df.duplicated(["model_type", "dataset"]).any():
        raise ValueError(
            "CSV must contain exactly one row for every CNN2D/CNN1D/FFNN "
            "and test_split/random combination."
        )
    return df


def plot_comparison(df, output_path):
    pivot_df = df.pivot(
        index="model_type", columns="dataset", values="overall_scaled_relative_error"
    ).reindex(MODEL_TYPES)
    x = np.arange(len(MODEL_TYPES))
    width = 0.32
    styles = {
        "test_split": {"facecolor": "white", "hatch": "/" * HATCH_DENSITY},
        "random": {"facecolor": "#7F7F7F", "hatch": ""},
    }

    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), constrained_layout=True
    )
    max_value = 100.0 * np.nanmax(pivot_df.to_numpy())
    for idx, dataset_name in enumerate(DATASETS):
        offset = (idx - (len(DATASETS) - 1) / 2.0) * width
        values = 100.0 * pivot_df[dataset_name].to_numpy()
        bars = ax.bar(
            x + offset, values, width=width, label=DATASET_LABELS[dataset_name],
            color=styles[dataset_name]["facecolor"], edgecolor="black", alpha=0.8,
            hatch=styles[dataset_name]["hatch"], linewidth=0.5,
        )
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0, bar.get_height(), f"{value:.1f}%",
                ha="center", va="bottom", fontsize=7, clip_on=False,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_TYPES, fontsize=7)
    ax.set_ylim(0, max_value * 1.2 if max_value > 0 else 1.0)
    ax.set_ylabel("Average Relative Error (%)", fontsize=7, labelpad=4)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    ax.grid(alpha=0.2, linewidth=0.4, axis="y")
    ax.tick_params(axis="both", labelsize=7, length=2, width=0.5, direction="out", pad=2)
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)
    ax.legend(loc="upper right", fontsize=7, ncols=2, frameon=False,
              handlelength=1.5, columnspacing=0.8)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    args = parse_args()
    df = load_figure_data(args.data_path)
    for output_path in (args.png_output_path, args.pdf_output_path):
        plot_comparison(df, output_path)
        print(f"Saved comparison plot to {output_path}")


if __name__ == "__main__":
    main()
