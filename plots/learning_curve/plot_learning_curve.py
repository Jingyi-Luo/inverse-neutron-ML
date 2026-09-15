"""Create a learning-curve figure from a history CSV.

Usage:
    python plot_learning_curve.py
    python plot_learning_curve.py --history-path training_history_8Js_ld8_cnn1d.csv
"""

import argparse
import os
from pathlib import Path

MPLCONFIGDIR = Path(".mplconfig").resolve()
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, MultipleLocator


FIGURE_WIDTH = 3.5
LEARNING_CURVE_HEIGHT = 2.625
OUTPUT_DPI = 600

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.5,
        "savefig.facecolor": "white",
    }
)


def parse_args():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--history-path",
        type=Path,
        default=directory / "training_history_8Js_ld8_cnn1d.csv",
        help="Training-history CSV (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=directory,
        help="Directory for generated figures (default: %(default)s).",
    )
    return parser.parse_args()


def loss_column(dataframe, preferred_name, fallback_name):
    """Return the available loss column, accepting raw-loss history files."""
    if preferred_name in dataframe.columns:
        return preferred_name
    if fallback_name in dataframe.columns:
        return fallback_name
    raise ValueError(
        f"History CSV must contain either '{preferred_name}' or '{fallback_name}'."
    )


def plot_learning_curves(history_path, output_dir):
    dataframe = pd.read_csv(history_path)
    if dataframe.empty:
        raise ValueError(f"History CSV is empty: {history_path}")

    train_column = loss_column(dataframe, "train_raw_loss", "train_loss")
    validation_column = loss_column(dataframe, "val_raw_loss", "val_loss")
    epochs = np.arange(1, len(dataframe) + 1)
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(FIGURE_WIDTH, LEARNING_CURVE_HEIGHT))
    fig.subplots_adjust(left=0.16, right=0.97, bottom=0.15, top=0.94)
    axis.plot(epochs, dataframe[train_column], color="black", linewidth=0.9,
              label="Training loss")
    axis.plot(epochs, dataframe[validation_column], color="red", linewidth=0.9,
              label="Validation loss")
    axis.set_xlim(0.5, epochs[-1])
    axis.set_xlabel("Epoch", fontsize=7)
    axis.set_ylabel("Loss", fontsize=7)
    axis.xaxis.set_major_locator(MultipleLocator(20))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
    formatter = mticker.ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    axis.yaxis.set_major_formatter(formatter)
    axis.tick_params(axis="both", labelsize=7, length=2, width=0.5,
                     direction="out", pad=2)
    for spine in axis.spines.values():
        spine.set_linewidth(0.5)
    axis.legend(frameon=False, fontsize=7, handlelength=1.5,
                handletextpad=0.4, loc="upper right")
    linear_path = output_dir / "learning_curve.png"
    fig.savefig(linear_path, dpi=OUTPUT_DPI)
    pdf_path = output_dir / "learning_curve.pdf"
    fig.savefig(pdf_path)
    plt.close(fig)

    return linear_path, pdf_path


def main():
    args = parse_args()
    if not args.history_path.is_file():
        raise FileNotFoundError(f"History CSV not found: {args.history_path}")
    linear_path, pdf_path = plot_learning_curves(
        args.history_path, args.output_dir
    )
    print(f"Saved {linear_path}")
    print(f"Saved {pdf_path}")


if __name__ == "__main__":
    main()
