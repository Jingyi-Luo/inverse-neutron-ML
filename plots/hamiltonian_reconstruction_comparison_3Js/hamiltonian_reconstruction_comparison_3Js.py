"""Create a shared-axis 2-by-2 comparison of the 3-J random-set results."""

import argparse
import os
from pathlib import Path

MPLCONFIGDIR = Path(".mplconfig").resolve()
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator


# Keep the data and generated figure with this script, independent of the
# directory from which it is invoked.
SCRIPT_DIRECTORY = Path(__file__).parent
OMEGA_ONLY_PREDICTION_PATH = SCRIPT_DIRECTORY / "xtest_Js_Js_hat_omega_only.csv"
FULL_INPUT_PREDICTION_PATH = SCRIPT_DIRECTORY / "xtest_Js_Js_hat.csv"
DEFAULT_OUTPUT_PATH = (
    SCRIPT_DIRECTORY / "hamiltonian_reconstruction_comparison_3Js.png"
)
DEFAULT_PDF_OUTPUT_PATH = DEFAULT_OUTPUT_PATH.with_suffix(".pdf")
NROWS = 2
NCOLS = 2
FIGURE_WIDTH = 3.5
# Preserve the physical panel aspect used by generate_j_vs_jhat_scatter.py.
FIGURE_HEIGHT = 8.0 * FIGURE_WIDTH / 11.0
OUTPUT_DPI = 600
TICK_NBINS = 5
ROW_SPACE = 0.15
AXIS_LIMITS = (-1.1, 1.1)
LEFT_MARGIN = 0.13
RIGHT_MARGIN = 0.99
BOTTOM_MARGIN = 0.13
TOP_MARGIN = 0.95
COLUMN_SPACE = 0.18

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "axes.linewidth": 0.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    }
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Create a shared-axis omega-only versus full-input plot."
    )
    parser.add_argument(
        "--omega-only-prediction-path",
        type=Path,
        default=OMEGA_ONLY_PREDICTION_PATH,
        help="CSV containing omega-only true and predicted parameters.",
    )
    parser.add_argument(
        "--full-input-prediction-path",
        type=Path,
        default=FULL_INPUT_PREDICTION_PATH,
        help="CSV containing full-input true and predicted parameters.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for the 600-dpi raster export.",
    )
    parser.add_argument(
        "--pdf-output-path",
        type=Path,
        default=DEFAULT_PDF_OUTPUT_PATH,
        help="Path for the vector PDF export.",
    )
    return parser.parse_args()


def load_predictions(path):
    if not path.is_file():
        raise FileNotFoundError(f"Prediction CSV not found: {path}")

    dataframe = pd.read_csv(path)
    required_columns = ("J2", "J3", "J2_hat", "J3_hat")
    missing_columns = [
        column for column in required_columns if column not in dataframe.columns
    ]
    if missing_columns:
        raise ValueError(f"{path} is missing columns: {missing_columns}")

    values = dataframe.loc[:, required_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{path} contains non-finite parameter values.")
    return dataframe


def plot_panel(
    axis,
    dataframe,
    parameter,
    panel_label,
    model_label,
    column_index,
    limits,
):
    axis.scatter(
        dataframe[parameter],
        dataframe[f"{parameter}_hat"],
        color="black",
        s=1.5,
        alpha=0.16,
        linewidths=0,
        rasterized=True,
    )
    axis.plot(
        (-1, 1),
        (-1, 1),
        color="red",
        linestyle="--",
        linewidth=0.75,
        zorder=3,
    )
    axis.text(
        -0.15 if column_index == 0 else -0.08,
        1.02,
        panel_label,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=7,
        clip_on=False,
    )
    axis.text(
        0.04,
        0.96,
        f"${parameter[0]}_{parameter[1:]}$: {model_label}",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=7,
    )
    axis.xaxis.set_major_locator(MaxNLocator(nbins=TICK_NBINS))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=TICK_NBINS))
    axis.tick_params(
        axis="both",
        labelsize=7,
        length=2,
        width=0.5,
        direction="out",
        pad=2,
    )


def main():
    args = parse_args()
    omega_only = load_predictions(args.omega_only_prediction_path)
    full_input = load_predictions(args.full_input_prediction_path)
    limits = AXIS_LIMITS

    fig, axes = plt.subplots(
        NROWS,
        NCOLS,
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=LEFT_MARGIN,
        right=RIGHT_MARGIN,
        bottom=BOTTOM_MARGIN,
        top=TOP_MARGIN,
        wspace=COLUMN_SPACE,
        hspace=ROW_SPACE,
    )
    panels = (
        (omega_only, r"$\omega_{\pm}(\mathbf{q})$", "J2", "(a)"),
        (omega_only, r"$\omega_{\pm}(\mathbf{q})$", "J3", "(b)"),
        (
            full_input,
            r"$\omega_{\pm}(\mathbf{q}),\ I_{\pm}(\mathbf{q})$",
            "J2",
            "(c)",
        ),
        (
            full_input,
            r"$\omega_{\pm}(\mathbf{q}),\ I_{\pm}(\mathbf{q})$",
            "J3",
            "(d)",
        ),
    )
    for index, (dataframe, model_label, parameter, panel_label) in enumerate(panels):
        row_index, column_index = divmod(index, NCOLS)
        axis = axes[row_index, column_index]
        plot_panel(
            axis,
            dataframe,
            parameter,
            panel_label,
            model_label,
            column_index,
            limits,
        )
        axis.set_xlim(limits)
        axis.set_ylim(limits)

    for axis in axes[-1]:
        axis.set_xlabel("True J", fontsize=7)
        axis.tick_params(axis="x", labelbottom=True)
        for tick_label in axis.get_xticklabels():
            tick_label.set_in_layout(False)
        axis.xaxis.label.set_in_layout(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Predicted $\\hat{J}$", fontsize=7)

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.pdf_output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output_path, dpi=OUTPUT_DPI)
    fig.savefig(args.pdf_output_path)
    plt.close(fig)
    print(f"Saved raster figure to {args.output_path}")
    print(f"Saved vector figure to {args.pdf_output_path}")


if __name__ == "__main__":
    main()
