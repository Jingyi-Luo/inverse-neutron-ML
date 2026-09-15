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
FIGURE_HEIGHT = 12.0 * FIGURE_WIDTH / 11.0
HATCH_DENSITY = 6
HATCH_LINEWIDTH = 0.35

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


DATASETS = ("test_split", "random")
DATASET_LABELS = {
    "test_split": "Test Set",
    "random": "Random Set",
}
EVAL_SET_SIGMA_LABEL = {
    0.0: "0",
    0.05: "0.05",
    0.1: "0.10",
}
def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-path",
        type=Path,
        default=Path(__file__).with_suffix(".csv"),
        help="Path to the comparison data CSV.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path(__file__).with_suffix(".pdf"),
        help="Path for the output figure.",
    )
    return parser.parse_args()


def eval_set_sigma_label(eval_noise_label):
    return EVAL_SET_SIGMA_LABEL.get(
        float(eval_noise_label), str(eval_noise_label)
    )


def load_comparison_data(data_path):
    if not data_path.exists():
        raise FileNotFoundError(f"Missing comparison data CSV: {data_path}")

    df = pd.read_csv(data_path)
    required_columns = {
        "train_noise",
        "eval_noise",
        "dataset",
        "overall_scaled_relative_error",
    }
    missing_columns = required_columns.difference(df.columns)
    if missing_columns:
        raise ValueError(
            f"Comparison data CSV {data_path} is missing columns: "
            f"{sorted(missing_columns)}"
        )

    df = df.loc[:, sorted(required_columns)].copy()
    df["train_noise"] = pd.to_numeric(df["train_noise"])
    df["eval_noise"] = pd.to_numeric(df["eval_noise"])
    df["train_noise_label"] = df["train_noise"].map(eval_set_sigma_label)
    df["eval_noise_label"] = df["eval_noise"].map(eval_set_sigma_label)
    return df


def validate_table(df):
    expected_combinations = (
        df[["train_noise", "eval_noise"]]
        .drop_duplicates()
        .sort_values(["train_noise", "eval_noise"])
    )
    expected_count = len(expected_combinations)

    for dataset_name in DATASETS:
        dataset_df = df.loc[df["dataset"] == dataset_name]
        if len(dataset_df) != expected_count:
            raise ValueError(
                f"Dataset '{dataset_name}' is missing one or more "
                "train/eval noise combinations."
            )


def plot_comparison(df, output_path):
    train_levels = (
        df[["train_noise", "train_noise_label"]]
        .drop_duplicates()
        .sort_values("train_noise")
    )
    eval_levels = (
        df[["eval_noise", "eval_noise_label"]]
        .drop_duplicates()
        .sort_values("eval_noise")
    )

    eval_styles = {
        eval_levels.iloc[0]["eval_noise_label"]: {
            "facecolor": "white",
            "hatch": "/" * HATCH_DENSITY,
        },
        eval_levels.iloc[1]["eval_noise_label"]: {
            "facecolor": "#D9D9D9",
            "hatch": "",
        },
        eval_levels.iloc[2]["eval_noise_label"]: {
            "facecolor": "#7F7F7F",
            "hatch": "\\" * HATCH_DENSITY,
        },
    }

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
        sharey=True,
        constrained_layout=True,
    )
    x = np.arange(len(train_levels))
    width = 0.24
    max_value = 100.0 * df["overall_scaled_relative_error"].max()

    panel_labels = ("(a)", "(b)")

    for ax, dataset_name, panel_label in zip(axes, DATASETS, panel_labels):
        dataset_df = df.loc[df["dataset"] == dataset_name]
        pivot_df = (
            dataset_df.pivot(
                index="train_noise_label",
                columns="eval_noise_label",
                values="overall_scaled_relative_error",
            )
            .reindex(train_levels["train_noise_label"])
        )

        for idx, eval_noise_label in enumerate(eval_levels["eval_noise_label"]):
            offset = (idx - (len(eval_levels) - 1) / 2.0) * width
            values = 100.0 * pivot_df[eval_noise_label].to_numpy()
            style = eval_styles[eval_noise_label]
            bars = ax.bar(
                x + offset,
                values,
                width=width,
                label=(
                    f"$\\sigma_{{{{\\mathrm{{eval}}}}}}"
                    f"={eval_set_sigma_label(eval_noise_label)}$"
                ),
                color=style["facecolor"],
                edgecolor="black",
                alpha=0.8,
                hatch=style["hatch"],
                linewidth=0.5,
            )
            for bar, value in zip(bars, values):
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height(),
                    f"{value:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6,
                    #rotation=90,
                    clip_on=False,
                )

        ax.text(
            -0.12,
            1.04,
            panel_label,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7,
            clip_on=False,
        )
        ax.set_title(DATASET_LABELS[dataset_name], pad=4, fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(train_levels["train_noise_label"], fontsize=7)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        ax.grid(alpha=0.2, linewidth=0.4, axis="y")
        ax.tick_params(
            axis="both",
            labelsize=7,
            length=2,
            width=0.5,
            direction="out",
            pad=2,
        )
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)

    axes[0].legend(
        loc="upper right",
        fontsize=7,
        ncols=1,
        frameon=False,
        handlelength=1.5,
        columnspacing=0.8,
    )
    for ax in axes:
        ax.set_ylabel("Average Relative Error (%)", fontsize=7, labelpad=4)
        ax.set_ylim(0, max_value * 1.1 if max_value > 0 else 1.0)
    axes[-1].set_xlabel("Training Noise Level", fontsize=7)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def main():
    args = parse_args()
    comparison_df = load_comparison_data(args.data_path)
    validate_table(comparison_df)

    output_path = Path(args.output_path)
    plot_comparison(comparison_df, output_path)
    print(f"Saved comparison plot to {output_path}")

if __name__ == "__main__":
    main()
