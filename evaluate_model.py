import argparse
import copy
import math
import os

from pathlib import Path

MPLCONFIGDIR = Path(".mplconfig").resolve()
MPLCONFIGDIR.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIGDIR))

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import torch

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import MultipleLocator
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset

from fast_parallel_generate_data_2d import DEFAULT_MEASUREMENT_ARGUMENTS
from fast_parallel_generate_data_2d import add_measurement_arguments, measurement_kwargs
from train_model import load_parameter_split_file
from train_model import measurement_suffix
from train_model import add_noise_to_batch
from train_model import DEFAULT_SPLIT_SEED
from train_model import DEFAULT_TRAIN_RATIO
from train_model import DEFAULT_VAL_RATIO
from train_model import HoneycombSpectraGenerator
from train_model import build_model
from train_model import build_default_paths
from train_model import generate_honeycomb_params
from train_model import load_or_create_parameter_split
from train_model import make_bz_parallelogram_qs as shared_make_bz_parallelogram_qs


DEFAULT_GAUSSIAN_NOISE_SCALES = {
    "sigma_omega": 0.05,
    "sigma_intensity": 0.05,
}


# Publication settings shared with the standalone figure-generation scripts.
FIGURE_WIDTH = 3.5
LEARNING_CURVE_HEIGHT = 2.625
PANEL_FIGURE_HEIGHT = 16.0 * FIGURE_WIDTH / 11.0
OUTPUT_DPI = 600
PANEL_ROWS = 4
PANEL_COLUMNS = 2
PANEL_ROW_SPACE = 0.25
PANEL_COLUMN_SPACE = 0.18
PANEL_TICK_NBINS = 5
SCALED_RE_ROW_SPACE = 0.15
SCALED_RE_X_MAX = 0.5
SCALED_RE_BINS = 40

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
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Path to the trained checkpoint.",
    )
    parser.add_argument(
        "--history-path",
        type=str,
        default=None,
        help="Path to the training history CSV.",
    )
    parser.add_argument(
        "--split-path",
        type=str,
        default=None,
        help="Path to the saved train/val/test split CSV.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="Training fraction used only when the split CSV must be recreated.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help="Validation fraction used only when the split CSV must be recreated.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Split seed used only when the split CSV must be recreated.",
    )
    parser.add_argument(
        "--random-params-path",
        type=str,
        default=None,
        help=(
            "Path to a CSV for the random test parameters. "
            "If the file exists it is loaded first; otherwise a new random "
            "parameter set is generated and saved there."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--n-params",
        type=int,
        default=None,
        help="Overrides n_params from the checkpoint.",
    )
    parser.add_argument(
        "--linear-density",
        type=int,
        default=None,
        help="Used only for default filename resolution.",
    )
    parser.add_argument(
        "--model-type",
        type=str.upper,
        choices=("CNN2D", "CNN1D", "FFNN"),
        default=None,
        help=(
            "Optional model type override. When omitted, the value stored in "
            "the checkpoint is used, falling back to CNN2D for older checkpoints."
        ),
    )
    parser.add_argument(
        "--omegas-only",
        action="store_true",
        help=(
            "Evaluate a model trained with only the omega-plus and "
            "omega-minus channels."
        ),
    )
    parser.add_argument(
        "--N",
        type=int,
        default=None,
        help="Momentum-grid size. Defaults to the value saved in the checkpoint.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=20000,
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=10,
        help="Number of sample-specific BZ plots to generate.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--sigma-omega",
        type=float,
        default=None,
        help="Evaluation omega-noise scale; defaults to the training scale in the checkpoint.",
    )
    parser.add_argument(
        "--sigma-intensity",
        type=float,
        default=None,
        help="Evaluation intensity-noise scale; defaults to the training scale in the checkpoint.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )
    parser.add_argument(
        "--S",
        type=float,
        default=None,
        help="Spin magnitude. Defaults to the value saved in the checkpoint.",
    )
    parser.add_argument(
        "--h",
        type=float,
        default=None,
        help="External field. Defaults to the value saved in the checkpoint.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--noise-model",
        choices=("gaussian", "poisson", "none"),
        default=None,
        help="Overrides the noise model saved in the checkpoint.",
    )
    add_measurement_arguments(parser, use_defaults=False)
    return parser.parse_args()


def make_bz_parallelogram_qs(N, return_mask=False):
    qs = shared_make_bz_parallelogram_qs(N)

    if not return_mask:
        return qs

    s_vals = np.linspace(0.0, 1.0, N, endpoint=True)
    t_vals = np.linspace(0.0, 1.0, N, endpoint=True)
    ss, tt = np.meshgrid(
        s_vals,
        t_vals,
        indexing="ij",
    )

    s = ss.ravel()
    t = tt.ravel()
    return qs, (s + t) <= 1.0, (s + t) >= 1.0


def qs_to_cartesian(qs):
    b1 = np.array([1.0, 1.0 / np.sqrt(3.0)])
    b2 = np.array([0.0, 2.0 / np.sqrt(3.0)])
    return qs[:, 0:1] * b1 + qs[:, 1:2] * b2


def add_noise(
    x,
    sigma_omega=0.05,
    sigma_intensity=0.05,
    rng=None,
):
    if rng is None:
        rng = np.random.default_rng(42)

    return add_noise_to_batch(
        x,
        rng=rng,
        N=x.shape[-1],
        sigma_omega=sigma_omega,
        sigma_intensity=sigma_intensity,
    ).astype(np.float32, copy=False)


def generate_random_test_params(
    n_samples,
    n_params,
    seed=42,
):
    rng = np.random.default_rng(seed)
    n_half = n_samples // 2

    J1 = np.concatenate(
        [
            np.ones(n_half, dtype=np.float32),
            -np.ones(n_samples - n_half, dtype=np.float32),
        ]
    )
    rng.shuffle(J1)

    J_rest = rng.uniform(
        low=-1.0,
        high=1.0,
        size=(n_samples, n_params - 1),
    ).astype(np.float32)

    params = np.column_stack([J1, J_rest])
    rng.shuffle(params)
    return params.astype(np.float32)


def parameter_columns(n_params, suffix=""):
    return [
        f"J{i}{suffix}"
        for i in range(1, n_params + 1)
    ]


def load_or_create_random_test_params(
    random_params_path,
    *,
    n_samples,
    n_params,
    seed=42,
):
    random_params_path = Path(random_params_path)
    columns = parameter_columns(n_params)

    if random_params_path.exists():
        df = pd.read_csv(random_params_path)
        missing_columns = [
            col
            for col in columns
            if col not in df.columns
        ]
        if missing_columns:
            raise ValueError(
                f"Random-params file {random_params_path} is missing columns: "
                f"{missing_columns}"
            )

        random_params = df.loc[:, columns].to_numpy(
            dtype=np.float32
        )
        print(
            f"Loaded random test parameters from {random_params_path}"
        )
        return random_params

    random_params = generate_random_test_params(
        n_samples=n_samples,
        n_params=n_params,
        seed=seed,
    )
    random_params_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    pd.DataFrame(
        random_params,
        columns=columns,
    ).to_csv(
        random_params_path,
        index=False,
    )
    print(
        f"Saved random test parameters to {random_params_path}"
    )
    return random_params


def resolve_default_paths(args):
    checkpoint_path = args.checkpoint_path
    history_path = args.history_path

    if checkpoint_path is None:
        if (
            args.n_params is not None
            and args.linear_density is not None
        ):
            path_args = copy.copy(args)
            for name, value in DEFAULT_MEASUREMENT_ARGUMENTS.items():
                if getattr(path_args, name, None) is None:
                    setattr(path_args, name, value)
            defaults = build_default_paths(
                n_params=args.n_params,
                linear_density=args.linear_density,
                model_type=args.model_type or "CNN2D",
                omegas_only=args.omegas_only,
                noise_suffix=(measurement_suffix(path_args)
                              if args.noise_model == "poisson" else None),
            )
            checkpoint_path = defaults["checkpoint_path"]
            if history_path is None:
                history_path = defaults["history_path"]
        else:
            candidates = sorted(
                Path(".").rglob("best_model_*.pt"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if not candidates:
                raise FileNotFoundError(
                    "No checkpoint was provided and no best_model_*.pt file was found."
                )
            checkpoint_path = str(candidates[0])

    if history_path is None:
        checkpoint_name = Path(checkpoint_path).name
        if checkpoint_name.startswith("best_model_"):
            suffix = checkpoint_name[len("best_model_"):]
            if suffix.endswith(".pt"):
                suffix = suffix[:-3]
            candidate_history = Path(checkpoint_path).with_name(
                f"training_history_{suffix}.csv"
            )
            if candidate_history.exists():
                history_path = str(candidate_history)
            else:
                history_path = "training_history.csv"
        else:
            history_path = "training_history.csv"

    return checkpoint_path, history_path


def build_default_evaluation_output_dir(
    n_params,
    linear_density,
    model_type,
    omegas_only=False,
):
    suffix = (
        f"{n_params}Js_ld{linear_density}_"
        f"{model_type.lower()}"
    )
    if omegas_only:
        suffix += "_omegas_only"
    return f"evaluation_outputs_{suffix}"


def prepare_model(
    checkpoint_path,
    n_params,
    linear_density,
    model_type,
    N,
    device,
    omegas_only=False,
    S=None,
    h=None,
):
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
    )

    checkpoint_n_params = int(
        checkpoint.get("n_params", n_params)
    )
    if n_params is None:
        n_params = checkpoint_n_params
    elif checkpoint_n_params != n_params:
        raise ValueError(
            f"Checkpoint uses n_params={checkpoint_n_params}, "
            f"but n_params={n_params} was requested."
        )

    checkpoint_linear_density = checkpoint.get(
        "linear_density",
        linear_density,
    )
    if linear_density is None:
        linear_density = checkpoint_linear_density
    elif (
        checkpoint_linear_density is not None
        and int(checkpoint_linear_density) != int(linear_density)
    ):
        raise ValueError(
            f"Checkpoint uses linear_density={checkpoint_linear_density}, "
            f"but linear_density={linear_density} was requested."
        )

    checkpoint_model_type = checkpoint.get(
        "model_type",
        model_type or "CNN2D",
    )
    if model_type is None:
        model_type = checkpoint_model_type
    elif checkpoint_model_type != model_type:
        raise ValueError(
            f"Checkpoint uses model_type={checkpoint_model_type}, "
            f"but model_type={model_type} was requested."
        )

    checkpoint_omegas_only = bool(
        checkpoint.get(
            "omegas_only",
            checkpoint.get("input_channels", 4) == 2,
        )
    )
    if checkpoint_omegas_only != omegas_only:
        required_flag = "with --omegas-only" if checkpoint_omegas_only else "without --omegas-only"
        raise ValueError(
            f"Checkpoint input mode must be evaluated {required_flag}."
        )

    def resolve_simulation_value(name, requested, default):
        saved = checkpoint.get(name, default)
        if requested is None:
            return saved
        if name == "N":
            matches = int(requested) == int(saved)
        else:
            matches = np.isclose(requested, saved)
        if not matches:
            raise ValueError(
                f"Checkpoint uses {name}={saved}, but {name}={requested} was requested."
            )
        return requested

    N = int(resolve_simulation_value("N", N, 16))
    S = float(resolve_simulation_value("S", S, 0.5))
    h = float(resolve_simulation_value("h", h, 10.0))

    model = build_model(
        model_type=model_type,
        num_vals_class=2,
        num_outputs_reg=n_params - 1,
        N=N,
        input_channels=2 if omegas_only else 4,
    ).to(device)
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )
    model.eval()

    x_mean = checkpoint["x_mean"].cpu().numpy().astype(np.float32)
    x_std = checkpoint["x_std"].cpu().numpy().astype(np.float32)
    return (
        model,
        x_mean,
        x_std,
        n_params,
        None if linear_density is None else int(linear_density),
        model_type,
        checkpoint.get("noise_model", "gaussian"),
        checkpoint.get("poisson_noise", {}),
        {
            "sigma_omega": checkpoint.get(
                "train_sigma_omega", DEFAULT_GAUSSIAN_NOISE_SCALES["sigma_omega"]
            ),
            "sigma_intensity": checkpoint.get(
                "train_sigma_intensity",
                DEFAULT_GAUSSIAN_NOISE_SCALES["sigma_intensity"],
            ),
        },
        N,
        S,
        h,
    )


def restore_evaluation_noise_settings(
    args,
    checkpoint_noise_model,
    checkpoint_poisson_noise,
    checkpoint_gaussian_noise,
):
    """Use checkpoint noise settings unless the caller supplied an override."""
    if args.noise_model is None:
        args.noise_model = checkpoint_noise_model
    for name, default in DEFAULT_MEASUREMENT_ARGUMENTS.items():
        if getattr(args, name) is None:
            setattr(args, name, checkpoint_poisson_noise.get(name, default))
    for name, default in DEFAULT_GAUSSIAN_NOISE_SCALES.items():
        if getattr(args, name, None) is None:
            setattr(args, name, checkpoint_gaussian_noise.get(name, default))
    if (
        not np.isfinite(args.sigma_omega)
        or not np.isfinite(args.sigma_intensity)
        or args.sigma_omega < 0
        or args.sigma_intensity < 0
    ):
        raise ValueError("Gaussian noise scales must be finite and nonnegative.")
    if args.noise_model == "poisson":
        measurement_kwargs(args)


def load_test_split_params(
    split_path,
    n_params,
    linear_density,
    train_ratio,
    val_ratio,
    split_seed,
):
    if Path(split_path).exists():
        return load_parameter_split_file(split_path, n_params=n_params)[2]
    if linear_density is None:
        raise ValueError(
            "linear_density is required to recreate the parameter grid for the test split."
        )

    all_params = generate_honeycomb_params(
        linear_density=linear_density,
        n_params=n_params,
    ).astype(np.float32)

    _, _, test_params = load_or_create_parameter_split(
        all_params,
        split_path=split_path,
        n_params=n_params,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=split_seed,
    )
    return test_params


def predict_params(
    model,
    x,
    batch_size,
    device,
):
    dataset = TensorDataset(
        torch.from_numpy(x.astype(np.float32))
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    pred_j1 = []
    pred_reg = []

    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            logits, reg_pred = model(xb)
            pred_j1.append(
                torch.where(
                    logits.argmax(dim=1) == 1,
                    torch.tensor(1.0, device=device),
                    torch.tensor(-1.0, device=device),
                ).cpu().numpy()
            )
            pred_reg.append(
                reg_pred.cpu().numpy()
            )

    J1_hat = np.concatenate(pred_j1).astype(np.float32)
    reg_hat = np.concatenate(pred_reg).astype(np.float32)
    return np.column_stack([J1_hat, reg_hat]).astype(np.float32)


def build_prediction_dataframe(
    true_params,
    pred_params,
):
    n_params = true_params.shape[1]
    true_cols = [
        f"J{i}"
        for i in range(1, n_params + 1)
    ]
    pred_cols = [
        f"J{i}_hat"
        for i in range(1, n_params + 1)
    ]
    return pd.DataFrame(
        np.concatenate([true_params, pred_params], axis=1),
        columns=true_cols + pred_cols,
    )


def build_relative_error_dataframe(
    df,
    epsilon=1e-8,
):
    n_params = len(
        [
            col for col in df.columns
            if col.startswith("J") and not col.endswith("_hat")
        ]
    )

    rel_data = {
        "J1_right_pred": (
            df["J1_hat"] == df["J1"]
        ).astype(int)
    }

    for i in range(2, n_params + 1):
        rel_data[f"J{i}_relative_error"] = (
            np.abs(df[f"J{i}"] - df[f"J{i}_hat"])
            / (np.abs(df[f"J{i}"]) + epsilon)
        )

    return pd.DataFrame(rel_data)


def build_scaled_relative_error_dataframe(
    df,
    epsilon=1e-8,
):
    n_params = len(
        [
            col for col in df.columns
            if col.startswith("J") and not col.endswith("_hat")
        ]
    )

    rel_data = {
        "J1_right_pred": (
            df["J1_hat"] == df["J1"]
        ).astype(int)
    }

    for i in range(2, n_params + 1):
        base_rel = (
            np.abs(df[f"J{i}"] - df[f"J{i}_hat"])
            / (np.abs(df[f"J{i}"]) + epsilon)
        )
        scale = 1.0 - np.tanh(
            0.02
            * np.abs(df["J1"])
            / (np.abs(df[f"J{i}"]) + epsilon)
        )
        rel_data[f"J{i}_relative_error"] = (
            base_rel * scale
        )

    return pd.DataFrame(rel_data)


def save_metrics(df, out_path):
    n_params = len(
        [
            col for col in df.columns
            if col.startswith("J") and not col.endswith("_hat")
        ]
    )

    metrics = {
        "j1_accuracy": float(
            (df["J1"] == df["J1_hat"]).mean()
        ),
    }
    relative_error_df = build_relative_error_dataframe(df)
    scaled_relative_error_df = (
        build_scaled_relative_error_dataframe(df)
    )

    reg_errors = []
    scaled_reg_relative_errors = []
    for i in range(2, n_params + 1):
        error = df[f"J{i}_hat"] - df[f"J{i}"]
        metrics[f"J{i}_mae"] = float(
            np.mean(np.abs(error))
        )
        metrics[f"J{i}_rmse"] = float(
            np.sqrt(np.mean(error ** 2))
        )
        reg_errors.append(np.abs(error.to_numpy()))
        rel_error = relative_error_df[
            f"J{i}_relative_error"
        ].to_numpy()
        metrics[f"J{i}_relative_error"] = float(
            np.mean(rel_error)
        )
        scaled_rel_error = scaled_relative_error_df[
            f"J{i}_relative_error"
        ].to_numpy()
        scaled_reg_relative_errors.append(
            scaled_rel_error
        )

    if reg_errors:
        reg_errors = np.column_stack(reg_errors)
        metrics["overall_reg_mae"] = float(
            reg_errors.mean()
        )
    if scaled_reg_relative_errors:
        scaled_reg_relative_errors = np.column_stack(
            scaled_reg_relative_errors
        )
        metrics["overall_scaled_relative_error"] = float(
            scaled_reg_relative_errors.mean()
        )

    pd.DataFrame([metrics]).to_csv(
        out_path,
        index=False,
    )
    return (
        metrics,
        relative_error_df,
        scaled_relative_error_df,
    )


def plot_learning_curves(history_path, output_dir):
    if not Path(history_path).exists():
        print(
            f"History file not found: {history_path}. "
            f"Skipping learning-curve plots."
        )
        return

    df_losses = pd.read_csv(history_path)
    epochs = np.arange(1, len(df_losses) + 1)
    train_loss_col = (
        "train_raw_loss"
        if "train_raw_loss" in df_losses.columns
        else "train_loss"
    )
    val_loss_col = (
        "val_raw_loss"
        if "val_raw_loss" in df_losses.columns
        else "val_loss"
    )

    if df_losses.empty:
        print(
            f"History file is empty: {history_path}. "
            "Skipping learning-curve plots."
        )
        return

    fig, ax = plt.subplots(
        figsize=(FIGURE_WIDTH, LEARNING_CURVE_HEIGHT)
    )
    fig.subplots_adjust(
        left=0.16,
        right=0.97,
        bottom=0.15,
        top=0.94,
    )
    ax.plot(
        epochs,
        df_losses[train_loss_col],
        color="black",
        linewidth=0.9,
        label="Training loss",
    )
    ax.plot(
        epochs,
        df_losses[val_loss_col],
        color="red",
        linewidth=0.9,
        label="Validation loss",
    )
    ax.set_xlim(0.5, epochs[-1])
    ax.set_xlabel("Epoch", fontsize=7)
    ax.set_ylabel("Loss", fontsize=7)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    # The loss range varies substantially across models.  A fixed 0.0005
    # interval produces thousands of overlapping tick labels for runs whose
    # early losses are much larger, such as the 3-J ld=40 model.
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    y_formatter = mticker.ScalarFormatter(useOffset=False)
    y_formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(y_formatter)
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
    ax.legend(
        frameon=False,
        fontsize=7,
        handlelength=1.5,
        handletextpad=0.4,
        loc="upper right",
    )
    fig.savefig(
        output_dir / "learning_curve.png",
        dpi=OUTPUT_DPI,
    )
    plt.close(fig)

    # Retain the optional log-scale diagnostic generated by earlier versions.
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(
        epochs,
        df_losses[train_loss_col],
        color="blue",
        linewidth=2,
        label="Training Loss",
    )
    ax.plot(
        epochs,
        df_losses[val_loss_col],
        color="red",
        linewidth=2,
        label="Validation Loss",
    )
    ax.set_yscale("log")
    ax.set_xlim(1, epochs[-1])
    ax.set_xlabel("Epochs", fontsize=15)
    ax.set_ylabel("Loss (log)", fontsize=15)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(frameon=True, fontsize=12.5, handletextpad=0.2)
    ax.set_title(
        "Learning Curve for CNN (Log Scale)",
        fontsize=16,
        pad=11,
    )
    plt.tight_layout()
    fig.savefig(
        output_dir / "learning_curve_log.png",
        dpi=300,
    )
    plt.close(fig)


def get_axes_grid(n_panels, ncols=3, scale=(5.0, 4.0)):
    nrows = math.ceil(n_panels / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(scale[0] * ncols, scale[1] * nrows),
    )
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[n_panels:]:
        ax.axis("off")
    return fig, axes


def panels_per_row_for_j_plots(n_params):
    if n_params == 6:
        return 3
    if n_params == 8:
        return 4
    return min(4, n_params)


def plot_error_histograms(df, output_dir):
    n_params = len(
        [
            col for col in df.columns
            if col.startswith("J") and not col.endswith("_hat")
        ]
    )
    n_panels = max(0, n_params - 1)
    if n_panels == 0:
        return
    fig, axes = get_axes_grid(
        n_panels,
        ncols=panels_per_row_for_j_plots(n_params),
    )

    if n_params >= 2:
        error_values = []
        for i in range(2, n_params + 1):
            error_values.append(
                df[f"J{i}"] - df[f"J{i}_hat"]
            )

        min_error = min(err.min() for err in error_values)
        max_error = max(err.max() for err in error_values)
    else:
        min_error, max_error = -1.0, 1.0
    min_error, max_error = -0.3, 0.3
    colors = [
        "#ff7f0e",
        "#2ca02c",
        "#d62728",
        "#9467bd",
        "#8c564b",
        "#e377c2",
        "#7f7f7f",
    ]
    for idx, i in enumerate(range(2, n_params + 1)):
        ax = axes[idx]
        error = df[f"J{i}"] - df[f"J{i}_hat"]
        ax.hist(
            error,
            bins=40,
            color=colors[idx % len(colors)],
            alpha=0.7,
            edgecolor="black",
        )
        ax.set_title(
            f"J{i} Error Distribution",
            fontsize=16,
            pad=10,
        )
        ax.set_xlabel("Error Value", fontsize=13)
        ax.set_ylabel("Counts", fontsize=13)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.set_xlim(min_error, max_error)

    plt.tight_layout()
    fig.savefig(
        output_dir / "parameter_error_histograms.png",
        dpi=300,
    )
    plt.close(fig)


def plot_scaled_relative_error_histograms(
    scaled_relative_error_df,
    output_dir,
):
    rel_columns = [
        col
        for col in scaled_relative_error_df.columns
        if col.endswith("_relative_error")
    ]
    if not rel_columns:
        return

    nrows = PANEL_ROWS
    fig, axes = plt.subplots(
        nrows,
        PANEL_COLUMNS,
        figsize=(
            FIGURE_WIDTH,
            PANEL_FIGURE_HEIGHT * nrows / PANEL_ROWS,
        ),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=0.13,
        right=0.99,
        bottom=0.07,
        top=0.96,
        wspace=PANEL_COLUMN_SPACE,
        hspace=SCALED_RE_ROW_SPACE,
    )
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(rel_columns):]:
        ax.axis("off")

    min_error = min(
        scaled_relative_error_df[col].min()
        for col in rel_columns
    )
    min_error = min(-0.001, float(min_error))
    bin_edges = np.linspace(
        min_error,
        SCALED_RE_X_MAX,
        SCALED_RE_BINS + 1,
    )

    for idx, col in enumerate(rel_columns):
        ax = axes[idx]
        ax.hist(
            scaled_relative_error_df[col],
            bins=bin_edges,
            color="#7F7F7F",
            alpha=0.8,
            edgecolor="black",
            linewidth=0.4,
        )
        param_name = col.replace("_relative_error", "")
        mean_re = float(
            scaled_relative_error_df[col].mean()
        )
        ax.text(
            -0.16 if idx % PANEL_COLUMNS == 0 else -0.12,
            1.02,
            f"({chr(ord('a') + idx)})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7,
            clip_on=False,
        )
        row_index, column_index = divmod(idx, PANEL_COLUMNS)
        if row_index == PANEL_ROWS - 1 or idx == 5:
            ax.set_xlabel("Relative error (RE)", fontsize=7)
        else:
            ax.set_xlabel("")
        ax.set_ylabel("Counts" if column_index == 0 else "", fontsize=7)
        ax.grid(alpha=0.2, linewidth=0.4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=PANEL_TICK_NBINS))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=PANEL_TICK_NBINS))
        ax.tick_params(
            axis="both",
            labelsize=7,
            length=2,
            width=0.5,
            direction="out",
            pad=2,
        )
        if idx == 5:
            ax.tick_params(axis="x", labelbottom=True)
            for tick_label in ax.get_xticklabels():
                tick_label.set_in_layout(False)
            ax.xaxis.label.set_in_layout(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        ax.set_xlim(min_error, SCALED_RE_X_MAX)
        ax.text(
            0.97,
            0.94,
            f"{param_name} RE = {mean_re:.2%}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7,
        )
    fig.savefig(
        output_dir / "parameter_scaled_relative_error_histograms.png",
        dpi=OUTPUT_DPI,
    )
    plt.close(fig)


def plot_true_vs_predicted_scatter(df, output_dir):
    n_params = len(
        [
            col for col in df.columns
            if col.startswith("J") and not col.endswith("_hat")
        ]
    )
    true_columns = [f"J{i}" for i in range(2, n_params + 1)]
    if not true_columns:
        return
    predicted_columns = [f"{column}_hat" for column in true_columns]
    values = df.loc[:, true_columns + predicted_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Prediction data contains non-finite J values.")
    min_value = float(values.min())
    max_value = float(values.max())
    padding = max(0.04, (max_value - min_value) * 0.04)
    limits = (min_value - padding, max_value + padding)

    if len(true_columns) > PANEL_ROWS * PANEL_COLUMNS:
        raise ValueError(
            f"The fixed {PANEL_ROWS}-by-{PANEL_COLUMNS} layout supports "
            f"at most {PANEL_ROWS * PANEL_COLUMNS} panels; received "
            f"{len(true_columns)}."
        )

    nrows = PANEL_ROWS
    fig, axes = plt.subplots(
        nrows,
        PANEL_COLUMNS,
        figsize=(
            FIGURE_WIDTH,
            PANEL_FIGURE_HEIGHT * nrows / PANEL_ROWS,
        ),
        sharex=True,
        sharey=True,
        constrained_layout=False,
    )
    fig.subplots_adjust(
        left=0.13,
        right=0.99,
        bottom=0.07,
        top=0.96,
        wspace=PANEL_COLUMN_SPACE,
        hspace=PANEL_ROW_SPACE,
    )
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(true_columns):]:
        ax.axis("off")

    for idx, column in enumerate(true_columns):
        ax = axes[idx]
        predicted_column = f"{column}_hat"
        ax.scatter(
            df[column],
            df[predicted_column],
            color="black",
            s=1.5,
            alpha=0.16,
            linewidths=0,
        )
        ax.plot(
            (-1, 1),
            (-1, 1),
            color="red",
            linestyle="--",
            linewidth=0.75,
            zorder=3,
        )
        ax.text(
            -0.15 if idx % PANEL_COLUMNS == 0 else -0.08,
            1.02,
            f"({chr(ord('a') + idx)})",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=7,
            clip_on=False,
        )
        ax.text(0.04, 0.96, column, transform=ax.transAxes,
                ha="left", va="top", fontsize=7)
        row_index, column_index = divmod(idx, PANEL_COLUMNS)
        is_bottommost_in_column = idx + PANEL_COLUMNS >= len(true_columns)
        ax.set_xlabel(
            "True J" if row_index == PANEL_ROWS - 1 or is_bottommost_in_column else "",
            fontsize=7,
        )
        ax.set_ylabel(
            "Predicted $\\hat{J}$" if column_index == 0 else "",
            fontsize=7,
        )
        ax.xaxis.set_major_locator(MaxNLocator(nbins=PANEL_TICK_NBINS))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=PANEL_TICK_NBINS))
        ax.tick_params(
            axis="both", labelsize=7, length=2, width=0.5,
            direction="out", pad=2,
        )
        if is_bottommost_in_column:
            ax.tick_params(axis="x", labelbottom=True)
            for tick_label in ax.get_xticklabels():
                tick_label.set_in_layout(False)
            ax.xaxis.label.set_in_layout(False)
        for spine in ax.spines.values():
            spine.set_linewidth(0.5)
        ax.set_xlim(limits)
        ax.set_ylim(limits)
    fig.savefig(
        output_dir / "J_vs_Jhat_scatter.png",
        dpi=OUTPUT_DPI,
    )
    plt.close(fig)


def build_example_dataframe(
    true_params,
    pred_params,
    true_x,
    pred_x,
):
    n_params = true_params.shape[1]
    n_q = true_x.shape[-1] * true_x.shape[-2]

    data = {}
    for i in range(1, n_params + 1):
        data[f"J{i}"] = true_params[:, i - 1]
        data[f"J{i}_hat"] = pred_params[:, i - 1]

    channel_names = [
        "omega_plus",
        "omega_minus",
        "intensity_plus",
        "intensity_minus",
    ]
    for ch_idx, name in enumerate(channel_names):
        flat_true = true_x[:, ch_idx].reshape(len(true_x), n_q)
        flat_pred = pred_x[:, ch_idx].reshape(len(pred_x), n_q)
        for j in range(n_q):
            data[f"{name}_{j + 1}"] = flat_true[:, j]
            data[f"{name}_{j + 1}_hat"] = flat_pred[:, j]

    return pd.DataFrame(data)


def feature_column_groups(N, suffix=""):
    n_q = N * N
    return [
        [f"omega_plus_{i + 1}{suffix}" for i in range(n_q)],
        [f"omega_minus_{i + 1}{suffix}" for i in range(n_q)],
        [f"intensity_plus_{i + 1}{suffix}" for i in range(n_q)],
        [f"intensity_minus_{i + 1}{suffix}" for i in range(n_q)],
    ]


def BZ_parallelogram_plot(
    i_row,
    df,
    N,
    x_cols_groups,
    y_cols,
    output_path,
    predicted=False,
):
    qs = make_bz_parallelogram_qs(N)
    qc = qs_to_cartesian(qs)
    qx = qc[:, 0]
    qy = qc[:, 1]

    hsym = {
        "Γ": (0, 0),
        "K": (1 / 3, 1 / 3),
        "Γ'": (1, 0),
        "K'": (2 / 3, -1 / 3),
        "M": (0.5, 0),
    }
    hsym_cart = {
        name: qs_to_cartesian(
            np.array([[hf, kf]])
        )[0]
        for name, (hf, kf) in hsym.items()
    }

    titles = [
        r"$\omega_{+}$",
        r"$\omega_{-}$",
        r"$I_{+}$",
        r"$I_{-}$",
    ]
    data = [
        df.loc[i_row, x_cols_groups[0]].to_numpy(),
        df.loc[i_row, x_cols_groups[1]].to_numpy(),
        df.loc[i_row, x_cols_groups[2]].to_numpy(),
        df.loc[i_row, x_cols_groups[3]].to_numpy(),
    ]

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 10),
        constrained_layout=True,
    )
    axes = axes.ravel()

    for idx, (ax, values, title) in enumerate(
        zip(axes, data, titles)
    ):
        sc = ax.scatter(
            qx,
            qy,
            c=values,
            s=160,
            cmap="cividis",
        )
        cbar = plt.colorbar(
            sc,
            ax=ax,
            fraction=0.05,
            pad=0.025,
        )
        cbar.ax.tick_params(labelsize=14)

        for name, (x, y) in hsym_cart.items():
            ax.plot(
                x,
                y,
                marker="+",
                color="#B22222",
                ms=10,
                mew=2.0,
            )
            ax.annotate(
                name,
                (x, y),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=18,
                color="#B22222",
                weight="bold",
            )

        ax.set_title(title, fontsize=26, pad=10)
        ax.set_xlabel(
            r"$q_x$" if idx in (2, 3) else "",
            fontsize=18,
        )
        ax.set_ylabel(
            r"$q_y$" if idx in (0, 2) else "",
            fontsize=18,
        )
        ax.tick_params(
            direction="out",
            length=4,
            width=1.2,
            labelsize=14,
        )

    params = df.loc[i_row, y_cols].to_numpy()
    label_prefix = r"\hat{J}" if predicted else "J"
    param_text = ", ".join(
        [
            rf"${label_prefix}_{i}={value:.2f}$"
            for i, value in enumerate(params, start=1)
        ]
    )
    fig.suptitle(
        f"Dispersion and Intensity in BZ Parallelogram (N={N})\n{param_text}",
        fontsize=24,
    )
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def error_parallelogram_plot(
    i_row,
    df_true,
    df_pred,
    N,
    output_path,
    relative=False,
):
    qs = make_bz_parallelogram_qs(N)
    qc = qs_to_cartesian(qs)
    qx = qc[:, 0]
    qy = qc[:, 1]

    true_groups = feature_column_groups(N)
    pred_groups = feature_column_groups(N, suffix="_hat")
    titles = [
        r"$\omega_{+}$ Error",
        r"$\omega_{-}$ Error",
        r"$I_{+}$ Error",
        r"$I_{-}$ Error",
    ]

    errors = []
    for true_cols, pred_cols in zip(true_groups, pred_groups):
        true_vals = df_true.loc[i_row, true_cols].to_numpy()
        pred_vals = df_pred.loc[i_row, pred_cols].to_numpy()
        diff = np.abs(true_vals - pred_vals)
        if relative:
            diff = diff / (np.abs(true_vals) + 1e-8)
        errors.append(diff)

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(16, 10),
        constrained_layout=True,
    )
    axes = axes.ravel()

    if relative:
        cmap = LinearSegmentedColormap.from_list(
            "white_to_red",
            ["#ffffff", "#7F0000"],
        )
    else:
        cmap = LinearSegmentedColormap.from_list(
            "white_to_blue",
            ["#ffffff", "#08306b"],
        )

    for idx, (ax, values, title) in enumerate(
        zip(axes, errors, titles)
    ):
        if relative:
            mask = values <= 0.05
            ax.scatter(
                qx[mask],
                qy[mask],
                c="white",
                s=160,
                edgecolors="black",
                linewidths=0.4,
            )
            sc = ax.scatter(
                qx[~mask],
                qy[~mask],
                c=values[~mask],
                s=160,
                cmap=cmap,
                edgecolors="black",
                linewidths=0.4,
            )
        else:
            sc = ax.scatter(
                qx,
                qy,
                c=values,
                s=160,
                cmap=cmap,
                edgecolors="black",
                linewidths=0.4,
            )

        cbar = plt.colorbar(
            sc,
            ax=ax,
            fraction=0.05,
            pad=0.025,
        )
        if relative:
            cbar.formatter = mticker.PercentFormatter(
                xmax=1.0,
                decimals=1,
            )
            cbar.update_ticks()
        cbar.ax.tick_params(labelsize=14)

        ax.set_title(title if not relative else title.replace("Error", "RE"), fontsize=24, pad=10)
        ax.set_xlabel(
            r"$q_x$" if idx in (2, 3) else "",
            fontsize=18,
        )
        ax.set_ylabel(
            r"$q_y$" if idx in (0, 2) else "",
            fontsize=18,
        )
        ax.tick_params(
            direction="out",
            length=4,
            width=1.2,
            labelsize=14,
        )

    n_params = len(
        [
            col for col in df_true.columns
            if col.startswith("J") and not col.endswith("_hat")
        ]
    )
    true_params = df_true.loc[i_row, parameter_columns(n_params)].to_numpy()
    pred_params = df_pred.loc[i_row, parameter_columns(n_params, "_hat")].to_numpy()
    fig.text(
        0.5,
        1.03,
        "  ".join(
            [
                rf"$(J_{i}, \hat{{J}}_{i})=({true_val:.2f}, {pred_val:.2f})$"
                for i, (true_val, pred_val) in enumerate(
                    zip(true_params, pred_params),
                    start=1,
                )
            ]
        ),
        ha="center",
        va="top",
        fontsize=18,
    )
    fig.suptitle(
        "Relative Errors in BZ Parallelogram"
        if relative
        else "Absolute Errors in BZ Parallelogram",
        fontsize=24,
        y=1.09,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def evaluate_parameter_set(
    dataset_name,
    true_params,
    model,
    generator,
    x_mean,
    x_std,
    args,
    device,
    output_dir,
    seed,
    add_noise_flag=True,
):
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(seed)
    true_x, _, _ = generator.generate_batch(true_params)
    if add_noise_flag and args.noise_model == "poisson":
        measurement_generator = HoneycombSpectraGenerator(
            qs=make_bz_parallelogram_qs(args.N), N=args.N,
            n_params=true_params.shape[1], S=args.S, h=args.h,
            **measurement_kwargs(args),
        )
        measurement_generator._rng = np.random.default_rng(seed)
        eval_x, _, _ = measurement_generator.generate_batch(true_params)
    elif add_noise_flag and args.noise_model == "gaussian":
        eval_x = add_noise(
            true_x,
            sigma_omega=args.sigma_omega,
            sigma_intensity=args.sigma_intensity,
            rng=rng,
        )
    else:
        eval_x = np.array(
            true_x,
            copy=True,
        ).astype(np.float32, copy=False)
    model_x = eval_x[:, :2] if args.omegas_only else eval_x
    normalized_x = (
        model_x - x_mean
    ) / (
        x_std + 1e-8
    )

    pred_params = predict_params(
        model=model,
        x=normalized_x,
        batch_size=args.batch_size,
        device=device,
    )
    pred_x, _, _ = generator.generate_batch(pred_params)

    prediction_df = build_prediction_dataframe(
        true_params,
        pred_params,
    )
    prediction_path = output_dir / "xtest_Js_Js_hat.csv"
    prediction_df.to_csv(
        prediction_path,
        index=False,
    )

    (
        metrics,
        _relative_error_df,
        scaled_relative_error_df,
    ) = save_metrics(
        prediction_df,
        output_dir / "evaluation_metrics.csv",
    )

    print(f"[{dataset_name}] Saved predictions to {prediction_path}")
    print(
        f"[{dataset_name}] J1 accuracy: "
        f"{metrics['j1_accuracy']:.4f}"
    )
    if "overall_reg_mae" in metrics:
        print(
            f"[{dataset_name}] Overall regression MAE: "
            f"{metrics['overall_reg_mae']:.6f}"
        )
    if "overall_scaled_relative_error" in metrics:
        print(
            f"[{dataset_name}] Overall scaled relative error: "
            f"{metrics['overall_scaled_relative_error']:.2%}"
        )

    plot_error_histograms(
        prediction_df,
        output_dir=output_dir,
    )
    plot_true_vs_predicted_scatter(
        prediction_df,
        output_dir=output_dir,
    )
    plot_scaled_relative_error_histograms(
        scaled_relative_error_df,
        output_dir=output_dir,
    )

    n_examples = min(args.n_examples, len(true_params))
    if n_examples > 0:
        example_indices = rng.choice(
            len(true_params),
            size=n_examples,
            replace=False,
        )

        example_df = build_example_dataframe(
            true_params=true_params[example_indices],
            pred_params=pred_params[example_indices],
            true_x=eval_x[example_indices],
            pred_x=pred_x[example_indices],
        )
        example_df.to_csv(
            output_dir / "xtest_2omegas_2intensities_2Js_examples.csv",
            index=False,
        )

        true_feature_groups = feature_column_groups(args.N)
        pred_feature_groups = feature_column_groups(
            args.N,
            suffix="_hat",
        )
        true_param_cols = parameter_columns(true_params.shape[1])
        pred_param_cols = parameter_columns(
            true_params.shape[1],
            suffix="_hat",
        )

        for plot_idx in range(n_examples):
            BZ_parallelogram_plot(
                i_row=plot_idx,
                df=example_df,
                N=args.N,
                x_cols_groups=true_feature_groups,
                y_cols=true_param_cols,
                output_path=output_dir / f"true_omegas_intensity_2D_plot{plot_idx + 1}.png",
                predicted=False,
            )
            BZ_parallelogram_plot(
                i_row=plot_idx,
                df=example_df,
                N=args.N,
                x_cols_groups=pred_feature_groups,
                y_cols=pred_param_cols,
                output_path=output_dir / f"predicted_omegas_intensity_2D_plot{plot_idx + 1}.png",
                predicted=True,
            )
            error_parallelogram_plot(
                i_row=plot_idx,
                df_true=example_df,
                df_pred=example_df,
                N=args.N,
                output_path=output_dir / f"absolute_errors_for_omegas_intensities_2D_plot{plot_idx + 1}.png",
                relative=False,
            )
            error_parallelogram_plot(
                i_row=plot_idx,
                df_true=example_df,
                df_pred=example_df,
                N=args.N,
                output_path=output_dir / f"RE_for_omegas_intensities_2D_plot{plot_idx + 1}.png",
                relative=True,
            )

    summary_row = {
        "dataset": dataset_name,
        "n_samples": len(true_params),
        "noise_applied": int(add_noise_flag and args.noise_model != "none"),
        "noise_model": args.noise_model if add_noise_flag else "none",
        "T": args.T if add_noise_flag and args.noise_model == "poisson" else np.inf,
    }
    if args.noise_model == "poisson":
        summary_row.update({name: getattr(args, name) for name in (
            "fwhm", "bgrate", "window_nsigma", "e_min", "e_max", "n_energy_bins"
        )})
    summary_row.update(metrics)
    return summary_row


def main():
    args = parse_args()
    if args.n_samples <= 0 or args.batch_size <= 0 or args.n_examples < 0:
        raise ValueError("Sample and batch counts must be positive; examples must be nonnegative.")

    device = torch.device(
        args.device
        or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint_path, history_path = resolve_default_paths(args)

    (
        model, x_mean, x_std, n_params, linear_density, model_type,
        checkpoint_noise_model, checkpoint_poisson_noise,
        checkpoint_gaussian_noise,
        args.N, args.S, args.h,
    ) = prepare_model(
        checkpoint_path=checkpoint_path,
        n_params=args.n_params,
        linear_density=args.linear_density,
        model_type=args.model_type,
        N=args.N,
        device=device,
        omegas_only=args.omegas_only,
        S=args.S,
        h=args.h,
    )
    restore_evaluation_noise_settings(
        args, checkpoint_noise_model, checkpoint_poisson_noise,
        checkpoint_gaussian_noise,
    )

    if args.output_dir is None:
        if linear_density is None:
            output_dir = Path("evaluation_outputs")
        else:
            output_dir = Path(
                build_default_evaluation_output_dir(
                    n_params=n_params,
                    linear_density=linear_density,
                    model_type=model_type,
                    omegas_only=args.omegas_only,
                )
            )
    else:
        output_dir = Path(args.output_dir)
    if args.output_dir is None and args.noise_model != "gaussian":
        output_dir = Path(str(output_dir) + "_" + args.noise_model)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    split_path = args.split_path
    if split_path is None:
        checkpoint_file = Path(checkpoint_path)
        candidate = checkpoint_file.with_name(
            checkpoint_file.name.replace("best_model_", "parameter_split_", 1)
        ).with_suffix(".csv")
        if candidate.exists():
            split_path = str(candidate)
    if split_path is None:
        if linear_density is None:
            raise ValueError(
                "Unable to infer linear_density for locating the saved parameter split. "
                "Provide --linear-density or --split-path."
            )
        split_path = build_default_paths(
            n_params=n_params,
            linear_density=linear_density,
            model_type=model_type,
            omegas_only=args.omegas_only,
        )["split_path"]

    qs = make_bz_parallelogram_qs(args.N)
    generator = HoneycombSpectraGenerator(
        qs=qs,
        N=args.N,
        n_params=n_params,
        S=args.S,
        h=args.h,
    )

    plot_learning_curves(
        history_path=history_path,
        output_dir=output_dir,
    )

    test_split_params = load_test_split_params(
        split_path=split_path,
        n_params=n_params,
        linear_density=linear_density,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        split_seed=args.split_seed,
    )
    random_params_path = (
        Path(args.random_params_path)
        if args.random_params_path is not None
        else output_dir / "random_test_params.csv"
    )
    random_params = load_or_create_random_test_params(
        random_params_path=random_params_path,
        n_samples=args.n_samples,
        n_params=n_params,
        seed=args.seed,
    )

    summary_rows = [
        evaluate_parameter_set(
            dataset_name="test_split",
            true_params=test_split_params,
            model=model,
            generator=generator,
            x_mean=x_mean,
            x_std=x_std,
            args=args,
            device=device,
            output_dir=output_dir / "test_split",
            seed=args.seed,
            add_noise_flag=True,
        ),
        evaluate_parameter_set(
            dataset_name="test_split_no_noise",
            true_params=test_split_params,
            model=model,
            generator=generator,
            x_mean=x_mean,
            x_std=x_std,
            args=args,
            device=device,
            output_dir=output_dir / "test_split_no_noise",
            seed=args.seed + 1,
            add_noise_flag=False,
        ),
        evaluate_parameter_set(
            dataset_name="random",
            true_params=random_params,
            model=model,
            generator=generator,
            x_mean=x_mean,
            x_std=x_std,
            args=args,
            device=device,
            output_dir=output_dir / "random",
            seed=args.seed + 2,
            add_noise_flag=True,
        ),
        evaluate_parameter_set(
            dataset_name="random_no_noise",
            true_params=random_params,
            model=model,
            generator=generator,
            x_mean=x_mean,
            x_std=x_std,
            args=args,
            device=device,
            output_dir=output_dir / "random_no_noise",
            seed=args.seed + 3,
            add_noise_flag=False,
        ),
    ]
    summary_path = output_dir / "evaluation_summary.csv"
    pd.DataFrame(summary_rows).to_csv(
        summary_path,
        index=False,
    )
    print(f"Saved evaluation summary to {summary_path}")


if __name__ == "__main__":
    main()
