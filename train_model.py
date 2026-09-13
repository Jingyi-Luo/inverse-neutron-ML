"""Train honeycomb models with Gaussian, Poisson, or clean spectra."""

import argparse
import multiprocessing as mp
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from pathlib import Path
from time import perf_counter
from torch.utils.data import DataLoader
from torch.utils.data import IterableDataset
from torch.utils.data import get_worker_info

from fast_parallel_generate_data_2d import add_measurement_arguments, measurement_kwargs
from fast_parallel_generate_data_2d import generate_honeycomb_params
from fast_parallel_generate_data_2d import HoneycombSpectraGenerator
from fast_parallel_generate_data_2d import make_bz_parallelogram_qs


DEFAULT_TRAIN_RATIO = 0.8
DEFAULT_VAL_RATIO = 0.1
DEFAULT_SPLIT_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-type",
        type=str.upper,
        choices=("CNN2D", "CNN1D", "FFNN"),
        default="CNN2D",
        help=(
            "Model architecture: two-dimensional CNN, one-dimensional CNN, "
            "or fully connected feed-forward network."
        ),
    )
    parser.add_argument(
        "--n-params",
        type=int,
        default=6,
        help="Number of active exchange parameters, including J1.",
    )
    parser.add_argument(
        "--linear-density",
        type=int,
        default=10,
        help="Grid density used to generate J2..J{n_params}.",
    )
    parser.add_argument(
        "--N",
        type=int,
        default=16,
        help="BZ grid size along each axis.",
    )
    parser.add_argument(
        "--S",
        type=float,
        default=0.5,
        help="Spin magnitude used during spectrum generation.",
    )
    parser.add_argument(
        "--h",
        type=float,
        default=10.0,
        help="External field used during spectrum generation.",
    )
    parser.add_argument(
        "--train-sigma-omega",
        type=float,
        default=0.05,
        help="Relative noise scale applied to omega channels during training data generation.",
    )
    parser.add_argument(
        "--train-sigma-intensity",
        type=float,
        default=0.05,
        help="Relative noise scale applied to intensity channels during training data generation.",
    )
    parser.add_argument(
        "--omegas-only",
        action="store_true",
        help=(
            "Train using only the omega-plus and omega-minus channels, "
            "excluding both intensity channels."
        ),
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=150,
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate for the Adam optimizer.",
    )
    parser.add_argument(
        "--split-path",
        type=str,
        default=None,
        help="Optional CSV path for the saved parameter split.",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=DEFAULT_TRAIN_RATIO,
        help="Fraction of the parameter grid assigned to training.",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=DEFAULT_VAL_RATIO,
        help="Fraction of the parameter grid assigned to validation.",
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=DEFAULT_SPLIT_SEED,
        help="Random seed used when shuffling the parameter grid split.",
    )
    parser.add_argument(
        "--history-path",
        type=str,
        default=None,
        help="Optional CSV path for training history.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        default=None,
        help="Optional checkpoint path for the best model.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help=(
            "Optional folder used for default split/history/checkpoint files. "
            "Ignored when an explicit file path is provided."
        ),
    )
    parser.add_argument(
        "--train-workers",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--eval-workers",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=128,
        help="Number of parameter rows to generate at once inside dataset workers.",
    )
    parser.add_argument(
        "--stats-batch-size",
        type=int,
        default=256,
        help="Number of parameter rows to generate at once while computing normalization stats.",
    )
    parser.add_argument(
        "--normalization-mode",
        type=str,
        choices=("feature", "channel"),
        default="feature",
        help=(
            "Normalization statistics mode: "
            "'feature' computes separate stats for each (channel, qx, qy) "
            "location, while 'channel' averages over spatial positions within "
            "each channel."
        ),
    )
    parser.add_argument("--noise-model", choices=("gaussian", "poisson", "none"), default="gaussian")
    parser.add_argument("--prefetch-factor", type=int, default=2)
    add_measurement_arguments(parser)
    return parser.parse_args()


def build_default_paths(
    n_params,
    linear_density,
    model_type="CNN2D",
    omegas_only=False,
    output_dir=None,
    noise_suffix=None,
):
    suffix = (
        f"{n_params}Js_ld{linear_density}_"
        f"{model_type.lower()}"
    )
    if omegas_only:
        suffix += "_omegas_only"
    if noise_suffix:
        suffix += f"_{noise_suffix}"
    if output_dir is None:
        output_dir = Path(f"training_outputs_{suffix}")
    else:
        output_dir = Path(output_dir)
    return {
        "output_dir": str(output_dir),
        "split_path": str(
            output_dir / f"parameter_split_{suffix}.csv"
        ),
        "history_path": str(
            output_dir / f"training_history_{suffix}.csv"
        ),
        "checkpoint_path": str(
            output_dir / f"best_model_{suffix}.pt"
        ),
        "processing_time_path": str(
            output_dir / f"processing_time_{suffix}.txt"
        ),
    }


def generate_sample_from_params(
    row,
    generator,
):
    x, y_cls, y_reg = generator.generate_batch(
        np.asarray(row, dtype=np.float32)[None, :]
    )
    return x[0], int(y_cls[0]), y_reg[0]


def split_parameter_grid(
    Js_array,
    train_ratio=DEFAULT_TRAIN_RATIO,
    val_ratio=DEFAULT_VAL_RATIO,
    seed=DEFAULT_SPLIT_SEED,
):
    train_idx, val_idx, test_idx = build_split_indices(
        len(Js_array),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    return (
        Js_array[train_idx],
        Js_array[val_idx],
        Js_array[test_idx],
    )


def build_split_indices(
    n_samples,
    train_ratio=DEFAULT_TRAIN_RATIO,
    val_ratio=DEFAULT_VAL_RATIO,
    seed=DEFAULT_SPLIT_SEED,
):
    validate_split_ratios(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
    )

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)

    n_total = len(indices)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_idx = indices[:n_train]
    val_idx = indices[n_train:n_train + n_val]
    test_idx = indices[n_train + n_val:]

    return train_idx, val_idx, test_idx


def validate_split_ratios(
    *,
    train_ratio,
    val_ratio,
):
    test_ratio = 1.0 - train_ratio - val_ratio

    if not 0.0 < train_ratio < 1.0:
        raise ValueError(
            "train_ratio must be between 0 and 1."
        )
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(
            "val_ratio must be between 0 and 1."
        )
    if test_ratio <= 0.0:
        raise ValueError(
            "train_ratio + val_ratio must be less than 1 so the test split is non-empty."
        )


def save_parameter_split(
    split_path,
    train_params,
    val_params,
    test_params,
    *,
    n_params,
):
    split_path = Path(split_path)
    split_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    columns = [
        f"J{i}"
        for i in range(1, n_params + 1)
    ]

    train_df = pd.DataFrame(
        train_params,
        columns=columns,
    )
    train_df["split"] = "train"

    val_df = pd.DataFrame(
        val_params,
        columns=columns,
    )
    val_df["split"] = "val"

    test_df = pd.DataFrame(
        test_params,
        columns=columns,
    )
    test_df["split"] = "test"

    split_df = pd.concat(
        [train_df, val_df, test_df],
        ignore_index=True,
    )
    split_df.to_csv(split_path, index=False)


def load_or_create_parameter_split(
    Js_array,
    split_path,
    *,
    n_params,
    train_ratio=DEFAULT_TRAIN_RATIO,
    val_ratio=DEFAULT_VAL_RATIO,
    seed=DEFAULT_SPLIT_SEED,
):
    split_path = Path(split_path)
    columns = [
        f"J{i}"
        for i in range(1, n_params + 1)
    ]

    if split_path.exists():
        split_df = pd.read_csv(split_path)
        required_columns = columns + ["split"]

        if (
            len(split_df) == len(Js_array)
            and all(
                col in split_df.columns
                for col in required_columns
            )
        ):
            print(f"Loaded split from {split_path}")

            train_params = split_df.loc[
                split_df["split"] == "train",
                columns,
            ].to_numpy(dtype=np.float32)
            val_params = split_df.loc[
                split_df["split"] == "val",
                columns,
            ].to_numpy(dtype=np.float32)
            test_params = split_df.loc[
                split_df["split"] == "test",
                columns,
            ].to_numpy(dtype=np.float32)

            return train_params, val_params, test_params

        print(
            f"Split file {split_path} does not match the current "
            f"grid configuration. Rebuilding it."
        )

    train_idx, val_idx, test_idx = build_split_indices(
        len(Js_array),
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_params = Js_array[train_idx]
    val_params = Js_array[val_idx]
    test_params = Js_array[test_idx]

    save_parameter_split(
        split_path,
        train_params,
        val_params,
        test_params,
        n_params=n_params,
    )

    print(f"Saved split to {split_path}")

    return train_params, val_params, test_params


def load_parameter_split_file(
    split_path,
    *,
    n_params,
):
    split_path = Path(split_path)
    columns = [
        f"J{i}"
        for i in range(1, n_params + 1)
    ]
    split_df = pd.read_csv(split_path)
    required_columns = columns + ["split"]

    missing_columns = [
        col
        for col in required_columns
        if col not in split_df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Split file {split_path} is missing columns: "
            f"{missing_columns}"
        )

    valid_splits = {"train", "val", "test"}
    found_splits = set(split_df["split"].unique())
    invalid_splits = found_splits - valid_splits
    if invalid_splits:
        raise ValueError(
            f"Split file {split_path} contains invalid split labels: "
            f"{sorted(invalid_splits)}"
        )

    train_params = split_df.loc[
        split_df["split"] == "train",
        columns,
    ].to_numpy(dtype=np.float32)
    val_params = split_df.loc[
        split_df["split"] == "val",
        columns,
    ].to_numpy(dtype=np.float32)
    test_params = split_df.loc[
        split_df["split"] == "test",
        columns,
    ].to_numpy(dtype=np.float32)

    if len(train_params) == 0:
        raise ValueError(
            f"Split file {split_path} has no rows with split='train'."
        )
    if len(val_params) == 0:
        raise ValueError(
            f"Split file {split_path} has no rows with split='val'."
        )
    if len(test_params) == 0:
        raise ValueError(
            f"Split file {split_path} has no rows with split='test'."
        )

    print(f"Loaded split from {split_path}")
    return train_params, val_params, test_params


def compute_normalization_stats(
    Js_array,
    generator,
    N=16,
    m_bands=4,
    batch_size=2048,
    normalization_mode="feature",
    add_noise=False,
    sigma_omega=0.05,
    sigma_intensity=0.05,
    seed=42,
    channel_indices=None,
):
    if channel_indices is None:
        channel_indices = tuple(range(m_bands))
    channel_indices = tuple(channel_indices)
    if len(channel_indices) != m_bands:
        raise ValueError(
            "m_bands must match the number of selected input channels."
        )

    if normalization_mode == "feature":
        running_sum = np.zeros(
            (m_bands, N, N),
            dtype=np.float64,
        )
        running_sq = np.zeros(
            (m_bands, N, N),
            dtype=np.float64,
        )
    elif normalization_mode == "channel":
        running_sum = np.zeros(
            (m_bands,),
            dtype=np.float64,
        )
        running_sq = np.zeros(
            (m_bands,),
            dtype=np.float64,
        )
    else:
        raise ValueError(
            "normalization_mode must be 'feature' or 'channel'."
        )

    total_count = 0
    rng = np.random.default_rng(seed)

    for start in range(0, len(Js_array), batch_size):
        stop = min(start + batch_size, len(Js_array))
        x, _, _ = generator.generate_batch(
            Js_array[start:stop]
        )

        if add_noise:
            x = add_noise_to_batch(
                x,
                rng=rng,
                N=N,
                sigma_omega=sigma_omega,
                sigma_intensity=sigma_intensity,
            )

        x = x[:, channel_indices]

        if normalization_mode == "feature":
            running_sum += x.sum(
                axis=0
            )
            running_sq += (
                x ** 2
            ).sum(
                axis=0
            )
            total_count += x.shape[0]
        else:
            running_sum += x.sum(
                axis=(0, 2, 3)
            )
            running_sq += (
                x ** 2
            ).sum(
                axis=(0, 2, 3)
            )
            total_count += x.shape[0] * N * N

    mean = running_sum / total_count
    var = running_sq / total_count - mean ** 2
    std = np.sqrt(
        np.maximum(var, 1e-12)
    )

    if normalization_mode == "channel":
        mean = np.broadcast_to(
            mean[:, None, None],
            (m_bands, N, N),
        ).copy()
        std = np.broadcast_to(
            std[:, None, None],
            (m_bands, N, N),
        ).copy()

    return mean.astype(np.float32), std.astype(np.float32)


def add_noise_to_batch(
    x,
    rng,
    N,
    sigma_omega=0.05,
    sigma_intensity=0.05,
):
    omega_plus = x[:, 0]
    omega_minus = x[:, 1]
    intensity_plus = x[:, 2]
    intensity_minus = x[:, 3]

    bandwidth = (
        omega_plus.reshape(len(x), -1).max(axis=1)
        - omega_minus.reshape(len(x), -1).min(axis=1)
    )
    max_intensity = np.maximum(
        intensity_plus.reshape(len(x), -1).max(axis=1),
        intensity_minus.reshape(len(x), -1).max(axis=1),
    )

    omega_std = sigma_omega * bandwidth
    intensity_std = sigma_intensity * max_intensity

    x = np.array(x, copy=True)
    x[:, 0] += rng.normal(
        loc=0.0,
        scale=omega_std[:, None, None],
        size=(len(x), N, N),
    )
    x[:, 1] += rng.normal(
        loc=0.0,
        scale=omega_std[:, None, None],
        size=(len(x), N, N),
    )
    x[:, 2] += rng.normal(
        loc=0.0,
        scale=intensity_std[:, None, None],
        size=(len(x), N, N),
    )
    x[:, 3] += rng.normal(
        loc=0.0,
        scale=intensity_std[:, None, None],
        size=(len(x), N, N),
    )
    return x


class CNN2D(nn.Module):
    """
    2D CNN for Brillouin zone data.
    """

    def __init__(
        self,
        num_vals_class,
        num_outputs_reg,
        N=16,
        input_channels=4,
    ):
        super().__init__()

        self.conv1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=16,
            kernel_size=3,
            padding=1,
        )
        self.conv2 = nn.Conv2d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1,
        )
        self.conv3 = nn.Conv2d(
            in_channels=32,
            out_channels=60,
            kernel_size=3,
            padding=1,
        )

        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, N, N)
            x = F.max_pool2d(
                F.relu(self.conv1(dummy)),
                kernel_size=2,
            )
            x = F.max_pool2d(
                F.relu(self.conv2(x)),
                kernel_size=2,
            )
            x = F.max_pool2d(
                F.relu(self.conv3(x)),
                kernel_size=2,
            )
            flatten_dim = x.view(1, -1).size(1)

        self.fc1 = nn.Linear(flatten_dim, 64)
        self.J1_head = nn.Linear(64, num_vals_class)
        self.regression_head = nn.Linear(
            64,
            num_outputs_reg,
        )

    def forward(self, x):
        x = F.max_pool2d(
            F.relu(self.conv1(x)),
            kernel_size=2,
            stride=2,
        )
        x = F.max_pool2d(
            F.relu(self.conv2(x)),
            kernel_size=2,
            stride=2,
        )
        x = F.max_pool2d(
            F.relu(self.conv3(x)),
            kernel_size=2,
            stride=2,
        )

        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))

        J1_logits = self.J1_head(x)
        reg_pred = self.regression_head(x)

        return J1_logits, reg_pred


class CNN1D(nn.Module):
    """
    1D CNN adapted from the notebook model for flattened BZ spectra.
    """

    def __init__(
        self,
        num_vals_class,
        num_outputs_reg,
        N=16,
        input_channels=4,
    ):
        super().__init__()

        sequence_length = N * N

        self.conv1 = nn.Conv1d(
            in_channels=input_channels,
            out_channels=16,
            kernel_size=5,
        )
        self.conv2 = nn.Conv1d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
        )

        with torch.no_grad():
            dummy = torch.zeros(1, input_channels, sequence_length)
            x = F.max_pool1d(
                F.relu(self.conv1(dummy)),
                kernel_size=2,
            )
            x = F.max_pool1d(
                F.relu(self.conv2(x)),
                kernel_size=2,
            )
            flatten_dim = x.view(1, -1).size(1)

        self.fc1 = nn.Linear(flatten_dim, 64)
        self.J1_head = nn.Linear(64, num_vals_class)
        self.regression_head = nn.Linear(
            64,
            num_outputs_reg,
        )

    def forward(self, x):
        if x.ndim == 4:
            x = x.reshape(
                x.size(0),
                x.size(1),
                -1,
            )

        x = F.max_pool1d(
            F.relu(self.conv1(x)),
            kernel_size=2,
        )
        x = F.max_pool1d(
            F.relu(self.conv2(x)),
            kernel_size=2,
        )

        x = torch.flatten(x, start_dim=1)
        x = F.relu(self.fc1(x))

        J1_logits = self.J1_head(x)
        reg_pred = self.regression_head(x)

        return J1_logits, reg_pred


class FFNN(nn.Module):
    """
    Feed-forward network adapted from the intensity FFNN notebook.
    """

    def __init__(
        self,
        num_vals_class,
        num_outputs_reg,
        N=16,
        input_channels=4,
    ):
        super().__init__()

        input_dim = input_channels * N * N

        self.dense_1 = nn.Linear(input_dim, 128)
        #self.bn_1 = nn.BatchNorm1d(64)
        #self.dropout_1 = nn.Dropout(0.2)

        self.dense_2 = nn.Linear(128, 64)
        #self.bn_2 = nn.BatchNorm1d(32)
        #self.dropout_2 = nn.Dropout(0.2)

        self.dense_3 = nn.Linear(64, 32)
        #self.bn_3 = nn.BatchNorm1d(16)
        #self.dropout_3 = nn.Dropout(0.2)

        self.J1_head = nn.Linear(32, num_vals_class)
        self.regression_head = nn.Linear(
            32,
            num_outputs_reg,
        )

    def forward(self, x):
        if x.ndim > 2:
            x = torch.flatten(x, start_dim=1)

        x = F.relu(self.dense_1(x))
        #x = self.bn_1(x)
        #x = self.dropout_1(x)

        x = F.relu(self.dense_2(x))
        #x = self.bn_2(x)
        #x = self.dropout_2(x)

        x = F.relu(self.dense_3(x))
        #x = self.bn_3(x)
        #x = self.dropout_3(x)

        J1_logits = self.J1_head(x)
        reg_pred = self.regression_head(x)

        return J1_logits, reg_pred


def build_model(
    model_type,
    num_vals_class,
    num_outputs_reg,
    N=16,
    input_channels=4,
):
    if model_type == "CNN2D":
        return CNN2D(
            num_vals_class,
            num_outputs_reg,
            N=N,
            input_channels=input_channels,
        )

    if model_type == "CNN1D":
        return CNN1D(
            num_vals_class,
            num_outputs_reg,
            N=N,
            input_channels=input_channels,
        )

    if model_type == "FFNN":
        return FFNN(
            num_vals_class,
            num_outputs_reg,
            N=N,
            input_channels=input_channels,
        )

    raise ValueError(
        f"Unsupported model_type: {model_type}"
    )


def measurement_suffix(args):
    """Return a filesystem-safe, informative identifier for the setup."""
    def number(value):
        return format(value, "g").replace("-", "m").replace(".", "p")

    return (
        f"poisson_T{number(args.T)}_fwhm{number(args.fwhm)}"
        f"_bg{number(args.bgrate)}_bins{args.n_energy_bins}"
    )


def validate_args(args):
    if not 2 <= args.n_params <= 8:
        raise ValueError("--n-params must be between 2 and 8.")
    validate_split_ratios(train_ratio=args.train_ratio, val_ratio=args.val_ratio)
    if args.noise_model == "poisson":
        measurement_kwargs(args)
    for value in (args.train_sigma_omega, args.train_sigma_intensity):
        if not np.isfinite(value) or value < 0:
            raise ValueError("Gaussian noise scales must be finite and nonnegative.")
    for name in (
        "epochs", "batch_size", "generation_batch_size", "stats_batch_size"
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive.")
    for name in ("train_workers", "eval_workers"):
        if getattr(args, name) < 0:
            raise ValueError(f"--{name.replace('_', '-')} cannot be negative.")
    if args.prefetch_factor <= 0:
        raise ValueError("--prefetch-factor must be positive.")


def make_generator(args, *, n_params, seed):
    generator = HoneycombSpectraGenerator(
        qs=make_bz_parallelogram_qs(args.N), N=args.N, n_params=n_params,
        S=args.S, h=args.h,
        **measurement_kwargs(args, args.noise_model == "poisson"),
    )
    generator._rng = np.random.default_rng(seed)
    return generator


class HoneycombGeneratedDataset(IterableDataset):
    """Generate independently seeded spectra on demand.

    A shared epoch counter keeps persistent worker processes synchronized with
    the main training loop, so the training data receives a new noise realization
    every epoch while validation and test draws remain fixed.
    """

    def __init__(
        self,
        params,
        *,
        args,
        n_params,
        x_mean,
        x_std,
        channel_indices,
        seed,
        shuffle,
        resample_each_epoch,
    ):
        super().__init__()
        self.params = np.asarray(params, dtype=np.float32)
        self.args = args
        self.n_params = n_params
        self.x_mean = np.asarray(x_mean, dtype=np.float32)
        self.x_std = np.asarray(x_std, dtype=np.float32)
        self.channel_indices = tuple(channel_indices)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.resample_each_epoch = bool(resample_each_epoch)
        self._epoch = mp.Value("i", 0)

    def set_epoch(self, epoch):
        with self._epoch.get_lock():
            self._epoch.value = int(epoch)

    def __iter__(self):
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        params = self.params if worker is None else self.params[worker_id::worker.num_workers]
        epoch = self._epoch.value if self.resample_each_epoch else 0
        rng_seed = self.seed + 1_000_003 * epoch + 10_007 * worker_id
        rng = np.random.default_rng(rng_seed)
        generator = make_generator(self.args, n_params=self.n_params, seed=rng_seed)

        indices = np.arange(len(params))
        if self.shuffle:
            rng.shuffle(indices)

        for start in range(0, len(indices), self.args.generation_batch_size):
            batch_indices = indices[start:start + self.args.generation_batch_size]
            x, y_cls, y_reg = generator.generate_batch(params[batch_indices])
            if self.args.noise_model == "gaussian":
                x = add_noise_to_batch(x, rng, self.args.N,
                                       self.args.train_sigma_omega,
                                       self.args.train_sigma_intensity)
            x = x[:, self.channel_indices]
            x = (x - self.x_mean) / (self.x_std + 1e-8)
            x = np.ascontiguousarray(x.astype(np.float32, copy=False))
            for sample_idx in range(len(x)):
                yield x[sample_idx], np.int64(y_cls[sample_idx]), y_reg[sample_idx]


def make_loader(dataset, *, batch_size, workers, prefetch_factor, device):
    kwargs = {
        "batch_size": batch_size,
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": workers > 0,
    }
    if workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(dataset, **kwargs)


def run_epoch(model, loader, criterion_cls, criterion_reg, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "cls": 0.0, "reg": 0.0, "count": 0}

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for xb, yb_cls, yb_reg in loader:
            xb = xb.to(device, non_blocking=True)
            yb_cls = yb_cls.to(device, non_blocking=True)
            yb_reg = yb_reg.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad()

            logits, reg_pred = model(xb)
            loss_cls = criterion_cls(logits, yb_cls)
            loss_reg = criterion_reg(reg_pred, yb_reg)
            loss = loss_cls + loss_reg
            if training:
                loss.backward()
                optimizer.step()

            batch_count = xb.size(0)
            totals["loss"] += loss.item() * batch_count
            totals["cls"] += loss_cls.item() * batch_count
            totals["reg"] += loss_reg.item() * batch_count
            totals["count"] += batch_count

    if totals["count"] == 0:
        raise RuntimeError("The data loader produced no samples.")
    return {key: totals[key] / totals["count"] for key in ("loss", "cls", "reg")}


def evaluate_test_metrics(model, loader, device):
    model.eval()
    correct = 0
    count = 0
    abs_error = 0.0
    regression_values = 0
    with torch.no_grad():
        for xb, yb_cls, yb_reg in loader:
            xb = xb.to(device, non_blocking=True)
            yb_cls = yb_cls.to(device, non_blocking=True)
            yb_reg = yb_reg.to(device, non_blocking=True)
            logits, reg_pred = model(xb)
            correct += (logits.argmax(1) == yb_cls).sum().item()
            count += yb_cls.size(0)
            abs_error += torch.abs(reg_pred - yb_reg).sum().item()
            regression_values += yb_reg.numel()
    return correct / count, abs_error / regression_values


def main():
    args = parse_args()
    validate_args(args)
    torch.manual_seed(args.split_seed)
    paths = {key: Path(value) for key, value in build_default_paths(
        args.n_params, args.linear_density, args.model_type, args.omegas_only,
        args.output_dir,
        noise_suffix=(measurement_suffix(args) if args.noise_model == "poisson"
                      else "clean" if args.noise_model == "none" else None),
    ).items()}
    split_path = Path(args.split_path) if args.split_path else paths["split_path"]
    history_path = Path(args.history_path) if args.history_path else paths["history_path"]
    checkpoint_path = (
        Path(args.checkpoint_path) if args.checkpoint_path else paths["checkpoint_path"]
    )
    for path in (split_path, history_path, checkpoint_path, paths["processing_time_path"]):
        path.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channel_indices = (0, 1) if args.omegas_only else (0, 1, 2, 3)
    if args.split_path is not None and split_path.exists():
        train_params, val_params, test_params = load_parameter_split_file(
            split_path,
            n_params=args.n_params,
        )
    else:
        all_params = generate_honeycomb_params(
            linear_density=args.linear_density,
            n_params=args.n_params,
        ).astype(np.float32)
        train_params, val_params, test_params = load_or_create_parameter_split(
            all_params,
            split_path=split_path,
            n_params=args.n_params,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.split_seed,
        )

    stats_generator = make_generator(
        args,
        n_params=args.n_params,
        seed=args.split_seed,
    )
    x_mean, x_std = compute_normalization_stats(
        train_params,
        generator=stats_generator,
        N=args.N,
        m_bands=len(channel_indices),
        batch_size=args.stats_batch_size,
        normalization_mode=args.normalization_mode,
        add_noise=args.noise_model == "gaussian",
        sigma_omega=args.train_sigma_omega,
        sigma_intensity=args.train_sigma_intensity,
        seed=args.split_seed,
        channel_indices=channel_indices,
    )

    train_dataset = HoneycombGeneratedDataset(
        train_params,
        args=args,
        n_params=args.n_params,
        x_mean=x_mean,
        x_std=x_std,
        channel_indices=channel_indices,
        seed=args.split_seed + 1,
        shuffle=True,
        resample_each_epoch=True,
    )
    val_dataset = HoneycombGeneratedDataset(
        val_params,
        args=args,
        n_params=args.n_params,
        x_mean=x_mean,
        x_std=x_std,
        channel_indices=channel_indices,
        seed=args.split_seed + 2,
        shuffle=False,
        resample_each_epoch=False,
    )
    test_dataset = HoneycombGeneratedDataset(
        test_params,
        args=args,
        n_params=args.n_params,
        x_mean=x_mean,
        x_std=x_std,
        channel_indices=channel_indices,
        seed=args.split_seed + 3,
        shuffle=False,
        resample_each_epoch=False,
    )
    train_loader = make_loader(
        train_dataset,
        batch_size=args.batch_size,
        workers=args.train_workers,
        prefetch_factor=args.prefetch_factor,
        device=device,
    )
    val_loader = make_loader(
        val_dataset,
        batch_size=args.batch_size,
        workers=args.eval_workers,
        prefetch_factor=args.prefetch_factor,
        device=device,
    )
    test_loader = make_loader(
        test_dataset,
        batch_size=args.batch_size,
        workers=args.eval_workers,
        prefetch_factor=args.prefetch_factor,
        device=device,
    )

    model = build_model(
        args.model_type,
        num_vals_class=2,
        num_outputs_reg=args.n_params - 1,
        N=args.N,
        input_channels=len(channel_indices),
    ).to(device)
    criterion_cls = nn.CrossEntropyLoss()
    criterion_reg = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    print(
        f"Model type: {args.model_type}\n"
        f"Input channels: {'omegas only' if args.omegas_only else 'omegas and intensities'}\n"
        f"Noise model: {args.noise_model}\n"
        f"Train/val/test sizes: {len(train_params)}/{len(val_params)}/{len(test_params)}"
    )
    if args.noise_model == "poisson":
        print(f"Poisson settings: T={args.T:g}, FWHM={args.fwhm:g}, "
              f"background={args.bgrate:g}, bins={args.n_energy_bins}")

    best_val_loss = float("inf")
    history_rows = []
    total_start = perf_counter()
    for epoch in range(args.epochs):
        epoch_start = perf_counter()
        train_dataset.set_epoch(epoch)
        train_metrics = run_epoch(
            model, train_loader, criterion_cls, criterion_reg, device, optimizer
        )
        train_time = perf_counter() - epoch_start
        val_metrics = run_epoch(model, val_loader, criterion_cls, criterion_reg, device)
        epoch_time = perf_counter() - epoch_start
        history_rows.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_metrics["loss"],
                "val_loss": val_metrics["loss"],
                "train_cls_loss": train_metrics["cls"],
                "train_reg_loss": train_metrics["reg"],
                "val_cls_loss": val_metrics["cls"],
                "val_reg_loss": val_metrics["reg"],
                "train_time_seconds": train_time,
                "val_time_seconds": epoch_time - train_time,
                "epoch_time_seconds": epoch_time,
            }
        )
        pd.DataFrame(history_rows).to_csv(history_path, index=False)
        print(
            f"Epoch {epoch + 1:3d}/{args.epochs} | "
            f"Train={train_metrics['loss']:.6f} | "
            f"TrainCls={train_metrics['cls']:.6f} | "
            f"TrainReg={train_metrics['reg']:.6f} | "
            f"Val={val_metrics['loss']:.6f} | Time={epoch_time:.2f}s"
        )
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "x_mean": torch.from_numpy(x_mean),
                    "x_std": torch.from_numpy(x_std),
                    "n_params": args.n_params,
                    "linear_density": args.linear_density,
                    "model_type": args.model_type,
                    "omegas_only": args.omegas_only,
                    "input_channels": len(channel_indices),
                    "normalization_mode": args.normalization_mode,
                    "learning_rate": args.learning_rate,
                    "noise_model": args.noise_model,
                    "N": args.N, "S": args.S, "h": args.h,
                    "split_path": str(split_path.resolve()),
                    "history_path": str(history_path.resolve()),
                    "train_sigma_omega": args.train_sigma_omega,
                    "train_sigma_intensity": args.train_sigma_intensity,
                    "poisson_noise": {
                        "T": args.T,
                        "fwhm": args.fwhm,
                        "bgrate": args.bgrate,
                        "window_nsigma": args.window_nsigma,
                        "e_min": args.e_min,
                        "e_max": args.e_max,
                        "n_energy_bins": args.n_energy_bins,
                    },
                },
                checkpoint_path,
            )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    accuracy, mae = evaluate_test_metrics(model, test_loader, device)
    print(f"Test Accuracy = {accuracy:.4f}")
    print(f"Test MAE = {mae:.6f}")

    elapsed = perf_counter() - total_start
    paths["processing_time_path"].write_text(
        f"Total processing time (seconds): {elapsed:.2f}\n"
        f"Total processing time (hours): {elapsed / 3600.0:.6f}\n",
        encoding="utf-8",
    )
    print(f"Total processing time = {elapsed:.2f}s ({elapsed / 3600.0:.6f}h)")


if __name__ == "__main__":
    main()
