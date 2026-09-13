import argparse
import math
import os
import time

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_MEASUREMENT_ARGUMENTS = {
    "T": 1000.0,
    "fwhm": 1.5,
    "bgrate": 1.0,
    "window_nsigma": 3.0,
    "e_min": 0.0,
    "e_max": 50.0,
    "n_energy_bins": 126,
}


def add_measurement_arguments(parser, use_defaults=True):
    defaults = DEFAULT_MEASUREMENT_ARGUMENTS if use_defaults else {
        name: None for name in DEFAULT_MEASUREMENT_ARGUMENTS
    }
    group = parser.add_argument_group("Poisson measurement model")
    group.add_argument("--T", type=float, default=defaults["T"], help="Positive counting time.")
    group.add_argument("--fwhm", type=float, default=defaults["fwhm"])
    group.add_argument("--bgrate", type=float, default=defaults["bgrate"])
    group.add_argument("--window-nsigma", type=float, default=defaults["window_nsigma"])
    group.add_argument("--e-min", type=float, default=defaults["e_min"])
    group.add_argument("--e-max", type=float, default=defaults["e_max"])
    group.add_argument("--n-energy-bins", type=int, default=defaults["n_energy_bins"])


def measurement_kwargs(args, enabled=True):
    if not enabled:
        return {"T": np.inf}
    if enabled:
        if not np.isfinite(args.T) or args.T <= 0:
            raise ValueError("--T must be finite and positive.")
        for name in ("fwhm", "window_nsigma"):
            if not np.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
                raise ValueError(f"{name} must be finite and positive.")
        if not np.isfinite(args.bgrate) or args.bgrate < 0:
            raise ValueError("--bgrate must be finite and nonnegative.")
        if (args.n_energy_bins < 2 or not np.isfinite(args.e_min)
                or not np.isfinite(args.e_max) or args.e_max <= args.e_min):
            raise ValueError("The energy grid needs at least two bins and finite increasing bounds.")
    return dict(T=args.T if enabled else np.inf, fwhm=args.fwhm,
                bgrate=args.bgrate, window_nsigma=args.window_nsigma,
                energies=np.linspace(args.e_min, args.e_max, args.n_energy_bins, dtype=np.float32))


def _sigma_from_fwhm(fwhm):
    return fwhm / (2.0 * np.sqrt(2.0 * np.log(2.0)))


# Default energy grid: 0 to 50 with spacing 0.4.
DEFAULT_ENERGIES = np.linspace(0.0, 50.0, 126, dtype=np.float32)


def _add_measurement_noise(
    w1,
    w2,
    I1,
    I2,
    *,
    T,
    fwhm,
    bgrate,
    window_nsigma,
    energies,
    rng,
    row_chunk=200_000,
):
    """
    Vectorized equivalent of gaussian_broadened_spectrum -> sample_poisson_spectrum
    -> estimate_branches (Gaussian broadening followed by count sampling and branch recovery),
    applied independently to each (w1, w2, I1, I2) quadruple. Inputs may have any
    shape; outputs match that shape. `w1`/`w2` double as the branch-center priors
    used to window and recover the noisy estimate, exactly as in that Julia
    pipeline. `energies` is the shared, uniform discretization grid the
    intensities are broadened/sampled onto. Processed in row chunks to bound
    peak memory, since the energy grid adds a dimension to every intermediate
    array.
    """
    shape = w1.shape
    w1f = w1.reshape(-1).astype(np.float32, copy=False)
    w2f = w2.reshape(-1).astype(np.float32, copy=False)
    I1f = I1.reshape(-1).astype(np.float32, copy=False)
    I2f = I2.reshape(-1).astype(np.float32, copy=False)
    n = w1f.shape[0]

    sigma = np.float32(_sigma_from_fwhm(fwhm))
    e_row = energies[None, :]
    dE = energies[1] - energies[0]

    lam_bg = np.float32(bgrate * T)
    coverage = np.float32(math.erf(window_nsigma / math.sqrt(2.0)))
    norm = np.float32(1.0 / (sigma * math.sqrt(2.0 * math.pi)))
    window = np.float32(window_nsigma) * sigma

    w1_out = np.empty(n, dtype=np.float32)
    w2_out = np.empty(n, dtype=np.float32)
    I1_out = np.empty(n, dtype=np.float32)
    I2_out = np.empty(n, dtype=np.float32)

    for start in range(0, n, row_chunk):
        stop = min(start + row_chunk, n)
        m = stop - start
        w1c = w1f[start:stop, None]
        w2c = w2f[start:stop, None]
        I1c = I1f[start:stop, None]
        I2c = I2f[start:stop, None]

        d1 = (e_row - w1c) / sigma
        d2 = (e_row - w2c) / sigma
        spectrum = I1c * norm * np.exp(np.float32(-0.5) * d1 * d1)
        spectrum += I2c * norm * np.exp(np.float32(-0.5) * d2 * d2)

        counts = rng.poisson(spectrum * T).astype(np.float32)
        if lam_bg > 0:
            counts += rng.poisson(lam_bg, size=counts.shape)
        counts -= lam_bg

        ad1 = np.abs(e_row - w1c)
        ad2 = np.abs(e_row - w2c)
        win1 = (ad1 <= ad2) & (ad1 <= window)
        win2 = (ad1 > ad2) & (ad2 <= window)

        ce = counts * e_row
        den1 = np.sum(counts, axis=1, where=win1)
        num1 = np.sum(ce, axis=1, where=win1)
        den2 = np.sum(counts, axis=1, where=win2)
        num2 = np.sum(ce, axis=1, where=win2)

        good1 = den1 > 0
        good2 = den2 > 0

        w1_out[start:stop] = np.where(
            good1,
            np.divide(num1, den1, out=np.zeros(m, dtype=np.float32), where=good1),
            w1f[start:stop] + sigma * rng.standard_normal(m).astype(np.float32),
        )
        w2_out[start:stop] = np.where(
            good2,
            np.divide(num2, den2, out=np.zeros(m, dtype=np.float32), where=good2),
            w2f[start:stop] + sigma * rng.standard_normal(m).astype(np.float32),
        )
        I1_out[start:stop] = np.where(good1, den1 * dE / T / coverage, 0.0)
        I2_out[start:stop] = np.where(good2, den2 * dE / T / coverage, 0.0)

    return (
        w1_out.reshape(shape),
        w2_out.reshape(shape),
        I1_out.reshape(shape),
        I2_out.reshape(shape),
    )


class HoneycombSpectraGenerator:
    """
    Vectorized honeycomb-lattice spectrum generator.

    Parameters are expected in rows of the form:
    [J1, J2, ..., J{n_params}]
    """

    BONDS = [
        [(0, 0), (0, 1), (-1, 0)],
        [(-1, -1), (-1, 0), (0, -1)],
        [(1, 1), (-1, 1), (-1, -1)],
        [(1, 2), (1, 0), (0, 2), (0, -1), (-2, 0), (-2, -1)],
        [(-2, -1), (-1, -2), (-1, 1)],
        [(-2, -2), (-2, 0), (0, -2)],
        [(2, 2), (2, 1), (-1, 2), (-1, -2), (-2, 1), (-2, -2)],
        [(1, 3), (1, -1), (-3, -1)],
    ]

    TYPES = np.asarray(
        [1, 0, 1, 1, 0, 0, 1, 1],
        dtype=np.int64,
    )

    def __init__(
        self,
        qs,
        N,
        n_params,
        S=0.5,
        h=30.0,
        T=np.inf,
        fwhm=1.5,
        bgrate=1.0,
        window_nsigma=3,
        energies=None,
    ):
        if not 2 <= n_params <= 8:
            raise ValueError(
                "n_params must be between 2 and 8."
            )

        self.qs = np.asarray(
            qs,
            dtype=np.float64,
        )
        self.N = N
        self.n_params = n_params
        self.S = float(S)
        self.h = float(h)
        self.T = float(T)
        self.fwhm = float(fwhm)
        self.bgrate = float(bgrate)
        self.window_nsigma = float(window_nsigma)
        self.energies = (
            DEFAULT_ENERGIES
            if energies is None
            else np.asarray(energies, dtype=np.float32)
        )
        self._rng = np.random.default_rng()

        self.z = np.asarray(
            [
                len(bonds)
                for bonds in self.BONDS[:n_params]
            ],
            dtype=np.float64,
        )
        self.types = self.TYPES[:n_params]
        self.aa_mask = self.types == 0
        self.ab_mask = self.types == 1

        self.structure_factors = np.asarray(
            [
                self._compute_structure_factor(bonds)
                for bonds in self.BONDS[:n_params]
            ],
            dtype=np.complex128,
        )

        r_A = np.array(
            [1.0 / 3.0, 2.0 / 3.0],
            dtype=np.float64,
        )
        r_B = np.array(
            [2.0 / 3.0, 1.0 / 3.0],
            dtype=np.float64,
        )
        d = r_B - r_A
        self.qd = 2.0 * np.pi * (self.qs @ d)

    def _compute_structure_factor(self, bonds):
        disp = np.asarray(
            bonds,
            dtype=np.float64,
        )
        phase = 2.0 * np.pi * (disp @ self.qs.T)
        return np.exp(1j * phase).sum(axis=0)

    def generate_batch(self, params_batch):
        params_batch = np.asarray(
            params_batch,
            dtype=np.float64,
        )

        aa_params = params_batch[:, self.aa_mask]
        ab_params = params_batch[:, self.ab_mask]

        JAA0_list = aa_params @ self.z[self.aa_mask]
        JAB0 = ab_params @ self.z[self.ab_mask]

        JAAq = aa_params @ self.structure_factors[self.aa_mask]
        JABq = ab_params @ self.structure_factors[self.ab_mask]

        A = (
            self.h
            - self.S * (
                2.0 * JAA0_list[:, None]
                + JAB0[:, None]
            )
            + 2.0 * self.S * np.real(JAAq)
        )
        abs_B = np.abs(self.S * JABq)

        omega_plus = A + abs_B
        omega_minus = A - abs_B

        phi = np.angle(JABq)
        cos_term = np.cos(
            self.qd[None, :] + phi
        )

        intensity_plus = self.S * (
            1.0 + cos_term
        )
        intensity_minus = self.S * (
            1.0 - cos_term
        )

        if np.isfinite(self.T):
            omega_plus, omega_minus, intensity_plus, intensity_minus = (
                _add_measurement_noise(
                    omega_plus,
                    omega_minus,
                    intensity_plus,
                    intensity_minus,
                    T=self.T,
                    fwhm=self.fwhm,
                    bgrate=self.bgrate,
                    window_nsigma=self.window_nsigma,
                    energies=self.energies,
                    rng=self._rng,
                )
            )

        x = np.stack(
            [
                omega_plus,
                omega_minus,
                intensity_plus,
                intensity_minus,
            ],
            axis=1,
        ).reshape(
            -1,
            4,
            self.N,
            self.N,
        ).astype(np.float32, copy=False)

        y_cls = (
            params_batch[:, 0] > 0
        ).astype(np.int64, copy=False)

        y_reg = params_batch[:, 1:].astype(
            np.float32,
            copy=False,
        )

        return x, y_cls, y_reg

    def generate_flat_features(self, params_batch):
        x, _, _ = self.generate_batch(params_batch)
        return x.reshape(len(x), -1)


class HoneycombLattice:
    """
    Compatibility wrapper for single-parameter-row calculations.
    """

    def __init__(self, Js):
        Js = dict(Js)
        sorted_keys = sorted(
            Js,
            key=lambda name: int(name[1:]),
        )
        self.param_row = np.asarray(
            [Js[name] for name in sorted_keys],
            dtype=np.float64,
        )
        self.n_params = len(self.param_row)

    def omegas(self, qs, S=0.5, h=0.0):
        nq = len(qs)
        N = int(round(np.sqrt(nq)))

        if N * N != nq:
            raise ValueError(
                "qs must contain N*N points for reshaping."
            )

        generator = HoneycombSpectraGenerator(
            qs=qs,
            N=N,
            n_params=self.n_params,
            S=S,
            h=h,
        )
        x, _, _ = generator.generate_batch(
            self.param_row[None, :]
        )
        flat = x[0].reshape(4, -1)
        return np.stack(
            [flat[1], flat[0]],
            axis=0,
        )

    def omegas_intensities(self, qs, S=0.5, h=0.0):
        nq = len(qs)
        N = int(round(np.sqrt(nq)))

        if N * N != nq:
            raise ValueError(
                "qs must contain N*N points for reshaping."
            )

        generator = HoneycombSpectraGenerator(
            qs=qs,
            N=N,
            n_params=self.n_params,
            S=S,
            h=h,
        )
        x, _, _ = generator.generate_batch(
            self.param_row[None, :]
        )
        flat = x[0].reshape(4, -1)
        energies = np.stack(
            [flat[0], flat[1]],
            axis=0,
        )
        intensities = np.stack(
            [flat[2], flat[3]],
            axis=0,
        )
        return energies, intensities


def make_bz_parallelogram_qs(N, return_mask=False):
    v1 = np.array([1.0 / 3.0, 1.0 / 3.0])
    v2 = np.array([2.0 / 3.0, -1.0 / 3.0])

    s_vals = np.linspace(0.0, 1.0, N, endpoint=True)
    t_vals = np.linspace(0.0, 1.0, N, endpoint=True)
    ss, tt = np.meshgrid(
        s_vals,
        t_vals,
        indexing="ij",
    )

    qs = (
        ss.ravel()[:, None] * v1
        + tt.ravel()[:, None] * v2
    )

    if not return_mask:
        return qs

    s = ss.ravel()
    t = tt.ravel()
    mask_lower = (s + t) <= 1.0
    mask_upper = (s + t) >= 1.0
    return qs, mask_lower, mask_upper


def generate_honeycomb_params(
    linear_density=20,
    n_params=8,
):
    """
    Generate J1..J{n_params} on a uniform grid.

    J1 is fixed to +/-1.
    J2..J{n_params} are sampled uniformly on [-1.2, 1.2].
    """

    if not 2 <= n_params <= 8:
        raise ValueError(
            "n_params must be between 2 and 8."
        )

    grid_1d = np.linspace(
        -1.2,
        1.2,
        linear_density,
    )

    grids = np.meshgrid(
        *[grid_1d] * (n_params - 1),
        indexing="ij",
    )
    J_rest = np.column_stack(
        [grid.ravel() for grid in grids]
    )

    n_rows = len(J_rest)
    J1_pos = np.ones((n_rows, 1))
    J1_neg = -np.ones((n_rows, 1))

    Js_array = np.vstack(
        [
            np.hstack([J1_pos, J_rest]),
            np.hstack([J1_neg, J_rest]),
        ]
    )

    return Js_array.astype(np.float32)


def build_feature_columns(N):
    n_q = N * N
    return (
        [f"omega_plus_{i + 1}" for i in range(n_q)]
        + [f"omega_minus_{i + 1}" for i in range(n_q)]
        + [f"intensity_plus_{i + 1}" for i in range(n_q)]
        + [f"intensity_minus_{i + 1}" for i in range(n_q)]
    )


def build_parameter_columns(n_params):
    return [
        f"J{i}"
        for i in range(1, n_params + 1)
    ]


def generate_dataset_dataframe(
    Js_array,
    n_params,
    N=16,
    S=0.5,
    h=30.0,
    batch_size=4096,
    *,
    T=np.inf,
    fwhm=1.5,
    bgrate=1.0,
    window_nsigma=3,
    energies=None,
    seed=None,
):
    qs = make_bz_parallelogram_qs(N)
    generator = HoneycombSpectraGenerator(
        qs=qs,
        N=N,
        n_params=n_params,
        S=S,
        h=h,
        T=T,
        fwhm=fwhm,
        bgrate=bgrate,
        window_nsigma=window_nsigma,
        energies=energies,
    )
    if seed is not None:
        generator._rng = np.random.default_rng(seed)

    feature_columns = build_feature_columns(N)
    parameter_columns = build_parameter_columns(n_params)
    blocks = []

    for start in range(0, len(Js_array), batch_size):
        stop = min(start + batch_size, len(Js_array))
        params_batch = Js_array[start:stop]
        x_flat = generator.generate_flat_features(
            params_batch
        )
        block = np.concatenate(
            [x_flat, params_batch],
            axis=1,
        )
        blocks.append(block)

    data = np.vstack(blocks)
    columns = feature_columns + parameter_columns
    return pd.DataFrame(data, columns=columns)


def _write_chunk(args):
    (
        chunk_id,
        params_chunk,
        n_params,
        N,
        S,
        h,
        T,
        fwhm,
        bgrate,
        window_nsigma,
        energies,
        seed,
        out_dir,
        batch_size,
    ) = args

    df = generate_dataset_dataframe(
        params_chunk,
        n_params=n_params,
        N=N,
        S=S,
        h=h,
        T=T,
        fwhm=fwhm,
        bgrate=bgrate,
        window_nsigma=window_nsigma,
        energies=energies,
        seed=seed,
        batch_size=batch_size,
    )

    out_path = Path(out_dir) / f"part_{chunk_id:05d}.csv"
    df.to_csv(out_path, index=False)
    return len(df)


def generate_data_2d_parallel(
    linear_density=20,
    n_params=8,
    N=16,
    S=0.5,
    h=30.0,
    out_dir="spectra_csv",
    chunk_size=500,
    generation_batch_size=4096,
    n_workers=None,
    *,
    T=np.inf,
    fwhm=1.5,
    bgrate=1.0,
    window_nsigma=3,
    energies=None,
    seed=42,
):
    out_dir = Path(out_dir)
    out_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    Js_array = generate_honeycomb_params(
        linear_density=linear_density,
        n_params=n_params,
    )

    if n_workers is None:
        n_workers = max(1, os.cpu_count() - 1)
    if seed is not None and seed < 0:
        raise ValueError("seed must be nonnegative or None.")

    tasks = []
    for start in range(0, len(Js_array), chunk_size):
        stop = min(start + chunk_size, len(Js_array))
        tasks.append(
            (
                start // chunk_size,
                Js_array[start:stop],
                n_params,
                N,
                S,
                h,
                T,
                fwhm,
                bgrate,
                window_nsigma,
                energies,
                None if seed is None else seed + start // chunk_size,
                out_dir,
                generation_batch_size,
            )
        )

    total = 0
    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        for count in executor.map(_write_chunk, tasks):
            total += count
            print(f"processed {total:,} samples")

    print(f"Done. Generated {total:,} samples in {out_dir}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--linear-density",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--n-params",
        type=int,
        default=8,
    )
    parser.add_argument(
        "--N",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--S",
        type=float,
        default=0.5,
    )
    parser.add_argument(
        "--h",
        type=float,
        default=30.0,
    )
    parser.add_argument("--noise-model", choices=("none", "poisson"), default="none")
    add_measurement_arguments(parser)
    parser.add_argument(
        "--out-dir",
        type=str,
        default="spectra_csv",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100000,
    )
    parser.add_argument(
        "--generation-batch-size",
        type=int,
        default=4096,
    )
    parser.add_argument(
        "--n-workers",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Base random seed for Poisson sampling; clean exports are deterministic.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    start = time.perf_counter()

    generate_data_2d_parallel(
        linear_density=args.linear_density,
        n_params=args.n_params,
        N=args.N,
        S=args.S,
        h=args.h,
        **measurement_kwargs(args, args.noise_model == "poisson"),
        out_dir=args.out_dir,
        chunk_size=args.chunk_size,
        generation_batch_size=args.generation_batch_size,
        n_workers=args.n_workers,
        seed=args.seed,
    )

    elapsed = time.perf_counter() - start
    print(f"Total time: {elapsed:.2f} seconds")
