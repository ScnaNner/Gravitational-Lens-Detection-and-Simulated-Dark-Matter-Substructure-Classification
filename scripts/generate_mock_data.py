#!/usr/bin/env python3
"""Generate mock Bologna FITS and DeepLense .npy datasets for smoke tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config, resolve_path
from src.utils.seed import seed_everything


def _make_coordinate_grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    return np.meshgrid(coords, coords)


def _generate_bologna_cutout(
    rng: np.random.Generator,
    is_lens: int,
    size: int = 101,
) -> dict[str, np.ndarray]:
    xx, yy = _make_coordinate_grid(size)
    dx = rng.uniform(-0.06, 0.06)
    dy = rng.uniform(-0.06, 0.06)
    theta = rng.uniform(0.0, np.pi)
    q = rng.uniform(0.65, 1.0)

    xr = (xx - dx) * np.cos(theta) + (yy - dy) * np.sin(theta)
    yr = -(xx - dx) * np.sin(theta) + (yy - dy) * np.cos(theta)
    r_ell = np.sqrt(xr**2 + (yr / q) ** 2)
    r_circ = np.sqrt((xx - dx) ** 2 + (yy - dy) ** 2)
    phi = np.arctan2(yy - dy, xx - dx)

    # central red galaxy
    core_sigma = rng.uniform(0.11, 0.18)
    core_amp = rng.uniform(12.0, 24.0)
    central_galaxy = core_amp * np.exp(-0.5 * (r_ell / core_sigma) ** 2)

    band_scales = {"g": 0.45, "r": 0.90, "i": 1.25}
    arc_scales = {"g": 1.35, "r": 0.95, "i": 0.55}  # bluer lensed source

    lens_signal = np.zeros((size, size), dtype=np.float32)
    if is_lens == 1:
        einstein_r = rng.uniform(0.28, 0.46)
        ring_width = rng.uniform(0.035, 0.065)
        ring_amp = rng.uniform(6.0, 14.0)
        arc_phase = rng.uniform(0.0, 2.0 * np.pi)
        azimuthal = 0.55 + 0.45 * np.cos(2.0 * (phi - arc_phase))
        ring_radial = np.exp(-0.5 * ((r_circ - einstein_r) / ring_width) ** 2)
        lens_signal = (ring_amp * ring_radial * azimuthal).astype(np.float32)
    else:
        # occasional off-center neighbor
        if rng.random() < 0.35:
            cx = rng.uniform(-0.55, 0.55)
            cy = rng.uniform(-0.55, 0.55)
            if np.hypot(cx, cy) > 0.30:
                comp_r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                lens_signal = (
                    rng.uniform(2.0, 5.0) * np.exp(-0.5 * (comp_r / rng.uniform(0.07, 0.12)) ** 2)
                ).astype(np.float32)

    bands: dict[str, np.ndarray] = {}
    for band in ("g", "r", "i"):
        sky_sigma = rng.uniform(0.08, 0.18)
        sky_bg = rng.normal(loc=0.0, scale=sky_sigma, size=(size, size)).astype(np.float32)
        if is_lens == 1:
            flux = band_scales[band] * central_galaxy + arc_scales[band] * lens_signal + sky_bg
        else:
            flux = band_scales[band] * (central_galaxy + lens_signal) + sky_bg
        bands[band] = flux.astype(np.float32)

    return bands


def generate_mock_bologna(
    out_dir: Path,
    num_samples: int = 120,
    image_size: int = 101,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    band_dirs = {b: out_dir / f"{b}_band" for b in ("g", "r", "i")}
    for bdir in band_dirs.values():
        bdir.mkdir(parents=True, exist_ok=True)

    half = num_samples // 2
    labels = np.array([0] * half + [1] * (num_samples - half), dtype=np.int64)
    rng.shuffle(labels)

    records: list[dict[str, object]] = []
    for idx, is_lens in enumerate(labels):
        obj_id = f"KIDS_MOCK_{idx:04d}"
        bands = _generate_bologna_cutout(rng, int(is_lens), size=image_size)
        for band, arr in bands.items():
            hdu = fits.PrimaryHDU(data=arr.astype(np.float32))
            hdu.header["OBJECT"] = obj_id
            hdu.header["BAND"] = band
            hdu.header["ISLENS"] = int(is_lens)
            hdu.writeto(band_dirs[band] / f"{obj_id}.fits", overwrite=True)
        records.append({"ID": obj_id, "is_lens": int(is_lens)})

    catalog_path = out_dir / "catalog.csv"
    pd.DataFrame(records).to_csv(catalog_path, index=False)
    return catalog_path


def _generate_deeplense_cutout(
    rng: np.random.Generator,
    class_name: str,
    size: int = 64,
) -> np.ndarray:
    xx, yy = _make_coordinate_grid(size)
    dx = rng.uniform(-0.05, 0.05)
    dy = rng.uniform(-0.05, 0.05)
    r = np.sqrt((xx - dx) ** 2 + (yy - dy) ** 2)
    phi = np.arctan2(yy - dy, xx - dx)

    einstein_r = rng.uniform(0.38, 0.56)
    ring_width = rng.uniform(0.06, 0.095)
    phase = rng.uniform(0.0, 2.0 * np.pi)

    base_ring = np.exp(-0.5 * ((r - einstein_r) / ring_width) ** 2) * (
        0.75 + 0.25 * np.cos(2.0 * (phi - phase))
    )

    if class_name == "no_sub":
        img = base_ring
    elif class_name == "subhalo":
        perturbation = np.zeros_like(base_ring)
        n_clumps = int(rng.integers(3, 6))
        for _ in range(n_clumps):
            angle = rng.uniform(0.0, 2.0 * np.pi)
            rad = einstein_r + rng.uniform(-0.08, 0.08)
            cx = dx + rad * np.cos(angle)
            cy = dy + rad * np.sin(angle)
            clump_r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
            clump_sigma = rng.uniform(0.04, 0.075)
            clump_amp = rng.uniform(0.55, 0.95)
            perturbation += clump_amp * np.exp(-0.5 * (clump_r / clump_sigma) ** 2)
        img = base_ring + perturbation
    elif class_name == "vortex":
        spiral_k = rng.uniform(5.0, 8.0)
        spiral_m = rng.choice([2.0, 3.0])
        spiral_mod = 0.5 + 0.5 * np.cos(spiral_m * (phi - phase) + spiral_k * r)
        vortex_shell = np.exp(-0.5 * ((r - einstein_r * 0.72) / 0.24) ** 2)
        core_dip = 1.0 - 0.65 * np.exp(-0.5 * (r / 0.14) ** 2)
        img = (0.65 * base_ring + 0.75 * vortex_shell * spiral_mod) * core_dip
    else:
        raise ValueError(f"Unknown DeepLense class: {class_name}")

    noise = rng.normal(loc=0.0, scale=0.035, size=(size, size))
    img = np.clip(img + noise, 0.0, None).astype(np.float32)
    return img


def generate_mock_deeplense(
    out_dir: Path,
    samples_per_class: int = 60,
    image_size: int = 64,
    seed: int = 42,
) -> Path:
    rng = np.random.default_rng(seed + 1000)
    classes = ("no_sub", "subhalo", "vortex")
    out_dir.mkdir(parents=True, exist_ok=True)

    for cls in classes:
        cls_dir = out_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(samples_per_class):
            arr = _generate_deeplense_cutout(rng, cls, size=image_size)
            np.save(cls_dir / f"{cls}_{idx:04d}.npy", arr)

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic mock FITS and .npy datasets.")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to YAML config.")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    seed_everything(seed)

    bologna_dir = resolve_path(cfg["paths"]["bologna_mock"])
    deeplense_dir = resolve_path(cfg["paths"]["deeplense_mock"])
    mock_cfg = cfg["mock_data"]

    catalog_path = generate_mock_bologna(
        out_dir=bologna_dir,
        num_samples=int(mock_cfg["bologna_samples"]),
        image_size=int(mock_cfg["bologna_image_size"]),
        seed=seed,
    )
    dl_path = generate_mock_deeplense(
        out_dir=deeplense_dir,
        samples_per_class=int(mock_cfg["deeplense_samples_per_class"]),
        image_size=int(mock_cfg["deeplense_image_size"]),
        seed=seed,
    )

    print(f"[Mock Bologna] Generated {mock_cfg['bologna_samples']} 3-band FITS cutouts at {bologna_dir}")
    print(f"[Mock Bologna] Catalog written to {catalog_path}")
    print(
        f"[Mock DeepLense] Generated {3 * int(mock_cfg['deeplense_samples_per_class'])} "
        f".npy cutouts across no_sub/subhalo/vortex at {dl_path}"
    )


if __name__ == "__main__":
    main()
