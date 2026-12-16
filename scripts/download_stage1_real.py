#!/usr/bin/env python3
"""Download real 3-band (g, r, i) 101x101 FITS cutouts from DESI Legacy Imaging Surveys DR10.

Combines confirmed equatorial KiDS DR4 Grade-A/B strong lenses (Grespan et al. 2025/2026)
and confident galaxy-scale lenses from the public ``lenscat`` catalog (RA in [129, 239],
DEC in [-3.4, +3.0]) with brightness- and color-matched non-lens luminous red galaxies
(SDSS DR18) from the exact same equatorial sky strip using identical DECam g/r/i
0.20"/pixel imaging. Reuses already-downloaded cutouts cleanly.
"""

from __future__ import annotations

import concurrent.futures
import io
import re
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits

CUTOUT_URL = (
    "https://www.legacysurvey.org/viewer/cutout.fits"
    "?ra={ra:.6f}&dec={dec:.6f}&size=101&layer=ls-dr10&pixscale=0.20&bands=gri"
)
TARGET_PER_CLASS = 200


def _sanitize_id(raw_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw_id)).strip("_")


def _fetch_single_cutout(item: dict) -> dict | None:
    obj_id = item["id"]
    ra = float(item["ra"])
    dec = float(item["dec"])
    label = int(item["label"])
    url = CUTOUT_URL.format(ra=ra, dec=dec)

    for _ in range(2):
        try:
            raw = subprocess.check_output(
                ["curl", "-sL", "--fail", "--max-time", "20", url],
                stderr=subprocess.DEVNULL,
            )
            with fits.open(io.BytesIO(raw), memmap=False) as hdul:
                cube = np.asarray(hdul[0].data, dtype=np.float32)
            if cube.shape != (3, 101, 101):
                continue
            valid = True
            for b in range(3):
                plane = cube[b]
                if not np.isfinite(plane).all():
                    valid = False
                    break
                if float(np.mean(plane == 0.0)) > 0.05:
                    valid = False
                    break
                if float(np.std(plane)) < 1e-6:
                    valid = False
                    break
            if not valid:
                return None
            return {"id": obj_id, "label": label, "ra": ra, "dec": dec, "cube": cube}
        except Exception:
            continue
    return None


def _save_cutout(band_dirs: dict[str, Path], rec: dict) -> None:
    obj_id = rec["id"]
    cube = rec["cube"]
    for idx, band in enumerate(("g", "r", "i")):
        hdu = fits.PrimaryHDU(data=cube[idx].astype(np.float32))
        hdu.header["OBJECT"] = obj_id
        hdu.header["BAND"] = band
        hdu.header["RA"] = rec["ra"]
        hdu.header["DEC"] = rec["dec"]
        hdu.header["ISLENS"] = rec["label"]
        hdu.writeto(band_dirs[band] / f"{obj_id}.fits", overwrite=True)


def main() -> None:
    out_dir = Path("data/bologna_kids")
    band_dirs = {b: out_dir / f"{b}_band" for b in ("g", "r", "i")}
    for d in band_dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    cat_path = out_dir / "catalog.csv"
    existing_rows: list[dict[str, object]] = []
    if cat_path.exists():
        ex_df = pd.read_csv(cat_path)
        for _, row in ex_df.iterrows():
            oid = str(row["ID"])
            if all((band_dirs[b] / f"{oid}.fits").exists() for b in ("g", "r", "i")):
                existing_rows.append(
                    {
                        "ID": oid,
                        "is_lens": int(row["is_lens"]),
                        "RA": float(row["RA"]),
                        "DEC": float(row["DEC"]),
                    }
                )

    existing_lenses = [r for r in existing_rows if int(r["is_lens"]) == 1]
    existing_non = [r for r in existing_rows if int(r["is_lens"]) == 0]
    existing_ids = {str(r["ID"]) for r in existing_rows}
    print(f"Existing valid cutouts: {len(existing_lenses)} lenses, {len(existing_non)} non-lenses")

    # Build lens candidate pool from lenscat (confident galaxy-scale lenses in exact equatorial strip)
    lenscat = pd.read_csv("/tmp/stage1_raw/lenscat.csv")
    lc_eq = lenscat[
        (lenscat["type"].astype(str).str.lower() == "galaxy")
        & (lenscat["grading"].astype(str).str.lower() == "confident")
        & (lenscat["RA [deg]"] >= 129.0)
        & (lenscat["RA [deg]"] <= 239.0)
        & (lenscat["DEC [deg]"] >= -3.4)
        & (lenscat["DEC [deg]"] <= 3.0)
    ].sample(frac=1.0, random_state=42).reset_index(drop=True)

    need_lenses = max(0, TARGET_PER_CLASS - len(existing_lenses))
    if need_lenses > 0:
        lens_ra = np.array([float(r["RA"]) for r in existing_lenses], dtype=np.float64)
        lens_dec = np.array([float(r["DEC"]) for r in existing_lenses], dtype=np.float64)
        cand_items: list[dict] = []
        for idx, row in lc_eq.iterrows():
            ra, dec = float(row["RA [deg]"]), float(row["DEC [deg]"])
            if len(lens_ra) > 0 and float(np.min(np.hypot(lens_ra - ra, lens_dec - dec))) < 0.005:
                continue
            oid = f"LC_{_sanitize_id(row['name'])}_{idx}"
            if oid in existing_ids:
                continue
            cand_items.append({"id": oid, "ra": ra, "dec": dec, "label": 1})
            lens_ra = np.append(lens_ra, ra)
            lens_dec = np.append(lens_dec, dec)
            if len(cand_items) >= need_lenses * 3:
                break

        print(f"Downloading {need_lenses} additional confident equatorial lenses from lenscat pool ({len(cand_items)} tried)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_fetch_single_cutout, cand_items):
                if res is not None:
                    _save_cutout(band_dirs, res)
                    existing_lenses.append(
                        {"ID": res["id"], "is_lens": 1, "RA": res["ra"], "DEC": res["dec"]}
                    )
                    existing_ids.add(res["id"])
                    if len(existing_lenses) >= TARGET_PER_CLASS:
                        break
        print(f"Total valid lenses now: {len(existing_lenses)}")

    # Build non-lens LRG pool from SDSS DR18 in exact same strip
    non_df = pd.read_csv("/tmp/stage1_raw/non_lens_eq.csv", comment="#")
    all_lens_ra = np.concatenate(
        [
            lenscat["RA [deg]"].to_numpy(dtype=np.float64),
            np.array([float(r["RA"]) for r in existing_lenses], dtype=np.float64),
        ]
    )
    all_lens_dec = np.concatenate(
        [
            lenscat["DEC [deg]"].to_numpy(dtype=np.float64),
            np.array([float(r["DEC"]) for r in existing_lenses], dtype=np.float64),
        ]
    )

    target_non = min(TARGET_PER_CLASS, len(existing_lenses))
    need_non = max(0, target_non - len(existing_non))
    if need_non > 0:
        non_items: list[dict] = []
        for _, row in non_df.sample(frac=1.0, random_state=123).iterrows():
            oid = f"GAL_{row['objid']}"
            if oid in existing_ids:
                continue
            ra, dec = float(row["ra"]), float(row["dec"])
            if float(np.min(np.hypot(all_lens_ra - ra, all_lens_dec - dec))) < 0.01:
                continue
            non_items.append({"id": oid, "ra": ra, "dec": dec, "label": 0})
            if len(non_items) >= need_non * 2 + 40:
                break

        print(f"Downloading {need_non} additional matched equatorial non-lens LRGs...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
            for res in ex.map(_fetch_single_cutout, non_items):
                if res is not None:
                    _save_cutout(band_dirs, res)
                    existing_non.append(
                        {"ID": res["id"], "is_lens": 0, "RA": res["ra"], "DEC": res["dec"]}
                    )
                    existing_ids.add(res["id"])
                    if len(existing_non) >= target_non:
                        break
        print(f"Total valid non-lenses now: {len(existing_non)}")

    n_each = min(len(existing_lenses), len(existing_non), TARGET_PER_CLASS)
    final_rows = existing_lenses[:n_each] + existing_non[:n_each]
    pd.DataFrame(final_rows).to_csv(cat_path, index=False)
    print(f"FINAL Stage 1 real dataset: {len(final_rows)} cutouts ({n_each} lenses / {n_each} non-lenses) -> {out_dir}")


if __name__ == "__main__":
    main()
