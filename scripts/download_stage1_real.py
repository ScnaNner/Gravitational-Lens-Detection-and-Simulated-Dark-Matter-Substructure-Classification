#!/usr/bin/env python3
"""Download 600 balanced real 3-band (g, r, i) 101x101 FITS cutouts from DESI Legacy Surveys DR10.

Combines confirmed galaxy-scale strong gravitational lenses from KiDS DR4 (Grespan et al.
2025/2026) and the public ``lenscat`` catalog (DEC in [-10, +32]) with sky-region-,
brightness-, and color-matched non-lens luminous red galaxies from SDSS DR18 using
identical DECam DR10 g/r/i 0.20"/pixel imaging. Strictly enforces unique IDs and >36"
angular separation between non-lenses and all known lenscat objects.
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
TARGET_PER_CLASS = 300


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

    # Scan existing valid 3-band FITS cutouts on disk (avoiding any duplicates)
    g_stems = sorted(p.stem for p in band_dirs["g"].glob("*.fits"))
    valid_stems = [
        s for s in g_stems if (band_dirs["r"] / f"{s}.fits").exists() and (band_dirs["i"] / f"{s}.fits").exists()
    ]
    existing_lenses: list[dict[str, object]] = []
    existing_non: list[dict[str, object]] = []
    existing_ids: set[str] = set()

    for s in valid_stems:
        with fits.open(band_dirs["g"] / f"{s}.fits", memmap=False) as hdul:
            hdr = hdul[0].header
            is_lens = int(hdr.get("ISLENS", 0 if s.startswith("GAL_") else 1))
            ra = float(hdr.get("RA", -999.0))
            dec = float(hdr.get("DEC", -999.0))
        rec = {"ID": s, "is_lens": is_lens, "RA": ra, "DEC": dec}
        existing_ids.add(s)
        if is_lens == 1:
            existing_lenses.append(rec)
        else:
            existing_non.append(rec)

    print(f"Existing valid unique cutouts on disk: {len(existing_lenses)} lenses, {len(existing_non)} non-lenses")

    lenscat = pd.read_csv("/tmp/stage1_raw/lenscat.csv")
    lc_pool = lenscat[
        (lenscat["type"].astype(str).str.lower() == "galaxy")
        & (lenscat["grading"].astype(str).str.lower() == "confident")
        & (lenscat["DEC [deg]"] >= -10.0)
        & (lenscat["DEC [deg]"] <= 32.0)
        & (
            ((lenscat["RA [deg]"] >= 110.0) & (lenscat["RA [deg]"] <= 260.0))
            | (lenscat["RA [deg]"] <= 60.0)
            | (lenscat["RA [deg]"] >= 300.0)
        )
    ].sample(frac=1.0, random_state=42).reset_index(drop=True)

    need_lenses = max(0, TARGET_PER_CLASS - len(existing_lenses))
    if need_lenses > 0:
        lens_ra = np.array([float(r["RA"]) for r in existing_lenses if float(r["RA"]) > -900], dtype=np.float64)
        lens_dec = np.array([float(r["DEC"]) for r in existing_lenses if float(r["DEC"]) > -900], dtype=np.float64)
        cand_items: list[dict] = []
        for idx, row in lc_pool.iterrows():
            ra, dec = float(row["RA [deg]"]), float(row["DEC [deg]"])
            if len(lens_ra) > 0 and float(np.min(np.hypot(lens_ra - ra, lens_dec - dec))) < 0.005:
                continue
            oid = f"LC2_{_sanitize_id(row['name'])}_{idx}"
            if oid in existing_ids:
                continue
            cand_items.append({"id": oid, "ra": ra, "dec": dec, "label": 1})
            lens_ra = np.append(lens_ra, ra)
            lens_dec = np.append(lens_dec, dec)
            if len(cand_items) >= need_lenses * 4:
                break

        print(f"Downloading {need_lenses} additional confident lenses from lenscat ({len(cand_items)} candidates)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(_fetch_single_cutout, cand_items):
                if res is not None:
                    _save_cutout(band_dirs, res)
                    existing_lenses.append(
                        {"ID": res["id"], "is_lens": 1, "RA": res["ra"], "DEC": res["dec"]}
                    )
                    existing_ids.add(res["id"])
                    if len(existing_lenses) >= TARGET_PER_CLASS:
                        break
        print(f"Total valid unique lenses now: {len(existing_lenses)}")

    # Combine all locally cached SDSS DR18 matched non-lens galaxy pools
    non_frames = []
    for p in (
        "/tmp/stage1_raw/non_lens_eq.csv",
        "/tmp/stage1_raw/non_lens_galaxies.csv",
        "/tmp/stage1_raw/non_lens_ngc.csv",
        "/tmp/stage1_raw/non_lens_sgc.csv",
    ):
        path_obj = Path(p)
        if path_obj.exists() and path_obj.stat().st_size > 100:
            df_part = pd.read_csv(path_obj, comment="#", dtype=str)
            id_col = "objid_str" if "objid_str" in df_part.columns else "objid"
            if id_col in df_part.columns and "ra" in df_part.columns and "dec" in df_part.columns:
                df_part = df_part.rename(columns={id_col: "objid_str"})
                non_frames.append(df_part[["objid_str", "ra", "dec"]])
    non_df = pd.concat(non_frames, ignore_index=True).drop_duplicates(subset=["objid_str"]).sample(frac=1.0, random_state=77)

    all_lens_ra = lenscat["RA [deg]"].to_numpy(dtype=np.float64)
    all_lens_dec = lenscat["DEC [deg]"].to_numpy(dtype=np.float64)

    target_non = min(TARGET_PER_CLASS, len(existing_lenses))
    need_non = max(0, target_non - len(existing_non))
    if need_non > 0:
        non_items: list[dict] = []
        for idx, row in non_df.iterrows():
            oid = f"GAL2_{row['objid_str']}"
            if oid in existing_ids or f"GAL_{row['objid_str']}" in existing_ids:
                continue
            ra, dec = float(row["ra"]), float(row["dec"])
            if float(np.min(np.hypot(all_lens_ra - ra, all_lens_dec - dec))) < 0.01:
                continue
            non_items.append({"id": oid, "ra": ra, "dec": dec, "label": 0})
            if len(non_items) >= need_non * 4 + 50:
                break

        print(f"Downloading {need_non} additional matched non-lens LRGs ({len(non_items)} candidates)...")
        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
            for res in ex.map(_fetch_single_cutout, non_items):
                if res is not None:
                    _save_cutout(band_dirs, res)
                    existing_non.append(
                        {"ID": res["id"], "is_lens": 0, "RA": res["ra"], "DEC": res["dec"]}
                    )
                    existing_ids.add(res["id"])
                    if len(existing_non) >= target_non:
                        break
        print(f"Total valid unique non-lenses now: {len(existing_non)}")

    n_each = min(len(existing_lenses), len(existing_non), TARGET_PER_CLASS)
    final_df = pd.DataFrame(existing_lenses[:n_each] + existing_non[:n_each])
    assert final_df["ID"].nunique() == len(final_df), "Duplicate IDs detected!"
    final_df.to_csv(out_dir / "catalog.csv", index=False)
    print(f"FINAL Stage 1 real dataset: {len(final_df)} strictly unique balanced cutouts ({n_each} lenses / {n_each} non-lenses)")


if __name__ == "__main__":
    main()
