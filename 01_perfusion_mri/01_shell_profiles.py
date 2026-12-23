"""Peri-cavity perfusion shells with a mirrored contralateral reference per study.

For every post-operative perfusion study the script reads the vendor parametric maps and
the DSC brain mask (DICOM, one directory per series) together with the co-registered
segmentation (label 2 = resection cavity, labels 1 and 3 = residual tumour, 0 = other
brain), builds 2 mm distance shells out to 20 mm from the cavity surface in
normal-appearing brain, mirrors every shell voxel across the midsagittal plane and
summarises both sides per study and shell as medians and means.

The midsagittal plane is fitted per study as the in-plane axis (angle, offset) that
maximises the Dice overlap of the brain mask with its own reflection.

Inputs: data_path("mri") with one directory per patient and study date, each holding the
    DICOM series directories listed in MAPS and MASK plus seg_coreg.nii.gz.
Outputs: results/perfusion_mri/shell_values.csv (one row per study x shell), run_log.csv
    and one quality-control image per study in results/perfusion_mri/qc/.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from common.config import data_path, results_path

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from scipy import ndimage as ndi

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common.style import CAT, apply_style  # noqa: E402

# Cercare parametric maps; the key is the name used in the tables, the value the
# series directory written by the vendor pipeline.
MAPS = {
    "CBF": "parametric-cbf-aaif-dsc-lc-moco-mono-ncu-pp",
    "CBV": "parametric-cbv-aaif-dsc-lc-moco-mono-ncu-pp",
    "CMRO2": "parametric-cmro2-aaif-dsc-lc-moco-mono-ncu-pp",
    "OEF": "parametric-oef-aaif-dsc-lc-moco-mono-ncu-pp",
    "CTH": "parametric-cth-aaif-dsc-lc-moco-mono-ncu-pp",
    "MTT": "parametric-mtt-aaif-dsc-lc-moco-mono-ncu-pp",
    "Delay": "parametric-delay-aaif-dsc-lc-moco-mono-ncu-pp",
    "CoV": "parametric-cov-aaif-dsc-lc-moco-mono-ncu-pp",
    "Leakage": "parametric-leakage-aaif-dsc-lc-moco-mono-ncu-pp",
    "TTP": "ttp-aaif-dsc-moco-mono-ncu-pp",
    "TTD": "ttd-aaif-dsc-moco-mono-ncu-pp",
    "Tmax": "ssvd-tmax-aaif-dsc-moco-mono-ncu-pp",
    "MTT_svd": "ssvd-mtt-aaif-dsc-moco-mono-ncu-pp",
}
MASK = "mr-pwi-dsc-brain-mask-dsc-moco-mono-ncu-pp"
SEGMENTATION = "seg_coreg.nii.gz"
CAVITY, NSHELL = 2, 10
BIN_EDGES = list(range(0, 21, 2))  # 2-mm bins out to 20 mm; voxels are 1.8 x 1.8 x 3.3 mm


def load_series(directory):
    """Stack one DICOM series into arr[z, y, x] with the rescale slope applied."""
    ds = [pydicom.dcmread(str(f)) for f in Path(directory).glob("*.dcm")]
    ds.sort(key=lambda x: int(x.InstanceNumber))
    arr = np.stack([
        x.pixel_array.astype(np.float32) * float(getattr(x, "RescaleSlope", 1))
        + float(getattr(x, "RescaleIntercept", 0))
        for x in ds
    ])
    spacing = (float(getattr(ds[0], "SpacingBetweenSlices", ds[0].SliceThickness)),
               float(ds[0].PixelSpacing[0]), float(ds[0].PixelSpacing[1]))
    return arr, spacing


def reflect_coords(y, x, cy, cx, theta, offset):
    """Reflect in-plane (y, x) across the line through (cy, cx+offset) at angle theta
    (radians, measured from the image y axis = anterior-posterior)."""
    dx, dy = x - (cx + offset), y - cy
    # rotate so the axis is vertical, flip x, rotate back
    c, s = np.cos(theta), np.sin(theta)
    xr, yr = c * dx + s * dy, -s * dx + c * dy
    xr = -xr
    xb, yb = c * xr - s * yr, s * xr + c * yr
    return yb + cy, xb + (cx + offset)


def fit_symmetry(mask):
    """Midsagittal axis per study: maximise Dice(mask, reflected mask) over angle and offset."""
    zz, yy, xx = np.nonzero(mask)
    cy, cx = yy.mean(), xx.mean()
    best = (-1, 0.0, 0.0)
    # coarse-to-fine search over angle (deg) and offset (voxels)
    for angs, offs in [(np.arange(-20, 21, 2.0), np.arange(-8, 9, 1.0)), (None, None)]:
        if angs is None:
            a0, o0 = best[1], best[2]
            angs = np.arange(a0 - 2, a0 + 2.1, 0.5)
            offs = np.arange(o0 - 1, o0 + 1.1, 0.25)
        for a in angs:
            for o in offs:
                ry, rx = reflect_coords(yy, xx, cy, cx, np.deg2rad(a), o)
                ry, rx = np.rint(ry).astype(int), np.rint(rx).astype(int)
                ok = ((ry >= 0) & (ry < mask.shape[1]) & (rx >= 0) & (rx < mask.shape[2]))
                hit = mask[zz[ok], ry[ok], rx[ok]].sum()
                dice = 2 * hit / (2 * len(zz))
                if dice > best[0]:
                    best = (dice, a, o)
    return dict(dice=best[0], angle_deg=best[1], offset=best[2], cy=cy, cx=cx)


def qc_image(pat, date, mask, cav, dist, normal, sgn, cav_side, sym, out_dir):
    """Write a quality-control image of the shells and their mirrored counterparts."""
    th, off, cy, cx = np.deg2rad(sym["angle_deg"]), sym["offset"], sym["cy"], sym["cx"]
    zc = int(np.round(np.nonzero(cav)[0].mean()))
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    for a in ax:
        a.imshow(mask[zc], cmap="gray", alpha=0.6)
        a.set_xticks([])
        a.set_yticks([])
    in_shells = (dist[zc] <= BIN_EDGES[-1]) & normal[zc] & (sgn[zc] == cav_side)
    shell_img = np.where(in_shells, np.ceil(dist[zc] / 2) * 2, np.nan)
    ax[0].imshow(np.where(cav[zc], 1, np.nan), cmap="Reds", vmin=0, vmax=1)
    ax[0].imshow(shell_img, cmap="viridis", alpha=0.8, vmin=2, vmax=BIN_EDGES[-1])
    y, x = np.nonzero(in_shells)
    ry, rx = reflect_coords(y, x, cy, cx, th, off)
    ax[1].imshow(mask[zc], cmap="gray", alpha=0.6)
    ax[1].scatter(x, y, s=2, c=CAT[7], alpha=0.5, label="shells")
    ax[1].scatter(rx, ry, s=2, c=CAT[0], alpha=0.5, label="mirrored")
    t = np.linspace(-70, 70, 2)
    ax[1].plot(cx + off + t * np.sin(th), cy + t * np.cos(th), "w--", lw=0.8)
    ax[1].legend(fontsize=6, loc="lower right")
    fig.suptitle(f"{pat} {date}  z={zc}  Dice(mask, reflection)={sym['dice']:.3f}  "
                 f"angle={sym['angle_deg']:.1f} deg  offset={sym['offset']:.2f}", fontsize=8)
    fig.savefig(out_dir / f"{pat}_{date}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def process(pat, date, qc_dir):
    """Shell table for one study, or (None, reason) if the study cannot be used."""
    study = data_path("mri", pat, date)
    if not (study / SEGMENTATION).exists() or not (study / MASK).is_dir():
        return None, "missing seg or mask"
    seg = np.asanyarray(nib.load(str(study / SEGMENTATION)).dataobj).transpose(2, 1, 0)
    mask, spacing = load_series(study / MASK)
    mask = mask > 0
    if seg.shape != mask.shape:
        return None, f"shape mismatch seg {seg.shape} mask {mask.shape}"
    cav = seg == CAVITY
    if cav.sum() < 20:
        return None, "cavity empty"
    maps = {}
    for name, series in MAPS.items():
        if (study / series).is_dir():
            arr, _ = load_series(study / series)
            arr[arr <= 0] = np.nan  # zero = not computed by the vendor model
            maps[name] = arr
    dist = ndi.distance_transform_edt(~cav, sampling=spacing)
    normal = mask & (seg == 0)
    sym = fit_symmetry(mask)
    th, off, cy, cx = np.deg2rad(sym["angle_deg"]), sym["offset"], sym["cy"], sym["cx"]
    # hemisphere label of every voxel: sign of the signed distance to the axis
    zz, yy, xx = np.indices(mask.shape)
    sgn = np.sign(np.cos(th) * (xx - (cx + off)) - np.sin(th) * (yy - cy))
    cav_side = np.sign(np.nanmean(sgn[cav]))
    rows = []
    for lo, hi in zip(BIN_EDGES[:-1], BIN_EDGES[1:]):
        centre = (lo + hi) / 2.0
        shell = (dist > lo) & (dist <= hi) & normal & (sgn == cav_side)
        z, y, x = np.nonzero(shell)
        ry, rx = reflect_coords(y, x, cy, cx, th, off)
        ry, rx = np.rint(ry).astype(int), np.rint(rx).astype(int)
        ok = (ry >= 0) & (ry < mask.shape[1]) & (rx >= 0) & (rx < mask.shape[2])
        z2, ry, rx = z[ok], ry[ok], rx[ok]
        # mirrored voxels must be normal brain and at least 10 mm from the cavity themselves
        keep = (normal[z2, ry, rx] & (dist[z2, ry, rx] > NSHELL)
                & (sgn[z2, ry, rx] == -cav_side))
        z2, ry, rx = z2[keep], ry[keep], rx[keep]
        for name, arr in maps.items():
            ipsi, contra = arr[z, y, x], arr[z2, ry, rx]
            rows.append(dict(
                patient=pat, study_date=date, shell_mm=centre, param=name,
                n_ipsi=int(np.isfinite(ipsi).sum()), n_contra=int(np.isfinite(contra).sum()),
                ipsi_median=np.nanmedian(ipsi) if np.isfinite(ipsi).any() else np.nan,
                contra_median=np.nanmedian(contra) if np.isfinite(contra).any() else np.nan,
                ipsi_mean=np.nanmean(ipsi) if np.isfinite(ipsi).any() else np.nan,
                contra_mean=np.nanmean(contra) if np.isfinite(contra).any() else np.nan,
            ))
    # whole-hemisphere contralateral reference (normal brain, > 10 mm from cavity)
    ref = normal & (sgn == -cav_side) & (dist > NSHELL)
    for name, arr in maps.items():
        rows.append(dict(
            patient=pat, study_date=date, shell_mm=0, param=name,
            n_ipsi=0, n_contra=int(ref.sum()),
            ipsi_median=np.nan, contra_median=np.nanmedian(arr[ref]),
            ipsi_mean=np.nan, contra_mean=np.nanmean(arr[ref]),
        ))
    qc_image(pat, date, mask, cav, dist, normal, sgn, cav_side, sym, qc_dir)
    return (pd.DataFrame(rows),
            f"ok | cavity {int(cav.sum())} vox | dice {sym['dice']:.3f} | "
            f"angle {sym['angle_deg']:.1f}")


def main():
    apply_style()
    root = data_path("mri")
    qc_dir = results_path("perfusion_mri", "qc")
    qc_dir.mkdir(parents=True, exist_ok=True)
    log, tables = [], []
    for pat in sorted(p.name for p in root.iterdir() if p.is_dir()):
        if not pat.isdigit():
            continue
        for date in sorted(p.name for p in (root / pat).iterdir() if p.is_dir()):
            if not date[:4].isdigit():
                continue
            try:
                table, msg = process(pat, date, qc_dir)
            except Exception as exc:  # a single unreadable study must not stop the run
                table, msg = None, f"error {exc}"
            print(f"{pat} {date}: {msg}", flush=True)
            log.append(dict(patient=pat, study_date=date, msg=msg))
            if table is not None:
                tables.append(table)
    pd.DataFrame(log).to_csv(results_path("perfusion_mri", "run_log.csv"), index=False)
    shells = pd.concat(tables)
    shells.to_csv(results_path("perfusion_mri", "shell_values.csv"), index=False)
    ok = shells[["patient", "study_date"]].drop_duplicates()
    print(f"\n{len(log)} studies screened, {len(ok)} analysed from {ok.patient.nunique()} "
          f"patients; {shells.param.nunique()} parametric maps, "
          f"{int(shells.shell_mm.gt(0).sum() / shells.param.nunique())} study x shell rows")


if __name__ == "__main__":
    main()
