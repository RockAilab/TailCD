"""TailCD inference-only runner.

Loads paired hyperspectral inputs (16-group spectral means or raw cubes) and
frozen 33-parameter MLP weights (weights/<scene>.npz) to generate binary
change maps and optional evaluation metrics.

NOTE: This release intentionally contains inference code only (no training).
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.special import ndtri
from skimage.filters import threshold_otsu


SCENES = ["Farm", "C390", "River", "Bay_Area", "Santa_Barbara"]
DISPLAY_NAMES = {
    "Farm": "Farmland",
    "C390": "Hermiston",
    "River": "River",
    "Bay_Area": "Bay Area",
    "Santa_Barbara": "Santa Barbara",
}


def compress_bands(cube: np.ndarray, groups: int = 16) -> np.ndarray:
    """Average contiguous spectral bands into `groups` groups."""
    if cube.ndim != 3 or cube.shape[-1] < groups:
        raise ValueError(f"Expected H x W x D cube with D >= {groups}, got {cube.shape}")
    return np.stack([v.mean(axis=-1) for v in np.array_split(cube, groups, axis=-1)], axis=-1)


def describe(x: np.ndarray, y: np.ndarray) -> dict:
    """Compute gain-balanced projection components and chord distance."""
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError(f"Expected paired cubes of equal shape, got {x.shape} and {y.shape}")
    x = x.astype(np.float64, copy=False)
    y = y.astype(np.float64, copy=False)
    a = np.linalg.norm(x, axis=-1)
    b = np.linalg.norm(y, axis=-1)
    valid = (a * b > 0) & np.isfinite(a + b)
    if not valid.any():
        raise ValueError("No valid paired spectra found.")

    x = np.where(valid[..., None], x, 0.0)
    y = np.where(valid[..., None], y, 0.0)
    a = np.where(valid, a, 1.0)
    b = np.where(valid, b, 1.0)

    g = np.sqrt(np.median(a[valid] / b[valid]))
    x = x / g
    y = y * g
    a = a / g
    b = b * g

    e = a + b
    diff = y - x
    mat = diff.reshape(-1, diff.shape[-1])
    w = np.linalg.eigh(mat.T @ mat)[1][:, -1]

    p = (diff @ w) / e
    q = (((x + y) @ w) / e) * ((b - a) / e)
    chord = np.linalg.norm(x / a[..., None] - y / b[..., None], axis=-1)
    return dict(p=p, q=q, ang=chord, valid=valid)


def _neighbor_mean_3x3_excl_center(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """3x3 adjacent mean (excluding center) used for fluctuation statistics R and T."""
    xv = np.where(valid, x, 0.0)
    s_x = uniform_filter(xv.astype(np.float64), size=3, mode="constant") * 9.0
    s_v = uniform_filter(valid.astype(np.float64), size=3, mode="constant") * 9.0
    cnt = np.rint(s_v) - valid.astype(np.float64)
    return np.divide(s_x - xv, cnt, out=np.zeros_like(xv, dtype=np.float64), where=cnt > 0)


def pool_full_window(x: np.ndarray, valid: np.ndarray, radius: int = 4) -> np.ndarray:
    """Full (2*radius+1) x (2*radius+1) valid-pixel mean via separable box filter."""
    k = 2 * radius + 1
    xv = np.where(valid, x, 0.0)
    s_x = uniform_filter(xv.astype(np.float64), size=k, mode="constant") * (k * k)
    cnt = np.rint(uniform_filter(valid.astype(np.float64), size=k, mode="constant") * (k * k))
    return np.divide(s_x, cnt, out=np.zeros_like(xv, dtype=np.float64), where=cnt > 0)


def forward_mlp(X: np.ndarray, weights: dict) -> np.ndarray:
    """Run forward pass of the frozen 8-unit tanh MLP and clip output to [-1, 1]."""
    Xn = (X - weights["mu"]) / weights["sd"]
    h = np.tanh(Xn @ weights["W"] + weights["b"])
    out = (h @ weights["V"] + weights["offset"]).ravel()
    return np.clip(out, -1.0, 1.0)


def infer_scene(x: np.ndarray, y: np.ndarray, weights_path: Path) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run TailCD inference on a paired 16-group (or raw) hyperspectral cube."""
    if x.shape[-1] > 16:
        x = compress_bands(x, groups=16)
        y = compress_bands(y, groups=16)

    st = describe(x, y)
    p, q, ang, valid = st["p"], st["q"], st["ang"], st["valid"]

    def hf_var(arr: np.ndarray) -> float:
        return float(np.median(np.abs(arr - _neighbor_mean_3x3_excl_center(arr, valid))[valid]) ** 2)

    vr = hf_var(q)
    vt = hf_var(p - q)
    eps = np.finfo(np.float64).eps
    rho = vr / max(vt, eps)
    att = min(1.0, 2.0 * vr / max(vr + vt, eps))

    s = p - att * q
    center = np.median(s[valid])
    scale = np.median(np.abs(s[valid] - center)) / ndtri(0.75)
    bias = np.sign(center) * max(0.0, abs(center) - scale)
    u = np.abs(s - bias)

    tau = float(threshold_otsu(u[valid]))
    pos = u > tau
    lo = float(np.median(u[valid & (~pos)]))
    hi = float(np.median(u[valid & pos]))
    delta = hi - lo

    with np.load(weights_path) as z:
        radius = int(z["radius"]) if "radius" in z.files else 4
        weights = {k: z[k].astype(np.float64) for k in ("mu", "sd", "W", "b", "V", "offset")}

    C = np.stack([pool_full_window(z, valid, radius) for z in (u, ang)], axis=-1).reshape(-1, 2)
    f = forward_mlp(C, weights).reshape(u.shape)

    threshold = tau - delta * rho * f
    score = np.where(valid, u - threshold, -1.0)
    pred = score > 0
    info = dict(tau=tau, l=lo, h=hi, delta=delta, rho=rho, gamma=1.0 - att, bias=float(bias), radius=radius)
    return pred, score, info


def evaluate_binary(gt: np.ndarray, eval_mask: np.ndarray, pred: np.ndarray) -> dict:
    """Compute OA, Precision, Recall, F1, and Cohen's kappa (in %)."""
    y = gt[eval_mask].astype(bool)
    p = pred[eval_mask].astype(bool)
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    tn = int((~y & ~p).sum())
    fn = int((y & ~p).sum())
    n = len(y)
    oa = (tp + tn) / n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) else 0.0
    pe = ((tp + fp) * (tp + fn) + (tn + fn) * (tn + fp)) / (n * n)
    kappa = (oa - pe) / (1.0 - pe) if (1.0 - pe) else 0.0
    return dict(
        OA=round(oa * 100.0, 2),
        Precision=round(prec * 100.0, 2),
        Recall=round(rec * 100.0, 2),
        F1=round(f1 * 100.0, 2),
        Kappa=round(kappa * 100.0, 2),
    )


def main():
    parser = argparse.ArgumentParser(description="TailCD inference-only runner")
    parser.add_argument("--data-dir", type=Path, default=Path("data"), help="Directory containing *_bands.npz")
    parser.add_argument("--weights-dir", type=Path, default=Path("weights"), help="Directory containing <scene>.npz weights")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"), help="Directory to save predicted masks")
    parser.add_argument("--scenes", nargs="+", default=SCENES, choices=SCENES, help="Scenes to run")
    parser.add_argument("--eval", action="store_true", help="Evaluate against data/labels/<scene>/{gt,eval_mask}.npy")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    print(f"{'Scene':<15} {'OA (%)':>8} {'F1 (%)':>8} {'Kappa (%)':>10} {'P (%)':>8} {'R (%)':>8}")
    print("-" * 63)

    for sc in args.scenes:
        band_path = args.data_dir / f"{sc}_bands.npz"
        xy_dir = args.data_dir / sc
        weight_path = args.weights_dir / f"{sc}.npz"
        if not weight_path.exists():
            raise FileNotFoundError(f"Missing weight file: {weight_path}.")

        if band_path.exists():
            with np.load(band_path) as bz:
                x, y = bz["x"], bz["y"]
        elif (xy_dir / "x.npy").exists() and (xy_dir / "y.npy").exists():
            x = np.load(xy_dir / "x.npy")
            y = np.load(xy_dir / "y.npy")
        else:
            raise FileNotFoundError(
                f"Missing data for {sc}: expected {band_path} or {xy_dir}/{{x,y}}.npy. "
                "Download TailCD_Data from the Google Drive link in README.md."
            )
        pred, score, info = infer_scene(x, y, weight_path)
        np.savez_compressed(args.out_dir / f"{sc}_pred.npz", pred=pred.astype(np.uint8), score=score.astype(np.float32))

        if args.eval:
            lbl_dir = args.data_dir / "labels" / sc
            gt = np.load(lbl_dir / "gt.npy")
            ev = np.load(lbl_dir / "eval_mask.npy").astype(bool)
            m = evaluate_binary(gt, ev, pred)
            results[sc] = {**m, **info}
            print(f"{DISPLAY_NAMES[sc]:<15} {m['OA']:>8.2f} {m['F1']:>8.2f} {m['Kappa']:>10.2f} {m['Precision']:>8.2f} {m['Recall']:>8.2f}")
        else:
            results[sc] = info
            print(f"{DISPLAY_NAMES[sc]:<15} saved -> {args.out_dir / f'{sc}_pred.npz'}")

    if args.eval and len(results) == len(SCENES):
        macro_f1 = np.mean([results[s]["F1"] for s in SCENES])
        print("-" * 63)
        print(f"{'Macro Mean':<15} {'':>8} {macro_f1:>8.2f}")

    (args.out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
