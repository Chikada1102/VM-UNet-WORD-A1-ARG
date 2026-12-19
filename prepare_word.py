#!/usr/bin/env python3
"""Preprocess official WORD NIfTI split into case-wise HDF5 for 2-D VM-UNet.

No random re-split. Requires the original imagesTr/labelsTr, imagesVal/labelsVal,
imagesTs/labelsTs folders. Only training labels are used to fit CT statistics.
"""
import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk

SPLITS = {"train": ("imagesTr", "labelsTr", 100),
          "val": ("imagesVal", "labelsVal", 20),
          "test": ("imagesTs", "labelsTs", 30)}


def stem(path):
    name = path.name
    if name.endswith(".nii.gz"):
        name = name[:-7]
    elif name.endswith(".nii"):
        name = name[:-4]
    # nnU-Net raw image convention: case_0000.nii.gz, mask: case.nii.gz
    return re.sub(r"_0000$", "", name)


def discover(folder):
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Missing official WORD split folder: {folder}")
    paths = sorted(set(folder.rglob("*.nii.gz")) | set(folder.rglob("*.nii")))
    result = {}
    for p in paths:
        key = stem(p)
        if key in result:
            raise RuntimeError(f"Duplicate case ID {key}: {result[key]} and {p}")
        result[key] = p
    return result


def read_volume(path):
    # SimpleITK delivers array axes [Z,Y,X], matching the official WORD scorer.
    image = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(image)
    info = {
        "spacing": tuple(map(float, image.GetSpacing())),   # X,Y,Z
        "origin": tuple(map(float, image.GetOrigin())),
        "direction": tuple(map(float, image.GetDirection())),
    }
    return arr, info


def inspect_split(root, split, allow_unlabeled_test=False):
    image_dir, label_dir, expected = SPLITS[split]
    images = discover(root / image_dir)
    labels = discover(root / label_dir) if (root / label_dir).exists() else {}
    if not images:
        raise RuntimeError(f"No NIfTI images in {root / image_dir}")
    if len(images) != expected:
        raise RuntimeError(f"{split}: expected {expected} original cases, got {len(images)}. "
                           "Check unzipped folders and make sure this is the official split.")
    if split != "test" or not allow_unlabeled_test:
        if set(images) != set(labels):
            raise RuntimeError(f"{split}: image/label IDs differ; "
                               f"unlabeled={sorted(set(images)-set(labels))[:6]}, "
                               f"orphan labels={sorted(set(labels)-set(images))[:6]}")
    elif labels and set(images) != set(labels):
        raise RuntimeError("Test labels are incomplete; supply all 30 or none.")
    return images, labels


def compute_train_stats(images, labels, seed=42, samples_per_case=50000):
    """Training-label foreground sampling to approximate nnU-Net's CT statistics.

    This reproduces the *strategy*, not an unavailable official nnU-Net plans file.
    """
    rng = np.random.default_rng(seed)
    samples = []
    for i, case in enumerate(sorted(images), 1):
        x, _ = read_volume(images[case])
        y, _ = read_volume(labels[case])
        if x.shape != y.shape:
            raise RuntimeError(f"{case}: image {x.shape}, label {y.shape}")
        foreground = np.flatnonzero(y.reshape(-1) > 0)
        if foreground.size == 0:
            raise RuntimeError(f"{case} has no annotated foreground")
        indices = rng.choice(foreground, size=min(foreground.size, samples_per_case), replace=False)
        samples.append(x.reshape(-1)[indices].astype(np.float32))
        if i % 20 == 0:
            print(f"CT statistics: scanned {i}/{len(images)} training cases", flush=True)
    data = np.concatenate(samples)
    lo, hi = np.percentile(data, [0.5, 99.5])
    cropped = np.clip(data, lo, hi)
    mean, std = float(cropped.mean()), float(cropped.std())
    if std <= 1e-6 or not np.all(np.isfinite([lo, hi, mean, std])):
        raise RuntimeError("Invalid CT normalization statistics")
    return {"lower": float(lo), "upper": float(hi), "mean": mean, "std": std,
            "method": "train-label foreground sample / 0.5-99.5 percentile / z-score",
            "samples_per_case": samples_per_case, "seed": seed}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", default="./data/WORD/raw")
    ap.add_argument("--out-root", default="./data/WORD/processed")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-unlabeled-test", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    root, out = Path(args.raw_root), Path(args.out_root)
    all_splits = {s: inspect_split(root, s, args.allow_unlabeled_test) for s in SPLITS}
    ids = {s: set(v[0]) for s, v in all_splits.items()}
    assert not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or
                ids["val"] & ids["test"]), "SPLIT LEAKAGE: patient ID appears in >1 split"
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(f"{manifest_path} exists. Use a new directory or --overwrite")
    stats = compute_train_stats(*all_splits["train"], seed=args.seed)
    manifest = {"num_classes": 17, "num_foreground_classes": 16,
                "shape_order": "ZYX", "normalization": stats, "splits": {}}
    for split, (images, labels) in all_splits.items():
        (out / split).mkdir(exist_ok=True)
        entries = []
        for i, case in enumerate(sorted(images), 1):
            x, info = read_volume(images[case])
            if x.ndim != 3:
                raise RuntimeError(f"{case}: expected 3D volume, got {x.shape}")
            y = None
            if case in labels:
                y, label_info = read_volume(labels[case])
                if x.shape != y.shape:
                    raise RuntimeError(f"{case}: image/label shapes differ: {x.shape}/{y.shape}")
                for spatial_key in ("spacing", "origin", "direction"):
                    if not np.allclose(info[spatial_key], label_info[spatial_key], atol=1e-5):
                        raise RuntimeError(f"{case}: image and label {spatial_key} differ")
                uniques = np.unique(y)
                if uniques.min() < 0 or uniques.max() > 16 or not np.allclose(uniques, uniques.astype(int)):
                    raise RuntimeError(f"{case}: unexpected label IDs {uniques.tolist()}")
            x = ((np.clip(x.astype(np.float32), stats["lower"], stats["upper"])
                  - stats["mean"]) / stats["std"]).astype(np.float16)
            target = out / split / f"{case}.h5"
            if target.exists() and not args.overwrite:
                raise FileExistsError(target)
            with h5py.File(target, "w") as f:
                f.create_dataset("image", data=x, dtype="float16", chunks=(1, *x.shape[1:]),
                                 compression="lzf")
                if y is not None:
                    f.create_dataset("label", data=y.astype(np.uint8), dtype="uint8",
                                     chunks=(1, *y.shape[1:]), compression="lzf")
                for key, val in info.items():
                    f.attrs[key] = val
            entries.append({"case": case, "h5": str(target.resolve()),
                            "slices": int(x.shape[0]), "shape": list(map(int, x.shape)),
                            "labeled": y is not None,
                            "foreground_slices": np.flatnonzero(np.any(y > 0, axis=(1, 2))).tolist()
                            if split == "train" and y is not None else []})
            if i % 10 == 0 or i == len(images):
                print(f"{split}: {i}/{len(images)} cases", flush=True)
        manifest["splits"][split] = entries
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("[PASS] no patient overlap; 100/20/30 split preserved")
    for split, entries in manifest["splits"].items():
        print(f"{split}: {len(entries)} volumes, {sum(x['slices'] for x in entries)} slices")
    print("Prepared:", manifest_path)


if __name__ == "__main__":
    main()
