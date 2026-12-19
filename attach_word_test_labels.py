#!/usr/bin/env python3
"""Attach official WORD test labels to existing case HDF5 files in-place.

No need to re-run prepare_word.py or recreate train/val caches.
Example:
    python attach_word_test_labels.py \
      --labels-dir ./data/WORD/raw/labelsTs \
      --data-root ./data/WORD/processed
"""
import argparse
import json
import re
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk


def case_id(path):
    name = path.name
    if name.endswith('.nii.gz'):
        name = name[:-7]
    elif name.endswith('.nii'):
        name = name[:-4]
    return re.sub(r'_0000$', '', name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--labels-dir', default='./data/WORD/raw/labelsTs',
                    help='Directory containing official labelsTs NIfTI, recursively searched')
    ap.add_argument('--data-root', default='./data/WORD/processed')
    args = ap.parse_args()
    root = Path(args.data_root)
    manifest_path = root / 'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    entries = manifest['splits']['test']
    if len(entries) != 30:
        raise RuntimeError(f'Expected 30 official test cases, found {len(entries)}')
    ldir = Path(args.labels_dir)
    paths = sorted(set(ldir.rglob('*.nii')) | set(ldir.rglob('*.nii.gz')))
    labels = {}
    for p in paths:
        cid = case_id(p)
        if cid in labels:
            raise RuntimeError(f'Duplicate label for {cid}: {p}, {labels[cid]}')
        labels[cid] = p
    expected = {e['case'] for e in entries}
    if set(labels) != expected:
        missing = sorted(expected - set(labels))
        extra = sorted(set(labels) - expected)
        raise RuntimeError(f'labelsTs must match all 30 test cases. Missing: {missing}; extra: {extra}')

    # Validate *all* cases first before making changes.
    checks = []
    for e in entries:
        h5path = Path(e['h5'])
        if not h5path.exists():
            raise FileNotFoundError(h5path)
        image = sitk.ReadImage(str(labels[e['case']]))
        gt = sitk.GetArrayFromImage(image)
        if gt.ndim != 3:
            raise RuntimeError(f"{e['case']}: expected 3-D label, got {gt.shape}")
        with h5py.File(h5path, 'r') as h:
            if gt.shape != h['image'].shape:
                raise RuntimeError(f"{e['case']}: label shape {gt.shape}, cached image {h['image'].shape}")
            for key, value in [('spacing', image.GetSpacing()),
                               ('origin', image.GetOrigin()),
                               ('direction', image.GetDirection())]:
                if not np.allclose(h.attrs[key], value, atol=1e-5, rtol=0):
                    raise RuntimeError(f"{e['case']}: label and image {key} mismatch")
            if 'label' in h and not np.array_equal(h['label'][...], gt):
                raise RuntimeError(f"{e['case']}: existing cached labels differ: refusing overwrite")
        uniques = np.unique(gt)
        if uniques.size == 0 or uniques.min() < 0 or uniques.max() > 16 or not np.allclose(uniques, uniques.astype(int)):
            raise RuntimeError(f"{e['case']}: invalid label values {uniques.tolist()}")
        checks.append((e, h5path, gt.astype(np.uint8)))
    print(f'[PASS] Validated 30 official test labels and spatial metadata', flush=True)

    for i, (e, h5path, gt) in enumerate(checks, 1):
        with h5py.File(h5path, 'r+') as h:
            if 'label' not in h:
                h.create_dataset('label', data=gt, dtype='uint8',
                                 chunks=(1, *gt.shape[1:]), compression='lzf')
        e['labeled'] = True
        print(f'[{i:02}/30] Attached {e["case"]}', flush=True)
    tmp = manifest_path.with_name(manifest_path.name + '.tmp')
    tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    tmp.replace(manifest_path)
    print('[DONE] Updated all 30 cached labels and manifest. No retraining needed.', flush=True)


if __name__ == '__main__':
    main()
