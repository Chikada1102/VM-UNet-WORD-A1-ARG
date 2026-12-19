"""Exact WORD Dice/MedPy HD95 with union-ROI cropping and CPU workers.

Both complete binary masks define the ROI. No foreground islands are removed.
Spacing, connectivity, percentile aggregation and the WORD empty-mask rule
remain unchanged. Model inference and training do not run in these workers.
"""
import atexit
from concurrent.futures import ProcessPoolExecutor, wait
import multiprocessing as mp
from multiprocessing import shared_memory
import os

import numpy as np
from medpy import metric

_pool = None
_pool_workers = None


def union_roi(pred_mask, gt_mask):
    union = pred_mask | gt_mask
    slices = []
    for axis, size in enumerate(union.shape):
        other_axes = tuple(i for i in range(union.ndim) if i != axis)
        indices = np.flatnonzero(np.any(union, axis=other_axes))
        if not len(indices):
            raise ValueError("The union ROI requires a nonempty mask")
        # One background voxel preserves the original erosion context. At an
        # image edge, MedPy's zero border remains the original image border.
        slices.append(slice(max(0, int(indices[0]) - 1), min(size, int(indices[-1]) + 2)))
    return tuple(slices)


def class_metric(pred_mask, gt_mask, spacing_zyx, crop=True):
    if not pred_mask.any() or not gt_mask.any():
        return 0.0, 50.0
    if crop:
        roi = union_roi(pred_mask, gt_mask)
        pred_mask = pred_mask[roi]
        gt_mask = gt_mask[roi]
    return (
        float(metric.binary.dc(pred_mask, gt_mask)),
        float(metric.binary.hd95(pred_mask, gt_mask, voxelspacing=spacing_zyx)),
    )


def _shared_class_metric(pred_meta, gt_meta, class_id, spacing_zyx):
    handles = []
    try:
        arrays = []
        for name, shape, dtype in (pred_meta, gt_meta):
            shm = shared_memory.SharedMemory(name=name)
            handles.append(shm)
            arr = np.ndarray(shape, dtype=np.dtype(dtype), buffer=shm.buf)
            arr.flags.writeable = False
            arrays.append(arr)
        return class_metric(arrays[0] == class_id, arrays[1] == class_id, spacing_zyx)
    finally:
        for handle in handles:
            handle.close()


def close_pool():
    global _pool, _pool_workers
    if _pool is not None:
        _pool.shutdown(wait=True)
        _pool = None
        _pool_workers = None


atexit.register(close_pool)


def _get_pool(workers):
    global _pool, _pool_workers
    if _pool is None or _pool_workers != workers:
        close_pool()
        # Forking a process with an initialized CUDA context is unsafe. These
        # CPU workers use spawn and receive only shared-memory descriptions.
        _pool = ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"))
        _pool_workers = workers
    return _pool


def compute_metrics(pred, gt, spacing_xyz, num_classes=17, workers=None):
    if pred.shape != gt.shape:
        raise RuntimeError(f"Prediction shape {pred.shape} != label shape {gt.shape}")
    spacing_zyx = tuple(reversed(spacing_xyz))
    workers = int(os.environ.get("WORD_HD95_WORKERS", "4")) if workers is None else int(workers)
    if workers < 1:
        raise ValueError("WORD_HD95_WORKERS must be positive")
    if workers == 1:
        return [class_metric(pred == c, gt == c, spacing_zyx) for c in range(1, num_classes)]
    pool = _get_pool(min(workers, num_classes - 1))
    handles = []
    futures = []
    try:
        metadata = []
        for arr in (pred, gt):
            arr = np.ascontiguousarray(arr)
            shm = shared_memory.SharedMemory(create=True, size=arr.nbytes)
            handles.append(shm)
            np.copyto(np.ndarray(arr.shape, dtype=arr.dtype, buffer=shm.buf), arr)
            metadata.append((shm.name, arr.shape, arr.dtype.str))
        futures = [pool.submit(_shared_class_metric, metadata[0], metadata[1], c, spacing_zyx) for c in range(1, num_classes)]
        # Preserve the original class order regardless of completion order.
        return [future.result() for future in futures]
    finally:
        if futures:
            wait(futures)
        for shm in handles:
            shm.close()
            shm.unlink()
