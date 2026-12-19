#!/usr/bin/env python3
"""Train/evaluate ORIGINAL VM-UNet on WORD's official 100/20/30 split.

Settings directly stated in WORD paper: 2-D, batch 12, 1000 epochs,
CE + Dice, DSC + HD95, no test-time augmentation.
Settings used to adapt nnU-Net protocol to VM-UNet are explicitly in README.
"""
import argparse
import csv
import json
import math
import random
import time
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.vmunet.vmunet import VMUNet

NUM_CLASSES = 17
CLASS_NAMES = ["background", "liver", "spleen", "kidney_L", "kidney_R",
               "stomach", "gallbladder", "esophagus", "pancreas",
               "duodenum", "colon", "intestine", "adrenal", "rectum",
               "bladder", "femur_L", "femur_R"]


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init_fn(worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(seed)
    random.seed(seed)


def read_manifest(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Run prepare_word.py first; missing {path}")
    manifest = json.loads(path.read_text())
    if manifest["num_classes"] != NUM_CLASSES:
        raise RuntimeError("Expected 17 classes incl. background")
    splits = {k: v for k, v in manifest["splits"].items()}
    if [len(splits[k]) for k in ("train", "val", "test")] != [100, 20, 30]:
        raise RuntimeError("Expected official 100/20/30 patient split")
    sets = [set(row["case"] for row in splits[k]) for k in ("train", "val", "test")]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise RuntimeError("Train-val-test case leakage")
    return manifest


def augment_2d(image, label):
    """2-D geometric/appearance augmentation; not a bytewise nnU-Net clone."""
    if random.random() < 0.75:
        angle = math.radians(random.uniform(-30., 30.))
        scale = random.uniform(0.7, 1.4)
        matrix = np.array([[math.cos(angle), -math.sin(angle)],
                           [math.sin(angle), math.cos(angle)]], dtype=np.float32) / scale
        center = (np.array(image.shape, dtype=np.float32) - 1.) / 2.
        offset = center - matrix @ center
        image = ndimage.affine_transform(image, matrix, offset, order=1,
                                         mode="constant", cval=0., prefilter=False)
        label = ndimage.affine_transform(label, matrix, offset, order=0,
                                         mode="constant", cval=0, prefilter=False)
    for axis in (0, 1):
        if random.random() < 0.5:
            image, label = np.flip(image, axis), np.flip(label, axis)
    if random.random() < 0.15:
        image = image + np.random.normal(0, 0.1, image.shape).astype(np.float32)
    if random.random() < 0.3:
        image = image * random.uniform(0.85, 1.15) + random.uniform(-0.15, 0.15)
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


class WordTrainSlices(Dataset):
    def __init__(self, entries, samples_per_epoch, size, augment=True,
                 foreground_prob=0.33):
        self.entries = entries
        self.size = int(size)
        self.augment = bool(augment)
        self.foreground_prob = float(foreground_prob)
        self.samples_per_epoch = int(samples_per_epoch)
        self.all_slices = [(e["h5"], z) for e in entries for z in range(e["slices"])]
        self.fg_slices = [(e["h5"], int(z)) for e in entries for z in e["foreground_slices"]]
        if not self.all_slices or not self.fg_slices:
            raise RuntimeError("Training slices or foreground slices are missing")
        self.handles = OrderedDict()

    def __len__(self):
        return self.samples_per_epoch

    def get_h5(self, path):
        if path not in self.handles:
            if len(self.handles) >= 8:
                _, old = self.handles.popitem(last=False)
                old.close()
            self.handles[path] = h5py.File(path, "r")
        self.handles.move_to_end(path)
        return self.handles[path]

    def __getitem__(self, _):
        pool = self.fg_slices if random.random() < self.foreground_prob else self.all_slices
        path, z = random.choice(pool)
        f = self.get_h5(path)
        image = np.asarray(f["image"][z], dtype=np.float32)
        label = np.asarray(f["label"][z], dtype=np.uint8)
        if image.shape != (self.size, self.size):
            image = resize_np(image, (self.size, self.size), order=1)
            label = resize_np(label, (self.size, self.size), order=0)
        if self.augment:
            image, label = augment_2d(image, label)
        return torch.from_numpy(image.copy()).unsqueeze(0), torch.from_numpy(label.copy()).long()


def resize_np(arr, size, order):
    return ndimage.zoom(arr, (size[0] / arr.shape[0], size[1] / arr.shape[1]),
                        order=order, prefilter=(order > 1))


def build_model(pretrained):
    model = VMUNet(num_classes=NUM_CLASSES, input_channels=3,
                   depths=[2, 2, 2, 2], depths_decoder=[2, 2, 2, 1],
                   drop_path_rate=0.2, load_ckpt_path=None)
    if pretrained:
        if not Path(pretrained).is_file():
            raise FileNotFoundError(f"Missing VMamba small pretrained weights: {pretrained}")
        checkpoint = torch.load(pretrained, map_location="cpu")
        if "model" in checkpoint:
            checkpoint = checkpoint["model"]
        state = model.vmunet.state_dict()
        accepted = {k: v for k, v in checkpoint.items()
                    if k in state and hasattr(v, "shape") and v.shape == state[k].shape}
        remapped = {}
        for key, value in checkpoint.items():
            for a, b in (("layers.0", "layers_up.3"),
                         ("layers.1", "layers_up.2"),
                         ("layers.2", "layers_up.1"),
                         ("layers.3", "layers_up.0")):
                if a in key:
                    new_key = key.replace(a, b)
                    if new_key in state and hasattr(value, "shape") and value.shape == state[new_key].shape:
                        remapped[new_key] = value
                    break
        state.update(accepted)
        state.update(remapped)
        model.vmunet.load_state_dict(state)
        print(f"Loaded pretrained encoder tensors={len(accepted)}, "
              f"decoder tensors={len(remapped)}; mismatched 17-class head ignored")
        if len(accepted) == 0:
            raise RuntimeError("No pre-trained tensors matched VM-UNet. Check checkpoint.")
    return model


def ce_dice_loss(logits, target):
    # Memory-efficient multiclass Dice (no [B,C,H,W] one-hot allocation).
    ce = F.cross_entropy(logits.float(), target.long())
    p = torch.softmax(logits.float(), dim=1)
    c = p.shape[1]
    p_target = p.gather(1, target.unsqueeze(1)).reshape(-1)
    flat_target = target.reshape(-1)
    intersection = torch.zeros(c, device=p.device, dtype=p.dtype)
    intersection = intersection.scatter_add(0, flat_target, p_target)
    p_sum = p.sum(dim=(0, 2, 3))
    gt_sum = torch.bincount(flat_target, minlength=c).to(p_sum.dtype)
    dice = (2 * intersection[1:] + 1e-5) / (p_sum[1:] + gt_sum[1:] + 1e-5)
    return ce + (1.0 - dice.mean())


@torch.no_grad()
def infer_volume(model, h5_path, size, eval_batch, device):
    model.eval()
    with h5py.File(h5_path, "r") as f:
        source = f["image"]
        z, h, w = source.shape
        pred = np.empty((z, h, w), dtype=np.uint8)
        for start in range(0, z, eval_batch):
            last = min(z, start + eval_batch)
            arr = np.asarray(source[start:last], dtype=np.float32)
            x = torch.from_numpy(arr[:, None]).to(device)
            if (h, w) != (size, size):
                x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
            logits = model(x)
            if logits.shape[1] != NUM_CLASSES:
                raise RuntimeError(f"Expected 17 logits, got {logits.shape}")
            # Restore the original in-plane resolution before argmax/metrics.
            if logits.shape[2:] != (h, w):
                logits = F.interpolate(logits.float(), size=(h, w),
                                       mode="bilinear", align_corners=False)
            pred[start:last] = logits.argmax(1).byte().cpu().numpy()
        attrs = {name: tuple(map(float, f.attrs[name]))
                 for name in ("spacing", "origin", "direction")}
    return pred, attrs


def _metrics(pred, gt, spacing_xyz):
    from fast_word_metrics import compute_metrics
    return compute_metrics(pred, gt, spacing_xyz, num_classes=NUM_CLASSES)


def _write_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(model, entries, size, eval_batch, device, result_dir,
             split="val", save_predictions=False):
    result_dir = Path(result_dir)
    rows = []
    results = []
    for idx, entry in enumerate(entries, 1):
        if not entry["labeled"]:
            raise RuntimeError(f"{split} label unavailable for case {entry['case']}; "
                               "obtain official labels before quantitative testing")
        pred, attrs = infer_volume(model, entry["h5"], size, eval_batch, device)
        with h5py.File(entry["h5"], "r") as f:
            gt = np.asarray(f["label"], dtype=np.uint8)
        class_metrics = _metrics(pred, gt, attrs["spacing"])
        results.append(class_metrics)
        for cls, (dice, hd95) in enumerate(class_metrics, 1):
            rows.append({"case": entry["case"], "class_id": cls,
                         "organ": CLASS_NAMES[cls], "dice": dice, "hd95_mm": hd95})
        mean_d, mean_h = np.mean(np.asarray(class_metrics), axis=0)
        print(f"[{split} {idx:02}/{len(entries)}] {entry['case']} "
              f"mean_dice={mean_d:.4f} mean_hd95_mm={mean_h:.4f}", flush=True)
        if save_predictions:
            import SimpleITK as sitk
            volume = sitk.GetImageFromArray(pred)
            volume.SetSpacing(attrs["spacing"])
            volume.SetOrigin(attrs["origin"])
            volume.SetDirection(attrs["direction"])
            prediction_dir = result_dir / f"{split}_predictions"
            prediction_dir.mkdir(parents=True, exist_ok=True)
            sitk.WriteImage(volume, str(prediction_dir / f"{entry['case']}.nii.gz"))
    _write_csv(result_dir / f"{split}_metrics_per_case.csv",
               ["case", "class_id", "organ", "dice", "hd95_mm"], rows)
    arr = np.asarray(results, dtype=np.float64)  # [cases, 16 classes, 2 metrics]
    summary_rows = []
    for cls in range(1, NUM_CLASSES):
        vals = arr[:, cls - 1, :]
        summary_rows.append({"class_id": cls, "organ": CLASS_NAMES[cls],
                             "dice_mean": vals[:, 0].mean(),
                             "dice_std": vals[:, 0].std(),
                             "hd95_mm_mean": vals[:, 1].mean(),
                             "hd95_mm_std": vals[:, 1].std()})
    _write_csv(result_dir / f"{split}_metrics_per_organ.csv",
               ["class_id", "organ", "dice_mean", "dice_std",
                "hd95_mm_mean", "hd95_mm_std"], summary_rows)
    mean = arr.mean(axis=(0, 1))
    print(f"[{split}] cases={len(entries)} organs=16, "
          f"mean_DSC={mean[0]:.6f} ({100*mean[0]:.2f}%), "
          f"mean_HD95={mean[1]:.4f}mm", flush=True)
    return {"split": split, "num_cases": len(entries), "num_organs": 16,
            "mean_dice": float(mean[0]), "mean_hd95_mm": float(mean[1])}


def save_checkpoint(path, model, opt, epoch, best_dice, args):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                "epoch": epoch, "best_val_dice": best_dice,
                "args": vars(args)}, tmp)
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "val", "test"), default="train")
    ap.add_argument("--data-root", default="./data/WORD/processed")
    ap.add_argument("--output", default="./results/vmunet_word")
    ap.add_argument("--pretrained", default="./pre_trained_weights/vmamba_small_e238_ema.pth")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=12,
                    help="microbatch size; default effective batch size = 12")
    ap.add_argument("--accum-steps", type=int, default=1)
    ap.add_argument("--steps-per-epoch", type=int, default=250,
                    help="nnU-Net v1 protocol: 250 optimizer updates per epoch")
    ap.add_argument("--input-size", type=int, default=512,
                    help="VM-UNet input side; 512 is a project adaptation, not stated WORD patch size")
    ap.add_argument("--val-interval", type=int, default=50)
    ap.add_argument("--save-interval", type=int, default=50)
    ap.add_argument("--eval-batch", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--weight-decay", type=float, default=3e-5)
    ap.add_argument("--momentum", type=float, default=0.99)
    ap.add_argument("--grad-clip", type=float, default=12.0)
    ap.add_argument("--amp", action="store_true", help="Optional mixed precision to save VRAM")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--save-predictions", action="store_true")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("VM-UNet's selective scan requires a compatible NVIDIA CUDA GPU")
    if args.batch_size < 1 or args.accum_steps < 1 or args.steps_per_epoch < 1:
        raise ValueError("Batch, accum-steps, steps-per-epoch must be > 0")
    seed_everything(args.seed)
    device = torch.device("cuda:0")
    manifest = read_manifest(Path(args.data_root) / "manifest.json")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    model = build_model(None if args.no_pretrained or args.resume or args.checkpoint
                        else args.pretrained).to(device)
    if args.mode != "train":
        if not args.checkpoint:
            raise ValueError("--checkpoint path to best.pt is required for val/test mode")
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state["model"] if "model" in state else state, strict=True)
        stats = evaluate(model, manifest["splits"][args.mode], args.input_size,
                         args.eval_batch, device, out, args.mode, args.save_predictions)
        (out / f"{args.mode}_summary.json").write_text(json.dumps(stats, indent=2))
        return

    effective_batch = args.batch_size * args.accum_steps
    samples_per_epoch = args.steps_per_epoch * effective_batch
    dataset = WordTrainSlices(manifest["splits"]["train"], samples_per_epoch,
                              args.input_size, augment=not args.no_augment)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        worker_init_fn=worker_init_fn,
                        persistent_workers=args.num_workers > 0)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=args.momentum,
                                weight_decay=args.weight_decay, nesterov=True)
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    start_epoch, best_dice = 1, -1.0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(state["model"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        start_epoch = int(state["epoch"]) + 1
        best_dice = float(state.get("best_val_dice", -1.))
        print(f"Resumed from epoch {start_epoch - 1}, best_val_dice={best_dice:.6f}")
    config_record = vars(args).copy()
    config_record.update({"effective_batch": effective_batch,
                          "model": "unmodified official VM-UNet", "classes": NUM_CLASSES,
                          "protocol": "WORD official patient split, 2D, CE+Dice; "
                                      "nnU-Net-inspired SGD/poly/250 updates"})
    (out / "config_word.json").write_text(json.dumps(config_record, indent=2))
    print(f"[TRAIN] epochs={args.epochs} steps/epoch={args.steps_per_epoch} "
          f"microbatch={args.batch_size} accum={args.accum_steps} "
          f"effective_batch={effective_batch} size={args.input_size} "
          f"train_slices={len(dataset.all_slices)}", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        started = time.time()
        model.train()
        lr = args.lr * (max(0, 1 - (epoch - 1) / args.epochs) ** 0.9)
        for group in optimizer.param_groups:
            group["lr"] = lr
        running_loss = 0.0
        optimizer.zero_grad(set_to_none=True)
        for batch_i, (image, label) in enumerate(loader, 1):
            image = image.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                logits = model(image)
                loss = ce_dice_loss(logits, label)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch={epoch}, iter={batch_i}")
            scaler.scale(loss / args.accum_steps).backward()
            if batch_i % args.accum_steps == 0:
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
            running_loss += loss.item()
        print(f"[epoch {epoch:04}/{args.epochs}] loss={running_loss/len(loader):.5f} "
              f"lr={lr:.6g} seconds={time.time()-started:.1f}", flush=True)
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            summary = evaluate(model, manifest["splits"]["val"], args.input_size,
                               args.eval_batch, device, out, "val")
            if summary["mean_dice"] > best_dice:
                best_dice = summary["mean_dice"]
                save_checkpoint(out / "best.pt", model, optimizer, epoch, best_dice, args)
                print(f"[BEST] epoch={epoch} val DSC={best_dice:.6f}", flush=True)
        if epoch % args.save_interval == 0 or epoch == args.epochs:
            save_checkpoint(out / "last.pt", model, optimizer, epoch, best_dice, args)
    print("Training finished. Test held-out 30 cases separately with --mode test --checkpoint .../best.pt")


if __name__ == "__main__":
    main()
