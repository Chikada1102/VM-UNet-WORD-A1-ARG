#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WORD training for the audited ARG E2 + MAF56W + pairwise boundary model.

Uses existing data/WORD/processed and existing train_word.py for model/evaluation.
Reuses A1 optimization, augmentation, class-aware sampling and primary loss.
Uses the repository auxiliary losses for enabled modules. Keeps official 100/20/30 patient split.

Not a guaranteed DSC improvement. Choose checkpoints using 20-case validation,
not the official 30-case test set.
"""
import argparse
import csv
import hashlib
import json
import math
import random
import time
from pathlib import Path

import h5py
import numpy as np
from scipy import ndimage
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train_word import (
    NUM_CLASSES, WordTrainSlices, read_manifest, resize_np,
    build_model, evaluate, save_checkpoint, seed_everything, worker_init_fn,
)


def mild_augment(image, label, rotate_deg=15, scale_delta=0.10):
    """Mild, anatomically conservative paired 2D augmentation.

    Do NOT flip left/right: WORD distinguishes L/R kidneys and femoral heads.
    Keep segmentation nearest-neighbor. Intensity augmentation is image-only.
    """
    if random.random() < 0.60:
        theta = math.radians(random.uniform(-rotate_deg, rotate_deg))
        scale = random.uniform(1. - scale_delta, 1. + scale_delta)
        matrix = np.array([[math.cos(theta), -math.sin(theta)],
                           [math.sin(theta), math.cos(theta)]], dtype=np.float64) / scale
        center = (np.asarray(image.shape, dtype=np.float64) - 1.0) / 2.0
        offset = center - matrix @ center
        image = ndimage.affine_transform(image, matrix, offset=offset, order=1,
                                        mode="constant", cval=0.0, prefilter=False)
        label = ndimage.affine_transform(label, matrix, offset=offset, order=0,
                                        mode="constant", cval=0, prefilter=False)
    if random.random() < 0.30:
        image = image * random.uniform(0.90, 1.10) + random.uniform(-0.10, 0.10)
    if random.random() < 0.15:
        image = image + np.random.normal(0.0, 0.035, image.shape).astype(np.float32)
    return np.ascontiguousarray(image, dtype=np.float32), np.ascontiguousarray(label, dtype=np.uint8)


def build_class_slice_index(entries, cache_path, min_pixels=12):
    """Cache which [case,z] slices contain each class. Train entries ONLY.

    The index requires a single linear scan of training HDF5 masks on first use;
    subsequent experiments reuse the cached index.
    """
    cache_path = Path(cache_path)
    signature = [[e["case"], int(e["slices"])] for e in entries]
    if cache_path.is_file():
        cached = json.loads(cache_path.read_text())
        if (cached.get("version") == 1 and cached.get("signature") == signature
                and cached.get("min_pixels") == min_pixels):
            print(f"[SAMPLING] Reused {cache_path}", flush=True)
            return {int(k): [(str(c), int(z)) for c, z in v]
                    for k, v in cached["class_slices"].items()}
    print("[SAMPLING] Building per-organ slice index (train labels only; once)...", flush=True)
    class_slices = {cls: [] for cls in range(1, NUM_CLASSES)}
    for i, e in enumerate(entries, 1):
        if not e["labeled"]:
            raise RuntimeError(f"Training case {e['case']} has no label")
        with h5py.File(e["h5"], "r") as f:
            masks = f["label"]
            for z in e["foreground_slices"]:
                z = int(z)
                counts = np.bincount(np.asarray(masks[z], dtype=np.uint8).ravel(),
                                     minlength=NUM_CLASSES)
                for cls in np.flatnonzero(counts[1:] >= min_pixels) + 1:
                    class_slices[int(cls)].append((e["case"], z))
        if i % 20 == 0:
            print(f"[SAMPLING] Indexed {i}/{len(entries)} train cases", flush=True)
    empty = [k for k, v in class_slices.items() if not v]
    if empty:
        print(f"[SAMPLING] WARNING: no eligible slices for classes {empty} ", flush=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = {"version": 1, "signature": signature, "min_pixels": min_pixels,
             "class_slices": {str(k): v for k, v in class_slices.items()}}
    cache_path.write_text(json.dumps(cache))
    print("[SAMPLING] Class slice counts: " + ", ".join(
        f"{k}:{len(v)}" for k, v in class_slices.items()), flush=True)
    return class_slices


class WordAdaptiveSlices(WordTrainSlices):
    def __init__(self, entries, samples_per_epoch, size, class_pools,
                 class_prob=0.5, foreground_prob=0.25, augment=True):
        super().__init__(entries, samples_per_epoch, size, augment=False,
                         foreground_prob=foreground_prob)
        self.class_pools = class_pools
        self.available_classes = sorted(c for c, pool in class_pools.items() if pool)
        self.case_to_path = {e["case"]: e["h5"] for e in entries}
        self.class_prob = float(class_prob)
        self.foreground_prob = float(foreground_prob)
        self.do_augment = bool(augment)
        if not 0 <= self.class_prob <= 1 or not 0 <= self.foreground_prob <= 1:
            raise ValueError("Sampling probabilities must be in [0,1]")
        if self.class_prob + self.foreground_prob > 1:
            raise ValueError("class_prob + foreground_prob cannot exceed 1")

    def __getitem__(self, _):
        p = random.random()
        if p < self.class_prob and self.available_classes:
            cls = random.choice(self.available_classes)
            case, z = random.choice(self.class_pools[cls])
            path = self.case_to_path[case]
        elif p < self.class_prob + self.foreground_prob:
            path, z = random.choice(self.fg_slices)
        else:
            path, z = random.choice(self.all_slices)
        f = self.get_h5(path)
        image = np.asarray(f["image"][z], dtype=np.float32)
        label = np.asarray(f["label"][z], dtype=np.uint8)
        if image.shape != (self.size, self.size):
            image = resize_np(image, (self.size, self.size), order=1)
            label = resize_np(label, (self.size, self.size), order=0)
        if self.do_augment:
            image, label = mild_augment(image, label)
        return (torch.from_numpy(np.ascontiguousarray(image, dtype=np.float32)).unsqueeze(0),
                torch.from_numpy(np.ascontiguousarray(label, dtype=np.int64)))


def ce_present_dice_loss(logits, labels):
    """CE + Dice across ground-truth PRESENT foreground classes only.

    Original train_word.py reduced Dice across all 16 classes even if most are
    absent in a batch. On sparse 2D slices, that weakens valid-organ gradients.
    Background is excluded from Dice as before.
    """
    logits = logits.float()
    labels = labels.long()
    ce = F.cross_entropy(logits, labels)
    prob = F.softmax(logits, dim=1)
    ncls = prob.shape[1]
    target_flat = labels.reshape(-1)
    gathered = prob.gather(1, labels[:, None]).reshape(-1)
    inter = torch.zeros(ncls, dtype=prob.dtype, device=prob.device)
    inter.scatter_add_(0, target_flat, gathered)
    pred_sum = prob.sum(dim=(0, 2, 3))
    gt_sum = torch.bincount(target_flat, minlength=ncls).to(dtype=prob.dtype)
    valid = gt_sum[1:] > 0
    if valid.any().item():
        dice_per_class = (2 * inter[1:] + 1e-5) / (pred_sum[1:] + gt_sum[1:] + 1e-5)
        dice_loss = 1 - dice_per_class[valid].mean()
    else:
        dice_loss = ce.new_zeros(())
    return ce + dice_loss


def adamw_groups(model, wd):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if (param.ndim <= 1 or name.endswith(".bias") or
            "pos_embed" in name or "relative_position_bias_table" in name):
            no_decay.append(param)
        else:
            decay.append(param)
    return [{"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0}]


def cosine_warmup(epoch, total_epochs, warmup_epochs, lr, min_lr):
    if warmup_epochs > 0 and epoch <= warmup_epochs:
        return lr * (0.1 + 0.9 * epoch / warmup_epochs)
    length = max(1, total_epochs - warmup_epochs)
    progress = min(1.0, max(0.0, (epoch - warmup_epochs - 1) / max(1, length - 1)))
    return min_lr + 0.5 * (lr - min_lr) * (1 + math.cos(math.pi * progress))



def attach_modules(model, variant, seed, size):
    """Preserve the repository implementation; only generalize its nine-class gate."""
    if model.num_classes != NUM_CLASSES or NUM_CLASSES != 17:
        raise ValueError("WORD requires 17 classes including background")
    if next(model.parameters()).device.type != "cpu":
        raise RuntimeError("Attach modules on CPU before device placement")
    specs = {}
    if variant != "baseline":
        specs["arg"] = model.enable_arg("E2", seed=seed)
    if variant in ("maf", "full"):
        specs["maf"] = dict(model.enable_maf56w(seed=seed), grid=[size//4, size//4])
    if variant == "full":
        from models.vmunet.boundary_refinement import PairwiseBoundaryRefinement, boundary_spec
        if not hasattr(model.vmunet, "maf56w") or hasattr(model.vmunet, "boundary_refinement"):
            raise RuntimeError("Boundary module requires MAF56W, and must be attached once")
        # Same implementation and seeded initialization as VMUNet.enable_boundary_refinement.
        # The repository's wrapper rejects num_classes != 9; its module itself is generic.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed + 2)
            model.vmunet.boundary_refinement = PairwiseBoundaryRefinement(
                model.vmunet.final_conv.in_channels, model.num_classes)
        specs["boundary"] = dict(boundary_spec(), classes=NUM_CLASSES,
                                 feature_grid=[size//2, size//2])
    return specs


def loss_with_modules(model, image, target, specs):
    if not specs:
        pred = model(image)
        return ce_present_dice_loss(pred, target), {}
    from arg_losses import auxiliary_losses
    aux = model(image, return_aux=True)
    expected = {"logits", "semantic_logits", "presence_logits", "diagnostics"}
    if "maf" in specs:
        expected.add("maf56w")
    if "boundary" in specs:
        expected.add("boundary")
    if not isinstance(aux, dict) or set(aux) != expected:
        raise RuntimeError(f"Expected auxiliary outputs {expected}; got {list(aux) if isinstance(aux, dict) else type(aux)}")
    pred = aux["logits"]
    if pred.shape != (target.shape[0], NUM_CLASSES, *target.shape[1:]):
        raise RuntimeError(f"Incorrect main output shape: {pred.shape}")
    if aux["semantic_logits"].shape != (target.shape[0], NUM_CLASSES, target.shape[-2]//16, target.shape[-1]//16):
        raise RuntimeError(f"Incorrect ARG semantic shape {aux['semantic_logits'].shape}")
    if aux["presence_logits"].shape != (target.shape[0], NUM_CLASSES - 1):
        raise RuntimeError("Incorrect ARG presence shape")
    main = ce_present_dice_loss(pred, target)
    semantic, presence = auxiliary_losses(aux["semantic_logits"], aux["presence_logits"], target)
    seg = main
    parts = {"main": main.detach(), "semantic": semantic.detach(), "presence": presence.detach()}
    if "boundary" in specs:
        from boundary_training import direction_loss
        b = aux["boundary"]
        if b["coarse_logits"].shape != pred.shape or b["pair"].shape != (target.shape[0], 2, *target.shape[1:]):
            raise RuntimeError("Invalid boundary outputs")
        coarse = ce_present_dice_loss(b["coarse_logits"], target)
        direction = direction_loss(pred, b, target)
        w = specs["boundary"]["coarse_loss_weight"]
        seg = (main + w * coarse) / (1 + w) + specs["boundary"]["direction_loss_weight"] * direction
        parts.update(coarse=coarse.detach(), direction=direction.detach())
    loss = seg + specs["arg"]["lambda_semantic"] * semantic + specs["arg"]["lambda_presence"] * presence
    return loss, parts


def audit_groups(model, specs):
    """Forward calls and gradient presence for the actual repository modules."""
    names = []
    if "arg" in specs:
        from models.vmunet.arg_vss import required_arg_modules
        names += required_arg_modules("E2")
    if "maf" in specs:
        from models.vmunet.maf56w import required_fusion_modules
        names += required_fusion_modules()
    if "boundary" in specs:
        from models.vmunet.boundary_refinement import required_boundary_modules
        names += required_boundary_modules()
    modules = dict(model.named_modules())
    calls = dict.fromkeys(names, 0)
    handles = []
    for name in names:
        if name not in modules:
            raise RuntimeError(f"Missing required module: {name}")
        def count(_m, _i, _o, name=name):
            calls[name] += 1
        handles.append(modules[name].register_forward_hook(count))
    return modules, calls, handles


def audit_step(modules, calls, step, out):
    rows = []
    for name, count in calls.items():
        grads = [p.grad.detach().float() for p in modules[name].parameters() if p.grad is not None]
        finite = all(bool(torch.isfinite(g).all().item()) for g in grads)
        norm = sum(float(g.square().sum().item()) for g in grads)**0.5
        if count == 0 or not grads:
            raise RuntimeError(f"Audit failed: {name}, calls={count}, grad_tensors={len(grads)}")
        rows.append(dict(update=step, module=name, calls=count, grad_tensors=len(grads), grad_l2=norm, finite=finite))
        calls[name] = 0
    path = out / "module_audit_word.csv"
    if rows:
        with path.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if f.tell() == 0:
                w.writeheader()
            w.writerows(rows)
        print(f"[AUDIT] update={step}: all {len(rows)} module paths called; gradient norms saved", flush=True)
        if not all(r["finite"] for r in rows):
            print("[AUDIT WARNING] Non-finite gradient; AMP may skip this update. Inspect CSV.", flush=True)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="ARG/MAF/IBR WORD adapter")
    ap.add_argument("--mode", choices=("train", "val", "test"), default="train")
    ap.add_argument("--data-root", default="./data/WORD/processed")
    ap.add_argument("--output", default="./results/vmunet_word_boundary")
    ap.add_argument("--pretrained", default="./pre_trained_weights/vmamba_small_e238_ema.pth")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--variant", choices=("baseline", "arg", "maf", "full"), default="full")
    ap.add_argument("--init-from-baseline", default="", help="Load 17-class WORD baseline before attaching modules")
    ap.add_argument("--smoke-test", action="store_true", help="3 training updates only, no checkpoint or validation")
    ap.add_argument("--init-from", default="", help="Load old best.pt MODEL ONLY, start fresh AdamW")
    ap.add_argument("--resume", default="", help="Resume an earlier run of THIS script (incl AdamW state)")
    ap.add_argument("--checkpoint", default="", help="Required for --mode val/test")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--steps-per-epoch", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--accum-steps", type=int, default=2)
    ap.add_argument("--input-size", type=int, default=512)
    ap.add_argument("--eval-batch", type=int, default=2)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--val-interval", type=int, default=10)
    ap.add_argument("--save-interval", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr", type=float, default=1e-6)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=5.0)
    ap.add_argument("--class-prob", type=float, default=0.50)
    ap.add_argument("--foreground-prob", type=float, default=0.25)
    ap.add_argument("--min-class-pixels", type=int, default=12)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--save-predictions", action="store_true")
    ap.add_argument("--audit-relations", action="store_true",
                    help="Log slice-weighted ARG diagnostics and directed relations each epoch")
    args = ap.parse_args()
    if args.audit_relations and (args.mode != "train" or args.variant == "baseline"):
        ap.error("--audit-relations requires training with ARG")

    if not torch.cuda.is_available():
        raise RuntimeError("VM-UNet requires compatible NVIDIA CUDA")
    if sum(bool(x) for x in (args.init_from, args.init_from_baseline, args.resume)) > 1:
        raise ValueError("Choose only one initialization or resume option")
    if args.mode != "train" and (args.init_from or args.init_from_baseline or args.resume or args.smoke_test):
        raise ValueError("Evaluation accepts only --checkpoint, not training initialization flags")
    if args.mode == "train" and args.checkpoint:
        raise ValueError("Use --init-from or --resume for training")
    if args.input_size % 32 or args.input_size < 32:
        raise ValueError("input-size must be a positive multiple of 32")
    if args.smoke_test:
        if args.resume:
            raise ValueError("Smoke test must not resume a formal run")
        args.epochs, args.steps_per_epoch = 1, 3
    if min(args.val_interval, args.save_interval, args.eval_batch) < 1:
        raise ValueError("Invalid interval or eval batch")
    if (args.epochs < 1 or args.steps_per_epoch < 1 or args.batch_size < 1 or
        args.accum_steps < 1 or args.input_size < 32 or args.warmup_epochs < 0):
        raise ValueError("Invalid positive training sizes/epochs or warmup")
    seed_everything(args.seed)
    device = torch.device("cuda:0")
    manifest = read_manifest(Path(args.data_root) / "manifest.json")
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "train" and not args.resume and any((out / n).exists() for n in ("best.pt", "last.pt")):
        raise FileExistsError(f"Use a new output directory: {out}")
    model = build_model(None if (args.no_pretrained or args.init_from or args.init_from_baseline or args.resume or args.checkpoint)
                        else args.pretrained)
    init_sha = None
    if args.init_from_baseline:
        saved = torch.load(args.init_from_baseline, map_location="cpu")
        if saved.get("args", {}).get("input_size", args.input_size) != args.input_size:
            raise ValueError("Baseline input size differs from requested WORD input")
        model.load_state_dict(saved["model"] if "model" in saved else saved, strict=True)
        init_sha = file_sha(args.init_from_baseline)
        del saved
        print(f"[INIT] Strictly loaded 17-class WORD baseline before module attachment; sha256={init_sha}", flush=True)
    specs = attach_modules(model, args.variant, args.seed, args.input_size)
    print("[ACTIVE_MODULES] " + json.dumps(specs), flush=True)
    model = model.to(device)

    if args.mode != "train":
        if not args.checkpoint:
            raise ValueError("--checkpoint is required for val/test")
        saved = torch.load(args.checkpoint, map_location="cpu")
        saved_args = saved.get("args", {})
        if saved_args.get("variant", "baseline") != args.variant or saved_args.get("input_size", args.input_size) != args.input_size:
            raise ValueError("Checkpoint variant/input_size mismatch")
        model.load_state_dict(saved["model"] if "model" in saved else saved, strict=True)
        stats = evaluate(model, manifest["splits"][args.mode], args.input_size,
                         args.eval_batch, device, out, args.mode, args.save_predictions)
        (out / f"{args.mode}_summary.json").write_text(json.dumps(stats, indent=2))
        return

    if args.init_from:
        saved = torch.load(args.init_from, map_location="cpu")
        model.load_state_dict(saved["model"] if "model" in saved else saved, strict=True)
        print(f"[INIT] Loaded model weights from {args.init_from}; NEW AdamW & schedule", flush=True)

    eff_batch = args.batch_size * args.accum_steps
    index_path = Path(args.data_root) / f"class_slice_index_min{args.min_class_pixels}.json"
    class_pools = build_class_slice_index(manifest["splits"]["train"], index_path,
                                          min_pixels=args.min_class_pixels)
    ds = WordAdaptiveSlices(manifest["splits"]["train"],
                            args.steps_per_epoch * eff_batch, args.input_size,
                            class_pools, args.class_prob, args.foreground_prob,
                            augment=not args.no_augment)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True, drop_last=True,
                        worker_init_fn=worker_init_fn,
                        persistent_workers=args.num_workers > 0)
    optimizer = torch.optim.AdamW(adamw_groups(model, args.weight_decay),
                                  lr=args.lr, betas=(0.9, 0.999))
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    start_epoch, best_dice = 1, -1.0
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu")
        for key in ("variant", "input_size", "epochs", "steps_per_epoch", "batch_size", "accum_steps", "lr", "min_lr", "warmup_epochs", "seed", "class_prob", "foreground_prob", "min_class_pixels", "no_augment", "weight_decay", "grad_clip", "amp"):
            if saved.get("args", {}).get(key) != getattr(args, key):
                raise ValueError(f"Resume protocol differs for {key}; use --init-from for a new stage")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch = int(saved["epoch"]) + 1
        best_dice = float(saved.get("best_val_dice", -1))
        print(f"[RESUME] Epoch {start_epoch-1}; best val DSC={best_dice:.5f}", flush=True)
    config = vars(args).copy()
    config.update({"effective_batch": eff_batch, "model": args.variant,
                   "module_specs": specs, "baseline_init_sha256": init_sha,
                   "classes": NUM_CLASSES, "sampling": "organ-balanced 2D axial slices",
                   "loss": "CE + present-foreground-only Dice",
                   "selection": "20 val cases, not test cases"})
    (out / "config_word_boundary.json").write_text(json.dumps(config, indent=2))
    modules, calls, handles = audit_groups(model, specs)
    monitor = None
    if args.audit_relations:
        from relation_audit import RelationAudit
        monitor = RelationAudit(model)
    updates = 0
    print(f"[TRAIN] {len(ds.all_slices)} train slices, {args.epochs} epochs, "
          f"{args.steps_per_epoch} optimizer steps/epoch, batch={args.batch_size}x{args.accum_steps}, "
          f"size={args.input_size}", flush=True)
    for epoch in range(start_epoch, args.epochs + 1):
        if monitor is not None:
            monitor.start()
        t0 = time.time()
        model.train()
        lr = cosine_warmup(epoch, args.epochs, args.warmup_epochs, args.lr, args.min_lr)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        epoch_loss = 0.0
        epoch_parts = {}
        for step, (im, gt) in enumerate(loader, 1):
            im = im.to(device, non_blocking=True)
            gt = gt.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=args.amp):
                loss, parts = loss_with_modules(model, im, gt, specs)
            if monitor is not None:
                monitor.flush()
            if not torch.isfinite(loss).item():
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}")
            for name, value in parts.items():
                epoch_parts[name] = epoch_parts.get(name, 0.) + float(value.item())
            scaler.scale(loss / args.accum_steps).backward()
            if step % args.accum_steps == 0:
                updates += 1
                if args.grad_clip > 0 or (handles and updates <= 3):
                    scaler.unscale_(optimizer)
                if handles and updates <= 3:
                    audit_step(modules, calls, updates, out)
                    if updates == 3:
                        for handle in handles:
                            handle.remove()
                        handles = []
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if args.smoke_test and updates >= 3:
                    if monitor is not None:
                        monitor.stop()
                        monitor.save(out, epoch, "smoke")
                    model.eval()
                    with torch.no_grad():
                        logits = model(im[:1])
                        if not isinstance(logits, torch.Tensor) or logits.shape != (1, NUM_CLASSES, args.input_size, args.input_size) or not torch.isfinite(logits).all().item():
                            raise RuntimeError("Single-output inference smoke check failed")
                    print("[SMOKE PASS] Forward/backward and single-output inference completed; 3 optimizer-step attempts. Inspect audit CSV for finite nonzero gradients. No checkpoint saved.", flush=True)
                    return
            epoch_loss += loss.item()
            if step % (20 * args.accum_steps) == 0:
                print(f"[PROGRESS] epoch={epoch}/{args.epochs} optimizer_step={step//args.accum_steps}/{args.steps_per_epoch} loss={loss.item():.5f} scaler={scaler.get_scale():.1f} elapsed={time.time()-t0:.1f}s", flush=True)
        print(f"[epoch {epoch:04}/{args.epochs}] loss={epoch_loss/len(loader):.5f} "
              f"lr={lr:.7f} sec={time.time()-t0:.1f}", flush=True)
        if epoch_parts:
            print("[LOSSES] " + " ".join(f"{k}={v/len(loader):.5f}" for k, v in epoch_parts.items()), flush=True)
        if monitor is not None:
            monitor.stop()
            monitor.save(out, epoch, "train")
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            stats = evaluate(model, manifest["splits"]["val"], args.input_size,
                             args.eval_batch, device, out, "val", False)
            (out / "val_summary.json").write_text(json.dumps(dict(stats, epoch=epoch), indent=2))
            if stats["mean_dice"] > best_dice:
                (out / "best_val_summary.json").write_text(json.dumps(dict(stats, epoch=epoch), indent=2))
                best_dice = stats["mean_dice"]
                save_checkpoint(out / "best.pt", model, optimizer, epoch, best_dice, args)
                print(f"[BEST] epoch={epoch} val DSC={best_dice*100:.2f}%", flush=True)
        if epoch % args.save_interval == 0 or epoch == args.epochs:
            save_checkpoint(out / "last.pt", model, optimizer, epoch, best_dice, args)
    for handle in handles:
        handle.remove()
    print("[DONE] Select by validation. Run held-out TEST only for final evaluation.", flush=True)


if __name__ == "__main__":
    main()
