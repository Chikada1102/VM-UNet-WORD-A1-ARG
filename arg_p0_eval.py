#!/usr/bin/env python3
"""P0: inference-only B/C attribution on the official WORD validation set.

Run from the repository root. Loads trusted local best.pt checkpoints; no
training, optimizer, test data, model-file edits or model-weight writes.
Reference: A1 epoch 280; ARG E2 epoch 290; 512 input, eval_batch=2.
The existing infer_volume and _metrics routines are reused unchanged.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from contextlib import contextmanager

MODES = {"P0-BC": (1, 1), "P0-B": (1, 0), "P0-C": (0, 1), "P0-N": (0, 0)}
ARG_REFERENCE = dict(epoch=290, mean_dice=0.8557809162259534,
                     mean_hd95_mm=12.077850762464532)
ARG_SHA256 = "1d74d8354107aa180c73d0a0c6ccfde53a4131f04fd80863e5f3a9d15decc48e"
NCLS, SIZE = 17, 512


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise RuntimeError("Empty output: " + str(path))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def div(a, b):
    return float(a / b) if b else None


def rms_ratio(delta_energy, base_energy, count):
    if not count:
        return None
    return math.sqrt(delta_energy / count) / (math.sqrt(base_energy / count) + 1e-6)


def spatial_energy(x, h, w):
    """B,4,N,HW -> B,H,W, undo each SS2D direction before averaging squares."""
    if x.ndim != 4 or x.shape[1] != 4 or x.shape[-1] != h*w:
        raise RuntimeError("Unexpected scan tensor shape: " + str(tuple(x.shape)))
    y = x.detach().float().square().mean(2)
    b = y.shape[0]
    return (y[:, 0].reshape(b, h, w)
            + y[:, 1].reshape(b, w, h).transpose(1, 2)
            + y[:, 2].flip(-1).reshape(b, h, w)
            + y[:, 3].flip(-1).reshape(b, w, h).transpose(1, 2)) * 0.25


class Capture:
    """Transient wrappers. Ground truth is not accessed anywhere in forward."""
    def __init__(self, attention, scales, audit=False):
        self.attn = attention
        self.module = attention.arg
        self.scales = scales
        self.audit = audit
        self.records = []
        self.calls = self.slices = 0
        self.max_db = self.max_dc = 0.0
        self.pending = None

    def __enter__(self):
        if self.module.mode != "E2":
            raise RuntimeError("P0 expects ARG E2")
        self.original_scan = self.attn._arg_scan_parameters
        self.original_fields = self.module.relation_fields
        if "_arg_scan_parameters" in self.attn.__dict__ or "relation_fields" in self.module.__dict__:
            raise RuntimeError("Unexpected pre-existing instance wrapper")

        def fields(v, probabilities, confidence):
            output = self.original_fields(v, probabilities, confidence)
            if self.pending is not None:
                raise RuntimeError("ARG fields captured twice before scan")
            if self.audit:
                prob = probabilities.detach().float()
                top = prob.topk(2, dim=1).values
                self.pending = {
                    "relation": output["relation"].detach(),
                    "presence": confidence.detach(),
                    "write": output["rho_b"].detach()[:, 0],
                    "read": output["rho_c"].detach()[:, 0],
                    "fg_prob": 1 - prob[:, 0],
                    "margin": top[:, 0]-top[:, 1],
                }
            return output

        def scan(Bs, Cs, arg_output):
            if arg_output is None or "delta_B" not in arg_output or "delta_C" not in arg_output:
                raise RuntimeError("ARG feedback was bypassed")
            import torch
            db, dc = arg_output["delta_B"], arg_output["delta_C"]
            if db.shape != Bs.shape or dc.shape != Cs.shape:
                raise RuntimeError("ARG/scan shape mismatch")
            if not torch.isfinite(db).all().item() or not torch.isfinite(dc).all().item():
                raise FloatingPointError("Non-finite original ARG feedback")
            sb, sc = self.scales
            # For BC pass precisely the original tensors through unchanged.
            db_eff = db if sb == 1 else torch.zeros_like(db)
            dc_eff = dc if sc == 1 else torch.zeros_like(dc)
            effective = dict(arg_output, delta_B=db_eff, delta_C=dc_eff)
            out_b, out_c = self.original_scan(Bs, Cs, effective)
            if self.calls == 0:
                if sb == 0 and not torch.equal(out_b, Bs):
                    raise RuntimeError("B disable check failed")
                if sc == 0 and not torch.equal(out_c, Cs):
                    raise RuntimeError("C disable check failed")
            self.max_db = max(self.max_db, float(db_eff.detach().abs().max().item()))
            self.max_dc = max(self.max_dc, float(dc_eff.detach().abs().max().item()))
            self.calls += 1
            self.slices += int(Bs.shape[0])
            if self.audit:
                if self.pending is None:
                    raise RuntimeError("Missing relation field capture")
                record = self.pending
                h, w = record["write"].shape[-2:]
                record.update(b_base=spatial_energy(Bs, h, w),
                              b_delta=spatial_energy(db_eff, h, w),
                              c_base=spatial_energy(Cs, h, w),
                              c_delta=spatial_energy(dc_eff, h, w))
                self.records.append({k: v.detach().float().cpu().numpy()
                                     for k, v in record.items()})
                self.pending = None
            return out_b, out_c

        # Static method overridden on this one instance, not on its class.
        self.attn._arg_scan_parameters = scan
        if self.audit:
            self.module.relation_fields = fields
        return self

    def __exit__(self, *exc):
        del self.attn._arg_scan_parameters
        if self.audit:
            del self.module.relation_fields
        return False

    def take_records(self):
        records, self.records = self.records, []
        return records

    def info(self, require_nonzero=True):
        if not self.calls or not self.slices:
            raise RuntimeError("No ARG scan calls")
        for scale, peak in zip(self.scales, (self.max_db, self.max_dc)):
            if (scale == 0 and peak != 0) or (require_nonzero and scale == 1 and peak <= 0):
                raise RuntimeError("ARG effective feedback check failed")
        return dict(scale_B=self.scales[0], scale_C=self.scales[1],
                    scan_calls=self.calls, slices=self.slices,
                    effective_delta_B_max_abs=self.max_db,
                    effective_delta_C_max_abs=self.max_dc)


class ConditionalAudit:
    """All thresholds are for offline diagnostics ONLY, never modify prediction."""
    def __init__(self, names):
        import numpy as np
        self.names = names
        self.slices = 0
        self.tp = np.zeros(16, dtype=np.int64)
        self.fp = self.tp.copy()
        self.fn = self.tp.copy()
        self.tn = self.tp.copy()
        self.prob_sum = np.zeros(16, dtype=np.float64)
        self.true_present = self.tp.copy()
        self.query_count = self.tp.copy()
        self.both_count = np.zeros((16, 16), dtype=np.int64)
        self.all_relation = np.zeros((16, 16), dtype=np.float64)
        self.query_relation = self.all_relation.copy()
        self.both_relation = self.all_relation.copy()
        self.region = {}
        self.organ = {}

    def accumulate(self, table, name, mask, rec):
        import numpy as np
        count = int(mask.sum())
        if name not in table:
            table[name] = np.zeros(7, dtype=np.float64)
        if count:
            table[name] += [count] + [
                float(rec[key][mask].sum(dtype=np.float64))
                for key in ("write", "read", "b_base", "b_delta", "c_base", "c_delta")]

    def consume(self, records, gt):
        import numpy as np
        import torch
        import torch.nn.functional as F
        offset = 0
        for rec in records:
            b, h, w = rec["write"].shape
            truth = np.asarray(gt[offset:offset+b])
            if truth.shape[0] != b:
                raise RuntimeError("Diagnostic slice count exceeds label count")
            offset += b
            if truth.size == 0 or int(truth.max()) >= NCLS:
                raise RuntimeError("Invalid validation labels")
            # Presence uses original labels; the spatial diagnostic uses
            # nearest-resized labels, then exact occupancy of feature cells.
            present = np.stack([(truth == c).any(axis=(1, 2)) for c in range(1, NCLS)], 1)
            pred_present = rec["presence"] >= 0.5
            self.tp += (present & pred_present).sum(0)
            self.fp += (~present & pred_present).sum(0)
            self.fn += (present & ~pred_present).sum(0)
            self.tn += (~present & ~pred_present).sum(0)
            self.true_present += present.sum(0)
            self.prob_sum += rec["presence"].sum(0, dtype=np.float64)
            matrix = rec["relation"].astype(np.float64)
            both = present[:, :, None] & present[:, None, :]
            self.all_relation += matrix.sum(0)
            self.query_relation += (matrix*present[:, :, None]).sum(0)
            self.query_count += present.sum(0)
            self.both_relation += (matrix*both).sum(0)
            self.both_count += both.sum(0)
            self.slices += b
            if truth.shape[-2:] != (SIZE, SIZE):
                truth = F.interpolate(torch.from_numpy(truth[:, None].copy()).float(),
                                      size=(SIZE, SIZE), mode="nearest")[:, 0].byte().numpy()
            if SIZE % h or SIZE % w:
                raise RuntimeError("Invalid ARG feature resolution")
            # Mixed cells proxy for local boundaries; may overlap several organs.
            sh, sw = SIZE//h, SIZE//w
            def occ(c):
                return (truth == c).reshape(b, h, sh, w, sw).sum(axis=(2, 4))
            background = occ(0)
            fg = background < sh*sw
            homogeneous = background == sh*sw
            for c in range(1, NCLS):
                count = occ(c)
                self.accumulate(self.organ, self.names[c], count > 0, rec)
                homogeneous |= count == sh*sw
            mixed = fg & ~homogeneous
            ambiguous = (rec["fg_prob"] >= 0.1) & (rec["margin"] <= 0.2)
            masks = dict(all_cells=np.ones_like(fg, dtype=bool),
                         gt_foreground=fg, gt_mixed_boundary_proxy=mixed,
                         prediction_ambiguous=ambiguous,
                         gt_foreground_and_ambiguous=fg & ambiguous,
                         gt_background_only=~fg)
            for name, mask in masks.items():
                self.accumulate(self.region, name, mask, rec)
        if offset != len(gt):
            raise RuntimeError("Not all validation slices were captured")

    def export(self, folder):
        if not self.slices:
            raise RuntimeError("Empty audit")
        presence_rows, edge_rows = [], []
        for i, q in enumerate(self.names[1:]):
            tp, fp, fn, tn = [int(x[i]) for x in (self.tp, self.fp, self.fn, self.tn)]
            presence_rows.append(dict(organ=q, true_present_slices=int(self.true_present[i]),
                total_slices=self.slices, threshold=0.5, tp=tp, fp=fp, fn=fn, tn=tn,
                accuracy=div(tp+tn, tp+fp+fn+tn), precision=div(tp, tp+fp),
                recall=div(tp, tp+fn), mean_predicted_presence=div(self.prob_sum[i], self.slices)))
            for j, key in enumerate(self.names[1:]):
                edge_rows.append(dict(query=q, key=key, all_slices=self.slices,
                    query_present_slices=int(self.query_count[i]),
                    both_present_slices=int(self.both_count[i,j]),
                    mean_weight_all=div(self.all_relation[i,j], self.slices),
                    mean_weight_query_present=div(self.query_relation[i,j], self.query_count[i]),
                    mean_weight_both_present=div(self.both_relation[i,j], self.both_count[i,j])))
        write_csv(folder/"arg_presence_by_organ.csv", presence_rows)
        write_csv(folder/"arg_relations_cooccurrence.csv", edge_rows)
        for filename, table, key in (("arg_region_feedback.csv", self.region, "region"),
                                     ("arg_class_feedback.csv", self.organ, "organ")):
            rows = []
            for name, values in table.items():
                n, w, r, bb, db, bc, dc = values
                rows.append({key: name, "cells": int(n),
                    "mean_write_gate": div(w,n), "mean_read_gate": div(r,n),
                    "delta_b_region_rms_ratio": rms_ratio(db,bb,n),
                    "delta_c_region_rms_ratio": rms_ratio(dc,bc,n)})
            write_csv(folder/filename, rows)


def load_model(path, is_arg, args):
    import torch
    from train_word import build_model, seed_everything
    from train_word_boundary import attach_modules
    from models.vmunet.arg_vss import ARG_NAME
    state = torch.load(str(path), map_location="cpu")
    if not isinstance(state, dict) or "model" not in state or "args" not in state:
        raise RuntimeError("Expected complete training checkpoint with model/args/epoch: " + str(path))
    cfg = state["args"]
    epoch = int(state.get("epoch", -1))
    expected = 290 if is_arg else 280
    if epoch != expected or cfg.get("input_size") != SIZE or cfg.get("seed") != 42:
        raise RuntimeError("Wrong checkpoint/config: expected epoch=%d, input_size=512, seed=42; got %s"
                           % (expected, dict({k:cfg.get(k) for k in ("input_size","seed","variant")}, epoch=epoch)))
    if is_arg and cfg.get("variant") != "arg":
        raise RuntimeError("Expected variant arg, not MAF/full")
    if not is_arg and cfg.get("variant", "baseline") != "baseline":
        raise RuntimeError("Expected A1 baseline, not ARG/MAF/full")
    seed_everything(42)
    model = build_model(None)
    if is_arg:
        attach_modules(model, "arg", 42, SIZE)
    model.load_state_dict(state["model"], strict=True)
    del state
    model.requires_grad_(False)
    model.to("cuda:0").eval()
    attention = dict(model.named_modules())[ARG_NAME.rsplit(".",1)[0]] if is_arg else None
    return model, attention


def case_confusion(pred, gt):
    import numpy as np
    conf = np.zeros((NCLS, NCLS), dtype=np.int64)
    for start in range(0, len(gt), 8):
        ids = gt[start:start+8].astype(np.int16)*NCLS + pred[start:start+8].astype(np.int16)
        conf += np.bincount(ids.ravel(), minlength=NCLS*NCLS).reshape(NCLS,NCLS)
    return conf


@contextmanager
def baseline_context():
    yield None


def evaluate_one(model, attention, mode, entries, args, out, names):
    import numpy as np
    import h5py
    from train_word import infer_volume, _metrics
    folder = out/mode
    folder.mkdir()
    is_arg = attention is not None
    diagnostics = ConditionalAudit(names) if mode == "P0-BC" else None
    cm = np.zeros((NCLS,NCLS), dtype=np.int64)
    rows, results, cases = [], [], []
    context = Capture(attention, MODES[mode], audit=diagnostics is not None) if is_arg else baseline_context()
    expected_slices = 0
    with context as cap:
        for idx, entry in enumerate(entries, 1):
            alias = "V%02d" % idx
            if not entry["labeled"]:
                raise RuntimeError("Validation label missing: " + alias)
            pred, attrs = infer_volume(model, entry["h5"], SIZE, args.eval_batch, "cuda:0")
            with h5py.File(entry["h5"],"r") as f:
                gt = np.asarray(f["label"], dtype=np.uint8)
            if pred.shape != gt.shape or gt.max() >= NCLS or pred.max() >= NCLS:
                raise RuntimeError("Invalid prediction/ground truth")
            expected_slices += len(gt)
            if diagnostics is not None:
                diagnostics.consume(cap.take_records(), gt)
            scores = np.asarray(_metrics(pred,gt,attrs["spacing"]),dtype=np.float64)
            if scores.shape != (16,2) or not np.isfinite(scores).all():
                raise RuntimeError("Invalid WORD metrics")
            results.append(scores)
            conf = case_confusion(pred, gt)
            cm += conf
            for c, (dice, hd) in enumerate(scores,1):
                tp = int(conf[c,c]); fp = int(conf[:,c].sum()-tp); fn = int(conf[c,:].sum()-tp)
                rows.append(dict(case=alias,class_id=c,organ=names[c],dice=dice,hd95_mm=hd,
                                 tp=tp,fp=fp,fn=fn,precision=div(tp,tp+fp),recall=div(tp,tp+fn)))
            d,h = scores.mean(0)
            cases.append(dict(case=alias, mean_dice=d,mean_hd95_mm=h))
            print("[%s %02d/%02d] %s DSC=%.4f%% HD95=%.4fmm" %
                  (mode,idx,len(entries),alias,100*d,h),flush=True)
    arr = np.asarray(results)
    summary = dict(mode=mode,split="val",num_cases=len(entries),num_organs=16,
                   slices=expected_slices,mean_dice=float(arr[:,:,0].mean()),
                   mean_hd95_mm=float(arr[:,:,1].mean()))
    if is_arg:
        info = cap.info()
        if info["slices"] != expected_slices:
            raise RuntimeError("ARG slices did not match evaluated volume slices")
        summary.update(info)
    else:
        summary.update(scale_B=None,scale_C=None,scan_calls=0,
                       effective_delta_B_max_abs=None,effective_delta_C_max_abs=None)
    if diagnostics is not None:
        if diagnostics.slices != expected_slices:
            raise RuntimeError("Incomplete diagnostic observations")
        diagnostics.export(folder)
    write_csv(folder/"val_metrics_per_case.csv",rows)
    write_csv(folder/"val_case_means.csv",cases)
    write_csv(folder/"val_metrics_per_organ.csv",[
        dict(class_id=c,organ=names[c],dice_mean=float(arr[:,c-1,0].mean()),
             dice_std=float(arr[:,c-1,0].std()),hd95_mm_mean=float(arr[:,c-1,1].mean()),
             hd95_mm_std=float(arr[:,c-1,1].std())) for c in range(1,NCLS)])
    write_csv(folder/"val_confusion.csv",[
        dict(gt_class=names[i],pred_class=names[j],voxels=int(cm[i,j]),
             gt_class_fraction=div(int(cm[i,j]),int(cm[i].sum())))
        for i in range(NCLS) for j in range(NCLS)])
    write_json(folder/"val_summary.json",summary)
    return summary, rows


def preflight(model, attention, entry, args):
    import h5py
    import torch
    import numpy as np
    import torch.nn.functional as F
    with h5py.File(entry["h5"],"r") as f:
        n = min(args.eval_batch, len(f["image"]))
        # Prefer a true foreground slice, for a meaningful smoke check.
        fg = entry.get("foreground_slices", [])
        start = min(int(fg[len(fg)//2]), len(f["image"])-n) if fg else 0
        x = torch.from_numpy(np.asarray(f["image"][start:start+n], dtype=np.float32)[:,None]).cuda()
        gt = np.asarray(f["label"][start:start+n], dtype=np.uint8)
    if x.shape[-2:] != (SIZE,SIZE):
        x = F.interpolate(x,size=(SIZE,SIZE),mode="bilinear",align_corners=False)
    with torch.no_grad():
        original = model(x)
        for mode, sc in MODES.items():
            with Capture(attention,sc,audit=True) as cap:
                out = model(x)
            # Numerical equivalence test uses one actual validation minibatch.
            if mode == "P0-BC" and not torch.allclose(out,original,rtol=1e-5,atol=1e-6):
                raise RuntimeError("P0-BC wrapper changed original logits")
            if out.shape != original.shape or not torch.isfinite(out).all().item():
                raise RuntimeError("P0 non-finite/wrong output")
            info=cap.info(require_nonzero=False)
            if info["slices"] != n:
                raise RuntimeError("Preflight scan/slice mismatch")
            from train_word import CLASS_NAMES
            temp = ConditionalAudit(CLASS_NAMES)
            temp.consume(cap.take_records(),gt)
            print("[PREFLIGHT] %s max logit delta vs original=%.8g, Bmax=%.8g Cmax=%.8g" %
                  (mode,(out-original).abs().max().item(),info["effective_delta_B_max_abs"],
                   info["effective_delta_C_max_abs"]),flush=True)
    print("[PREFLIGHT PASS] all four switches, logits, audit and original BC equivalence",flush=True)


def comparisons(out, summaries, data, names):
    import numpy as np
    lookup = {m:{(r["case"],r["class_id"]):r for r in rows} for m,rows in data.items()}
    modes = list(summaries)
    bc = lookup["P0-BC"]
    a1 = lookup["A1"]
    if any(set(x)!=set(bc) for x in lookup.values()):
        raise RuntimeError("Case/organ pairing mismatch")
    summary_rows, paired_rows, organ_rows = [], [], []
    for m in modes:
        s = summaries[m]
        # per-case paired means; not treating 320 organs as independent subjects
        case_deltas, case_hd_deltas = [], []
        for case in sorted({c for c,k in bc}):
            d = [100*(lookup[m][case,k]["dice"]-bc[case,k]["dice"]) for k in range(1,NCLS)]
            h = [lookup[m][case,k]["hd95_mm"]-bc[case,k]["hd95_mm"] for k in range(1,NCLS)]
            case_deltas.append(float(np.mean(d)))
            case_hd_deltas.append(float(np.mean(h)))
        summary_rows.append(dict(mode=m,val_dsc_pct=100*s["mean_dice"],
            val_hd95_mm=s["mean_hd95_mm"],
            delta_dsc_vs_BC_pp=100*(s["mean_dice"]-summaries["P0-BC"]["mean_dice"]),
            delta_hd95_vs_BC_mm=s["mean_hd95_mm"]-summaries["P0-BC"]["mean_hd95_mm"],
            delta_dsc_vs_A1_pp=100*(s["mean_dice"]-summaries["A1"]["mean_dice"]),
            delta_hd95_vs_A1_mm=s["mean_hd95_mm"]-summaries["A1"]["mean_hd95_mm"],
            cases_dsc_improved_vs_BC=sum(d>1e-10 for d in case_deltas),
            cases_hd95_improved_vs_BC=sum(h<-1e-10 for h in case_hd_deltas)))
        for k in range(1,NCLS):
            sel=[key for key in bc if key[1]==k]
            organ_rows.append(dict(mode=m,organ=names[k],
                dsc_pct=100*float(np.mean([lookup[m][x]["dice"] for x in sel])),
                delta_dsc_vs_BC_pp=100*float(np.mean([lookup[m][x]["dice"]-bc[x]["dice"] for x in sel])),
                delta_dsc_vs_A1_pp=100*float(np.mean([lookup[m][x]["dice"]-a1[x]["dice"] for x in sel])),
                hd95_mm=float(np.mean([lookup[m][x]["hd95_mm"] for x in sel])),
                delta_hd95_vs_BC_mm=float(np.mean([lookup[m][x]["hd95_mm"]-bc[x]["hd95_mm"] for x in sel]))))
        for (case,k),r in lookup[m].items():
            paired_rows.append(dict(mode=m,case=case,organ=names[k],dice=r["dice"],
                hd95_mm=r["hd95_mm"],delta_dsc_vs_BC_pp=100*(r["dice"]-bc[case,k]["dice"]),
                delta_hd95_vs_BC_mm=r["hd95_mm"]-bc[case,k]["hd95_mm"],
                delta_dsc_vs_A1_pp=100*(r["dice"]-a1[case,k]["dice"]),
                delta_hd95_vs_A1_mm=r["hd95_mm"]-a1[case,k]["hd95_mm"]))
    write_csv(out/"p0_summary.csv",summary_rows)
    write_csv(out/"p0_organ_comparison.csv",organ_rows)
    write_csv(out/"p0_case_organ_comparison.csv",paired_rows)
    # Difference of differences isolates the interaction at fixed weights.
    a,b,c,n=[summaries[m] for m in ("P0-BC","P0-B","P0-C","P0-N")]
    write_json(out/"p0_factorial.json",dict(
        b_effect_given_c_pp=100*(a["mean_dice"]-c["mean_dice"]),
        b_effect_without_c_pp=100*(b["mean_dice"]-n["mean_dice"]),
        c_effect_given_b_pp=100*(a["mean_dice"]-b["mean_dice"]),
        c_effect_without_b_pp=100*(c["mean_dice"]-n["mean_dice"]),
        interaction_dsc_pp=100*(a["mean_dice"]-b["mean_dice"]-c["mean_dice"]+n["mean_dice"]),
        note="Fixed-weight inference attribution; not independent training ablations."))
    for r in summary_rows:
        print("%s   DSC %.4f%%  HD95 %.4fmm  delta vs BC %+.4fpp" %
              (r["mode"],r["val_dsc_pct"],r["val_hd95_mm"],r["delta_dsc_vs_BC_pp"]),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arg-checkpoint",type=Path,required=True)
    parser.add_argument("--a1-checkpoint",type=Path,required=True)
    parser.add_argument("--data-root",type=Path,default=Path("data/WORD/processed"))
    parser.add_argument("--output",type=Path,default=Path("runs/arg_p0"))
    parser.add_argument("--eval-batch",type=int,default=2)
    parser.add_argument("--smoke",action="store_true",help="Test only actual validation minibatch and switch equivalence")
    parser.add_argument("--allow-arg-hash-mismatch",action="store_true",help="Explicitly allow nonpublished checkpoint bytes; metadata still checked")
    parser.add_argument("--allow-reference-mismatch",action="store_true",help="Continue if GPU replay exceeds reproduction tolerance; recorded")
    args=parser.parse_args()
    if args.eval_batch<1:
        parser.error("--eval-batch must be positive")
    import torch
    from train_word import CLASS_NAMES, read_manifest
    if not torch.cuda.is_available():
        raise RuntimeError("A compatible CUDA/selective_scan GPU is required")
    for p in (args.arg_checkpoint,args.a1_checkpoint):
        if not p.is_file():
            raise FileNotFoundError("Checkpoint not found: "+str(p))
    arg_hash=sha256(args.arg_checkpoint)
    if arg_hash!=ARG_SHA256 and not args.allow_arg_hash_mismatch:
        raise RuntimeError("ARG checkpoint SHA256 differs from published epoch-290 best.pt; check file before using --allow-arg-hash-mismatch")
    a1_hash=sha256(args.a1_checkpoint)
    manifest=read_manifest(args.data_root/"manifest.json")
    entries=manifest["splits"]["val"]
    if len(entries)!=20 or len({e["case"] for e in entries})!=20:
        raise RuntimeError("Expected exactly 20 distinct validation cases")
    expected_slices=sum(int(e["slices"]) for e in entries)
    if expected_slices!=4103:
        raise RuntimeError("Validation manifest mismatch: expected 4103 slices, got "+str(expected_slices))
    print("[P0] VAL ONLY; cases=20 slices=%d; no training; GPU=%s" %
          (expected_slices,torch.cuda.get_device_name(0)),flush=True)
    if not args.smoke:
        args.output.mkdir(parents=True,exist_ok=False)
        write_json(args.output/"p0_config.json",dict(split="val",input_size=SIZE,seed=42,
            eval_batch=args.eval_batch,validation_cases=20,validation_slices=expected_slices,
            manifest_sha256=sha256(args.data_root/"manifest.json"),
            arg_sha256=arg_hash,a1_sha256=a1_hash,arg_hash_matches=arg_hash==ARG_SHA256,
            mode_scales=MODES,allow_reference_mismatch=args.allow_reference_mismatch,
            ambiguous_definition="foreground_probability >= 0.1 and top1-top2 margin <= 0.2",
            boundary_definition="mixed-class feature cells touching ground-truth foreground",
            note="All diagnostic thresholds affect audit only. Labels enter evaluation after prediction."))
    # P0-BC first: validate reproduction before any other attribution run.
    model,attention=load_model(args.arg_checkpoint,True,args)
    preflight(model,attention,entries[0],args)
    if args.smoke:
        del model,attention
        torch.cuda.empty_cache()
        baseline, _ = load_model(args.a1_checkpoint,False,args)
        del baseline
        print("[SMOKE PASS] baseline checkpoint strict-load also passed; no metric files written.",flush=True)
        return
    summary,data={},{}
    for mode in MODES:
        s,r=evaluate_one(model,attention,mode,entries,args,args.output,CLASS_NAMES)
        summary[mode],data[mode]=s,r
        if mode=="P0-BC":
            dd=s["mean_dice"]-ARG_REFERENCE["mean_dice"]
            dh=s["mean_hd95_mm"]-ARG_REFERENCE["mean_hd95_mm"]
            ok=abs(dd)<=0.0001 and abs(dh)<=0.05
            write_json(args.output/"p0_reference_check.json",dict(
                expected=ARG_REFERENCE,observed=s,delta_dsc_pp=100*dd,
                delta_hd95_mm=dh,tolerance_dsc_pp=0.01,tolerance_hd95_mm=0.05,
                passed=ok,override=args.allow_reference_mismatch))
            print("[REFERENCE] DSC delta %.5fpp, HD95 delta %.5fmm, pass=%s"%
                  (100*dd,dh,ok),flush=True)
            if not ok and not args.allow_reference_mismatch:
                raise RuntimeError("BC replay mismatch; stop, inspect reference check, do not interpret ablations")
    del model,attention
    torch.cuda.empty_cache()
    baseline,_=load_model(args.a1_checkpoint,False,args)
    summary["A1"],data["A1"]=evaluate_one(baseline,None,"A1",entries,args,args.output,CLASS_NAMES)
    del baseline
    # A1 published validation number is rounded; warn if replay differs by >0.05 pp.
    a1_delta_pp=100*summary["A1"]["mean_dice"]-85.63
    write_json(args.output/"p0_a1_reference_check.json",dict(published_rounded_val_dsc_pct=85.63,
        observed_val_dsc_pct=100*summary["A1"]["mean_dice"],delta_pp=a1_delta_pp,
        passed=abs(a1_delta_pp)<=0.05, tolerance_pp=0.05))
    if abs(a1_delta_pp)>0.05 and not args.allow_reference_mismatch:
        raise RuntimeError("A1 replay mismatch; inspect p0_a1_reference_check.json before comparison")
    comparisons(args.output,summary,data,CLASS_NAMES)
    write_json(args.output/"p0_complete.json",dict(status="complete",split="val",modes=list(summary),
                                               num_cases=20,num_organs=16))
    print("[P0 COMPLETE] "+str(args.output/"p0_summary.csv"),flush=True)


if __name__=="__main__":
    main()
