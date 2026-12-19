"""Check the published WORD tables without data, torch or checkpoints."""
import csv
import json
import math
from itertools import product
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "results"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def close(x, y, tol=1e-10):
    if not math.isclose(float(x), float(y), abs_tol=tol, rel_tol=0):
        raise ValueError((x, y))


def check_cases(model, split, prefix, size):
    directory = ROOT / model
    data = rows(directory / (split + "_metrics_per_case.csv"))
    organs = rows(directory / (split + "_metrics_per_organ.csv"))
    summary = json.loads((directory / (split + "_summary.json")).read_text())
    ids = {f"{prefix}{i:02}" for i in range(1, size + 1)}
    labels = {(r["class_id"], r["organ"]) for r in organs}
    assert len(labels) == 16 and len(data) == size * 16
    assert {(r["case"], (r["class_id"], r["organ"])) for r in data} == set(product(ids, labels))
    for metric in ("dice", "hd95_mm"):
        close(mean(float(r[metric]) for r in data), summary["mean_" + metric])
        for organ in organs:
            close(mean(float(r[metric]) for r in data if r["organ"] == organ["organ"]),
                  organ[metric + "_mean"])
    return {c: [mean(float(r[m]) for r in data if r["case"] == c)
                for m in ("dice", "hd95_mm")] for c in ids}


def main():
    a = check_cases("baseline", "test", "T", 30)
    b = check_cases("arg", "test", "T", 30)
    check_cases("arg", "val", "V", 20)
    pairs = rows(ROOT / "test_case_comparison.csv")
    assert len(pairs) == 30 and {r["case"] for r in pairs} == set(a)
    for r in pairs:
        x, y = a[r["case"]], b[r["case"]]
        for i, metric, delta, scale in [(0, "dice", "delta_dice_pp", 100),
                                        (1, "hd95_mm", "delta_hd95_mm", 1)]:
            close(x[i], r["a1_" + metric])
            close(y[i], r["arg_" + metric])
            close((y[i] - x[i]) * scale, r[delta])

    folder = ROOT / "arg"
    names = {r["organ"] for r in rows(folder / "val_metrics_per_organ.csv")}
    stats = rows(folder / "replay/arg_epoch.csv")
    edges = rows(folder / "replay/arg_relations.csv")
    assert len(stats) == 2 and len(edges) == 512
    for r, prefix in zip(stats, ["best_", ""]):
        summary = json.loads((folder / (prefix + "val_summary.json")).read_text())
        assert int(r["epoch"]) == summary["epoch"] and int(r["cases"]) == 20
        assert r["source"] == "validation_replay" and int(r["slices"]) == 4103
        assert all(math.isfinite(float(v)) for k, v in r.items() if k not in ("source", "checkpoint"))
        close(r["mean_dice"], summary["mean_dice"])
        selected = [e for e in edges if e["epoch"] == r["epoch"]]
        assert {(e["query"], e["key"]) for e in selected} == set(product(names, names))
        assert all(0 <= float(e["mean_weight"]) <= 1 for e in selected)
        close(sum(float(e["mean_weight"]) for e in selected if e["query"] != e["key"]) / 16,
              r["relation_offdiag"], 1e-6)
    print("OK: 1280 case-organ scores, 30 paired cases, 2 validation replays, 512 relations")


if __name__ == "__main__":
    main()
