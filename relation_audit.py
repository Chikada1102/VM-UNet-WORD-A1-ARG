"""Read-only ARG E2 monitoring. No labels enter the relation calculation."""
import argparse
import csv
from pathlib import Path
import torch
from models.vmunet.arg_vss import ARG_NAME
from train_word import CLASS_NAMES, build_model, infer_volume, read_manifest, seed_everything


def append(path, rows):
    fresh = not path.exists() or not path.stat().st_size
    with path.open('a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        if fresh:
            writer.writeheader()
        writer.writerows(rows)


class RelationAudit:
    def __init__(self, model):
        self.module = dict(model.named_modules())[ARG_NAME]
        self.pending = []
        self.sums = {}
        self.count = 0

    def start(self):
        original = self.module.relation_fields

        def capture(*args, **kwargs):
            fields = original(*args, **kwargs)
            self.add('matrix', fields['relation'])
            return fields

        def remember(module, inputs, output):
            # The parent scan fills delta_b_ratio and delta_c_ratio later.
            self.pending.append(output['diagnostics'])

        self.module.relation_fields = capture
        self.handle = self.module.register_forward_hook(remember)
        return self

    __enter__ = start

    def add(self, key, value):
        self.sums[key] = self.sums.get(key, 0) + value.detach().double().sum(0)

    def flush(self):
        for diag in self.pending:
            self.count += len(diag['presence_mean'])
            for name, value in diag.items():
                self.add(name, value)
        self.pending.clear()

    def __exit__(self, *args):
        self.stop()

    def stop(self):
        self.handle.remove()
        del self.module.relation_fields
        self.flush()

    def save(self, folder, epoch, source, **extra):
        self.flush()
        if not self.count or not all(torch.isfinite(x).all() for x in self.sums.values()):
            raise ValueError('Empty or non-finite ARG diagnostics')
        meta = dict(source=source, epoch=epoch, slices=self.count)
        matrix = (self.sums['matrix'] / self.count).cpu().tolist()
        names = CLASS_NAMES[1:]
        assert len(matrix) == len(names) == 16
        edges = [dict(meta, query=q, key=k, mean_weight=matrix[i][j])
                 for i, q in enumerate(names) for j, k in enumerate(names)]
        stats = {k: float(v / self.count) for k, v in self.sums.items() if k != 'matrix'}
        append(folder/'arg_relations.csv', edges)
        append(folder/'arg_epoch.csv', [dict(meta, **stats, **extra)])
        self.count = 0
        self.sums.clear()


def replay(args):
    import numpy as np
    import h5py
    from train_word_boundary import attach_modules
    cases = read_manifest(args.manifest)['splits']['val']
    assert len(cases) == len({item['case'] for item in cases}) == 20
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ['best.pt', 'last.pt']:
        state = torch.load(args.weights/name, map_location='cpu')
        cfg = state['args']
        assert cfg['variant'] == 'arg' and cfg['input_size'] == 512
        seed_everything(cfg['seed'])
        model = build_model(None)
        attach_modules(model, 'arg', cfg['seed'], cfg['input_size'])
        model.load_state_dict(state['model'], strict=True)
        model.cuda().eval()
        scores = []
        with torch.no_grad(), RelationAudit(model) as audit:
            for i, item in enumerate(cases, 1):
                pred, _ = infer_volume(model, item['h5'], 512, cfg['eval_batch'], 'cuda')
                audit.flush()
                with h5py.File(item['h5'], 'r') as f:
                    gt = np.asarray(f['label'], dtype=np.uint8)
                assert pred.shape == gt.shape
                counts = np.zeros((17,17), dtype=np.int64)
                for j in range(0, len(gt), 8):
                    ids = gt[j:j+8].astype(np.int16)*17 + pred[j:j+8]
                    counts += np.bincount(ids.ravel(), minlength=289).reshape(17,17)
                denom = (counts.sum(0) + counts.sum(1))[1:]
                scores.extend(2*counts.diagonal()[1:]/np.maximum(1, denom))
                print(name, i, audit.count, flush=True)
        audit.save(args.output, state['epoch'], 'validation_replay', checkpoint=name,
                   cases=len(cases), mean_dice=float(np.mean(scores)))
        del model, state


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, default=Path('data/WORD/processed/manifest.json'))
    parser.add_argument('--weights', type=Path, default=Path('runs/arg'))
    parser.add_argument('--output', type=Path, default=Path('runs/replay'))
    replay(parser.parse_args())
