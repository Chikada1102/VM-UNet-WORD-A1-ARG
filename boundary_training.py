"""Direct supervision and counters for pairwise boundary corrections."""
from pathlib import Path

import torch
from torch.nn import functional as F

from innovation_audit import append_csv


def class_mean(values, mask, organs, classes):
    """Average over pixels within each class, then over the present classes."""
    indexes = organs.reshape(-1)
    weights = mask.reshape(-1).to(values.dtype)
    totals = values.new_zeros(classes).scatter_add_(0, indexes, values.reshape(-1) * weights)
    counts = values.new_zeros(classes).scatter_add_(0, indexes, weights)
    return (totals / counts.clamp_min(1)).sum() / counts.gt(0).sum().clamp_min(1)


def direction_loss(refined_logits, aux, targets):
    winner, alternate = aux['pair'].unbind(dim=1)
    can_correct = aux['reachable']
    # A class-to-class error supplies both a recovery target and a suppression target.
    flip = can_correct & targets.eq(alternate) & targets.ne(winner)
    recover = flip & targets.gt(0)
    remove = flip & winner.gt(0)
    correct = can_correct & targets.eq(winner)
    scores = refined_logits.float().gather(1, aux['pair'])
    flip_cost = F.softplus(scores[:, 0] - scores[:, 1])
    # Preserve the coarse winner's margin on correctly classified candidates.
    keep_cost = F.relu(2 * aux['transfer'])
    classes = refined_logits.shape[1]
    recovery = class_mean(flip_cost, recover, targets, classes)
    removal = class_mean(flip_cost, remove, winner, classes)
    preservation = class_mean(keep_cost, correct, targets, classes)
    return (recovery + removal + preservation) / 3


class BoundaryAudit:
    fields = ('gt_pixels', 'coarse_fn', 'reachable_fn', 'recovered_fn', 'new_fn',
              'coarse_fp', 'removed_fp', 'new_fp')

    def __init__(self, num_classes):
        self.classes = num_classes
        self.totals = []

    @torch.no_grad()
    def consume(self, refined_logits, aux, targets):
        coarse = aux['coarse_logits'].argmax(1)
        refined = refined_logits.argmax(1)
        error = coarse.ne(targets)
        refined_error = refined.ne(targets)
        corrected = error & ~refined_error
        spoiled = ~error & refined_error
        alternate = aux['pair'][:, 1]
        reachable = error & aux['reachable'] & targets.eq(alternate)

        def counts(labels, mask):
            return torch.bincount(labels[mask], minlength=self.classes)

        self.totals.append(torch.stack((
            torch.bincount(targets.reshape(-1), minlength=self.classes),
            counts(targets, error), counts(targets, reachable),
            counts(targets, corrected), counts(targets, spoiled),
            counts(coarse, error), counts(coarse, error & coarse.ne(refined)),
            counts(refined, refined_error & coarse.ne(refined)),
        )))

    def finish(self, epoch, audit_dir):
        table = torch.stack(self.totals).sum(dim=0).cpu().tolist()
        append_csv(str(Path(audit_dir) / 'boundary_training_by_organ.csv'),
                   [dict(epoch=epoch, class_id=index, **dict(zip(self.fields, column)))
                    for index, column in enumerate(zip(*table)) if index > 0])
