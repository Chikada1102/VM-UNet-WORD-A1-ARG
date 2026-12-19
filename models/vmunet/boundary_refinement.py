"""Refine local decisions between the two most likely classes of a CT pixel."""
import torch
from torch import nn
from torch.nn import functional as F


MAX_TRANSFER = 1.5
UNCERTAINTY_MARGIN = 3.0
COARSE_LOSS_WEIGHT = 0.5
DIRECTION_LOSS_WEIGHT = 0.15


def boundary_spec():
    return dict(version='synapse-pairwise-boundary-v1', feature_stride=2, hidden_channels=24,
                max_transfer=MAX_TRANSFER, uncertainty_margin=UNCERTAINTY_MARGIN,
                coarse_loss_weight=COARSE_LOSS_WEIGHT, direction_loss_weight=DIRECTION_LOSS_WEIGHT)


def required_boundary_modules():
    return ['vmunet.boundary_refinement', 'vmunet.boundary_refinement.feature_projection',
            'vmunet.boundary_refinement.context', 'vmunet.boundary_refinement.evidence']


class PairwiseBoundaryRefinement(nn.Module):
    def __init__(self, channels, classes):
        super().__init__()
        self.feature_projection = nn.Conv2d(channels, 16, 1, bias=False)
        self.context = nn.Sequential(nn.Conv2d(16 + 2 * classes, 24, 3, padding=1, bias=False),
                                     nn.GroupNorm(4, 24), nn.SiLU())
        self.evidence = nn.Conv2d(24, classes, 1)
        nn.init.zeros_(self.evidence.weight)
        nn.init.zeros_(self.evidence.bias)

    def forward(self, decoder_features, coarse_logits, return_aux=False):
        size = coarse_logits.shape[-2:]
        with torch.no_grad():
            logits = coarse_logits.detach().float()
            scores, pair = logits.topk(2, dim=1)
            winner = logits.argmax(dim=1, keepdim=True)
            alternate = torch.where(pair[:, :1].eq(winner), pair[:, 1:], pair[:, :1])
            pair = torch.cat((winner, alternate), dim=1)
            gap = scores[:, 0] - scores[:, 1]
            capacity = MAX_TRANSFER * (1 - gap / UNCERTAINTY_MARGIN).clamp(0, 1)
            probabilities = F.avg_pool2d(logits.softmax(dim=1), 2, ceil_mode=True)
            neighbors = F.avg_pool2d(probabilities, 3, stride=1, padding=1, count_include_pad=False)
            contrast = probabilities - neighbors
        features = self.feature_projection(F.avg_pool2d(decoder_features, 2, ceil_mode=True))
        context = self.context(torch.cat((features, probabilities.to(features.dtype),
                                          contrast.to(features.dtype)), dim=1))
        evidence = F.interpolate(self.evidence(context), size=size, mode='bilinear', align_corners=False)
        pair_evidence = evidence.gather(1, pair).float()
        transfer = capacity * (pair_evidence[:, 1] - pair_evidence[:, 0]).tanh()
        adjustments = torch.stack((-transfer, transfer), dim=1).to(coarse_logits.dtype)
        refined = coarse_logits.scatter_add(1, pair, adjustments)
        if return_aux:
            return refined, dict(coarse_logits=coarse_logits, pair=pair,
                                 reachable=(2 * capacity > gap), transfer=transfer)
        return refined
