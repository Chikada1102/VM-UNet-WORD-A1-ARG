"""Two-scale residual with complementary decoder-driven weights."""
import torch
from torch import nn


EXPERIMENT = '56-W'


def fusion_spec():
    return dict(experiment=EXPERIMENT, version='maf56-complementary-v1', base='E2', control='56-F',
                site='after_decoder_before_final_up', grid=[56, 56], channels=96,
                fine_kernel=3, coarse_kernel=3, coarse_dilation=2,
                weighting='decoder_1x1_complementary_tanh',
                fine_weight_range=[0.25, 0.75], initial_fine_weight=0.5,
                projection='zero_init_1x1_no_bias',
                selection='min_main_train_loss')


def required_fusion_modules():
    prefix = 'vmunet.maf56w.'
    return [prefix + part for part in ('fine', 'coarse', 'projection', 'scale_logits')]


class AdaptiveScaleFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fine = nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False)
        self.coarse = nn.Conv2d(channels, channels, 3, padding=2, dilation=2,
                                groups=channels, bias=False)
        self.projection = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.projection.weight)
        self.scale_logits = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.zeros_(self.scale_logits.weight)
        nn.init.zeros_(self.scale_logits.bias)

    def forward(self, shallow, decoder, return_aux=False):
        if shallow.shape != decoder.shape or decoder.ndim != 4 or decoder.shape[-1] != self.fine.in_channels:
            raise ValueError('56-W requires aligned BHWC encoder and decoder features')
        encoder = shallow.permute(0, 3, 1, 2)
        fine = self.fine(encoder)
        coarse = self.coarse(encoder)
        decoder_nchw = decoder.permute(0, 3, 1, 2)
        fine_weight = 0.5 + 0.25 * torch.tanh(self.scale_logits(decoder_nchw))
        coarse_weight = 1.0 - fine_weight
        mixed = fine_weight * fine + coarse_weight * coarse
        residual = self.projection(mixed).permute(0, 2, 3, 1)
        fused = decoder + residual
        if not return_aux:
            return fused
        with torch.no_grad():
            fine_rms = fine.float().square().mean(dim=(1, 2, 3)).sqrt()
            coarse_rms = coarse.float().square().mean(dim=(1, 2, 3)).sqrt()
            residual_rms = residual.float().square().mean(dim=(1, 2, 3)).sqrt()
            decoder_rms = decoder.float().square().mean(dim=(1, 2, 3)).sqrt()
            diagnostics = dict(fine_rms=fine_rms, coarse_rms=coarse_rms,
                               residual_rms=residual_rms, decoder_rms=decoder_rms,
                               residual_to_decoder_rms=residual_rms / decoder_rms.clamp_min(1e-8))
            weights = fine_weight.float().flatten(1)
            diagnostics['fine_weight'] = weights.mean(dim=1)
            diagnostics['coarse_weight'] = 1.0 - diagnostics['fine_weight']
            diagnostics['fine_weight_spatial_std'] = weights.std(dim=1, unbiased=False)
            diagnostics['fine_weight_min'] = weights.amin(dim=1)
            diagnostics['fine_weight_max'] = weights.amax(dim=1)
        return fused, diagnostics
