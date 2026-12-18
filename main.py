# -*- coding: utf-8 -*-
"""
LDG-CSAFNet: training-free weak-scratch localisation with layer-difference-guided
cross-scale fusion (LDCF), parameter-free SimAM attention and position-wise
Ledoit-Wolf-regularised Gaussian modelling.

Final model used in the paper:  --embed_mode ldcf --ldcf_variant full --gate simam --arch2
  [FFM]   F* = F + BN(F). The per-channel BN mean/variance are estimated once on the
          training embeddings and then frozen; testing, end-to-end timing and the
          deployment threshold all reuse the same statistics.
  [CALIB] --calib_ratio holds out a fraction of the defect-free training images; they are
          used only to compute the label-free deployment threshold and are excluded from
          the BN statistics and the Gaussian fitting (default 0 = no hold-out).
  [ABL]   Every ablation variant removes exactly one component.
"""
import random
from random import sample
import argparse
import numpy as np
import os
import pickle
import time
from torch import Tensor
from tqdm import tqdm
from collections import OrderedDict
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.metrics import precision_recall_curve
from sklearn.metrics import f1_score
from sklearn.covariance import LedoitWolf
from scipy.ndimage import gaussian_filter
from skimage import morphology
from scipy.ndimage import uniform_filter
from skimage.segmentation import mark_boundaries
from numpy import ndarray
from skimage import measure
from sklearn.metrics import auc
import pandas as pd
from tqdm import tqdm
from module.backbone.ResNet import ResNet
import torchvision.models as models
from module.cbam import ChannelGate, SpatialGate
import torch


def simam_energy(x, e_lambda=1e-4):
    """Position-wise saliency from the SimAM energy: deviation of each neuron from its channel mean, averaged over channels -> (B,1,H,W). Parameter-free."""
    n = x.shape[2] * x.shape[3] - 1
    d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
    y = d / (4 * (d.sum(dim=[2, 3], keepdim=True) / n + e_lambda)) + 0.5
    return y.mean(dim=1, keepdim=True)


class SimAM(torch.nn.Module):
    """Parameter-free attention SimAM (Yang et al., ICML 2021). Weights are given in closed form by an energy function; no trainable parameters."""
    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x):
        n = x.shape[2] * x.shape[3] - 1
        d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = d / (4 * (d.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * torch.sigmoid(y)
import matplotlib.pyplot as plt
import matplotlib
import random
from torch.utils.data import DataLoader, Subset
import torch
import torch.nn.functional as F
import torch.nn as nn
from torchvision.models import wide_resnet50_2, resnet18, resnet50
import datasets.mvtec as mvtec

# device setup
use_cuda = torch.cuda.is_available()
device = torch.device('cuda:0' if use_cuda else 'cpu')


def fit_ledoit_wolf_mean_cov(X, reg_covar=1e-6):
    X = np.asarray(X, dtype=np.float64)
    n_samples, n_dims = X.shape

    if n_samples < 2:
        mean = X[0] if n_samples == 1 else np.zeros(n_dims, dtype=np.float64)
        cov = np.eye(n_dims, dtype=np.float64)
    else:
        estimator = LedoitWolf().fit(X)
        mean = estimator.location_
        cov = estimator.covariance_

    cov = 0.5 * (cov + cov.T)
    cov = cov + reg_covar * np.eye(n_dims, dtype=np.float64)
    return mean, cov


def covariance_to_precision_logdet(cov, reg_covar=1e-6):
    cov = np.asarray(cov, dtype=np.float64)
    n_dims = cov.shape[0]
    eye = np.eye(n_dims, dtype=np.float64)
    jitter = reg_covar

    for _ in range(6):
        cov_jittered = 0.5 * (cov + cov.T) + jitter * eye
        sign, log_det = np.linalg.slogdet(cov_jittered)
        if sign > 0:
            precision = np.linalg.pinv(cov_jittered)
            return precision, log_det
        jitter *= 10

    cov_jittered = 0.5 * (cov + cov.T) + max(jitter, 1e-3) * eye
    precision = np.linalg.pinv(cov_jittered)
    sign, log_det = np.linalg.slogdet(cov_jittered)
    return precision, log_det if sign > 0 else 0.0


def covariance_to_diag_precision_logdet(cov, reg_covar=1e-6):
    var = np.diag(np.asarray(cov, dtype=np.float64))
    var = np.maximum(var, reg_covar)
    precision_diag = 1.0 / var
    log_det = np.sum(np.log(var))
    return precision_diag, log_det


def fit_lw_gaussian_distribution(embedding_vectors, reg_covar=1e-6,
                                 covariance_mode='diag'):
    """Fit one Ledoit-Wolf shrinkage-regularised Gaussian at each spatial position."""
    B, C, H, W = embedding_vectors.size()
    features = embedding_vectors.view(B, C, H * W).detach().cpu().numpy()
    P = H * W
    covariance_mode = covariance_mode.lower()
    if covariance_mode not in ['diag', 'full']:
        raise ValueError("covariance_mode must be 'diag' or 'full'")

    means_all = np.zeros((P, C), dtype=np.float32)
    if covariance_mode == 'diag':
        precision_diags_all = np.zeros((P, C), dtype=np.float32)
        precisions_all = None
    else:
        precision_diags_all = None
        precisions_all = np.zeros((P, C, C), dtype=np.float32)

    for i in tqdm(range(P), '| Ledoit-Wolf Gaussian modeling |'):
        X = features[:, :, i].astype(np.float64)
        mean, cov = fit_ledoit_wolf_mean_cov(X, reg_covar)
        means_all[i] = mean.astype(np.float32)
        if covariance_mode == 'diag':
            precision_diag, _ = covariance_to_diag_precision_logdet(cov, reg_covar)
            precision_diags_all[i] = precision_diag.astype(np.float32)
        else:
            precision, _ = covariance_to_precision_logdet(cov, reg_covar)
            precisions_all[i] = precision.astype(np.float32)

    distribution = {
        'type': 'lw_gaussian',
        'covariance_mode': covariance_mode,
        'means': means_all,
        'shape': (H, W),
        'channels': C,
        'reg_covar': reg_covar,
    }
    if covariance_mode == 'diag':
        distribution['precision_diags'] = precision_diags_all
    else:
        distribution['precisions'] = precisions_all
    return distribution


def fit_gaussian_distribution(embedding_vectors, reg_covar=1e-6,
                              covariance_mode='diag', cov_method='lw'):
    """
    Fit a single Gaussian at each spatial position. cov_method only changes the covariance estimator (for ablation):
      'lw'        : Ledoit-Wolf shrinkage (default)
      'empirical' : empirical covariance + reg_covar*I (standard PaDiM; use reg 0.01)
      'identity'  : identity covariance -> Mahalanobis reduces to Euclidean distance (lower-bound control)
    covariance_mode='diag' keeps only the diagonal; 'full' uses the full covariance.
    The scoring function compute_lw_gaussian_score is independent of this function.
    """
    B, C, H, W = embedding_vectors.size()
    features = embedding_vectors.view(B, C, H * W).detach().cpu().numpy()
    P = H * W
    covariance_mode = covariance_mode.lower()

    means_all = np.zeros((P, C), dtype=np.float32)
    if covariance_mode == 'diag':
        precision_diags_all = np.zeros((P, C), dtype=np.float32)
        precisions_all = None
    else:
        precision_diags_all = None
        precisions_all = np.zeros((P, C, C), dtype=np.float32)

    eye = np.eye(C, dtype=np.float64)
    for i in tqdm(range(P), '| Gaussian modeling (%s, %s) |' % (cov_method, covariance_mode)):
        X = features[:, :, i].astype(np.float64)
        means_all[i] = X.mean(axis=0).astype(np.float32)

        if covariance_mode == 'diag':
            # diagonal mode: per-channel variance only, avoiding a full C x C covariance (important for large d)
            if cov_method == 'lw':
                _, cov = fit_ledoit_wolf_mean_cov(X, reg_covar)
                var = np.diag(cov)
            elif cov_method == 'empirical':
                var = X.var(axis=0, ddof=1) if X.shape[0] >= 2 else np.ones(C)
            elif cov_method == 'identity':
                var = np.ones(C)
            else:
                raise ValueError("unknown cov_method: %s" % cov_method)
            var = np.maximum(var, reg_covar)
            precision_diags_all[i] = (1.0 / var).astype(np.float32)
        else:
            if cov_method == 'lw':
                _, cov = fit_ledoit_wolf_mean_cov(X, reg_covar)
            elif cov_method == 'empirical':
                cov = np.cov(X, rowvar=False) if X.shape[0] >= 2 else eye.copy()
                cov = 0.5 * (cov + cov.T) + reg_covar * eye
            elif cov_method == 'identity':
                cov = eye.copy()
            else:
                raise ValueError("unknown cov_method: %s" % cov_method)
            precision, _ = covariance_to_precision_logdet(cov, reg_covar)
            precisions_all[i] = precision.astype(np.float32)

    distribution = {
        'type': 'gaussian', 'covariance_mode': covariance_mode,
        'means': means_all, 'shape': (H, W), 'channels': C,
        'reg_covar': reg_covar, 'cov_method': cov_method,
    }
    if covariance_mode == 'diag':
        distribution['precision_diags'] = precision_diags_all
    else:
        distribution['precisions'] = precisions_all
    return distribution


def compute_lw_gaussian_score(embedding_vectors, distribution, chunk_size=512):
    """Single-Gaussian Mahalanobis scoring (GPU version, numerically identical to the original numpy version).
    Distribution parameters (means/precisions) are moved to the device and cached on the first call, then reused."""
    B, C, H, W = embedding_vectors.size()
    P = H * W
    chunk_size = max(1, int(chunk_size))
    diag = distribution.get('covariance_mode', 'diag') == 'diag'

    # features: (B, P, C) on device
    feats = embedding_vectors.view(B, C, P).permute(0, 2, 1).to(device).float()

    # cache distribution parameters on the device (moved only once)
    if distribution.get('_dev_cached', None) != str(device):
        distribution['_means_t'] = torch.as_tensor(distribution['means'], dtype=torch.float32, device=device)
        if diag:
            distribution['_prec_t'] = torch.as_tensor(distribution['precision_diags'], dtype=torch.float32, device=device)
        else:
            distribution['_prec_t'] = torch.as_tensor(distribution['precisions'], dtype=torch.float32, device=device)
        distribution['_dev_cached'] = str(device)
    means_t = distribution['_means_t']        # (P, C)
    prec_t = distribution['_prec_t']          # diag: (P, C) ; full: (P, C, C)

    dist_list = torch.zeros((B, P), dtype=torch.float32, device=device)
    with torch.no_grad():
        for start in range(0, P, chunk_size):
            end = min(start + chunk_size, P)
            diff = feats[:, start:end, :] - means_t[start:end].unsqueeze(0)        # (B, p, C)
            if diag:
                md2 = (diff * diff * prec_t[start:end].unsqueeze(0)).sum(-1)       # (B, p)
            else:
                md2 = torch.einsum('bpc,pcd,bpd->bp', diff, prec_t[start:end], diff)
            md2 = md2.clamp_min(0.0)
            dist_list[:, start:end] = md2.sqrt()

    return dist_list.reshape(B, H, W).detach().cpu().numpy().astype(np.float32)


def parse_args():
    parser = argparse.ArgumentParser('LDG-CSAFNet') #mvtec_anomaly_detection
    parser.add_argument('--data_path', type=str, default='/home/featurize/work/UFFDM/datasets/mvtec_anomaly_detection')
    parser.add_argument('--save_path', type=str, default='/tmp/mvtec_result')
    parser.add_argument('--arch', type=str, choices=['resnet18', 'wide_resnet50_2', 'resnet50'], default='resnet50')
    parser.add_argument('--feature_dim', type=int, default=64,
                        help='Randomly selected embedding dimension for distribution modeling')
    parser.add_argument('--covariance_mode', type=str, choices=['diag', 'full'], default='diag',
                        help='Use diag for fast inference, full for full-covariance ablation')
    parser.add_argument('--gmm_reg_covar', type=float, default=1e-6,
                        help='Small diagonal jitter added after Ledoit-Wolf covariance estimation')
    parser.add_argument('--score_chunk_size', type=int, default=512,
                        help='Number of patch locations scored at once during vectorized inference')
    parser.add_argument('--cov_method', type=str, choices=['lw', 'empirical', 'identity'], default='lw',
                        help='Covariance estimator for ablation: lw / empirical / identity')
    parser.add_argument('--no_plot', action='store_true',
                        help='Skip per-image visualization to speed up ablation runs')
    parser.add_argument('--px_per_mm', type=float, default=None,
                        help='pixels per millimetre; if given, a 1 mm scale bar is drawn in the visualisations')
    parser.add_argument('--embed_mode', type=str, choices=['ldcf', 'padim'], default='ldcf',
                        help='ldcf = proposed fusion (LDCF blocks with fixed random weights); padim = standard PaDiM concatenation of layer1+2+3')
    parser.add_argument('--dump_scores', action='store_true',
                        help='save the raw score maps / masks / labels / images of each class as npz for offline analysis with evaluate_comment5.py')
    parser.add_argument('--data_percent', type=float, default=1,
                        help='Percentage of training data to use (0~1)')
    parser.add_argument('--data_percentest', type=float, default=1,
                        help='Percentage of test data to use (0~1)')
    parser.add_argument('--seed', type=int, default=1024,
                        help='random seed: controls the random dimension selection idx and the LDCF initialisation (used for multi-seed ablations)')
    parser.add_argument('--ldcf_variant', type=str, default='full',
                        choices=['full', 'no_csaf', 'no_ldg', 'no_ffm', 'no_channel', 'no_spatial'],
                        help='LDCF ablation variant (embed_mode=ldcf only): no_csaf = remove both attention operators (keep LDG); '
                             'no_ldg = remove the layer-difference gate (attn=1); no_channel/no_spatial = remove one attention operator; no_ffm = remove FFM')
    parser.add_argument('--gate', type=str, choices=['random', 'simam'], default='simam',
                        help='attention at the two gate positions: simam = parameter-free SimAM (proposed); random = original randomly initialised ChannelGate/SpatialGate (control)')
    parser.add_argument('--low_simam', action='store_true',
                        help='add SimAM to the shallow branch after x3=conv2(fms_low), before the layer difference (explored variant, not used in the final model)')
    parser.add_argument('--energy_ch', action='store_true',
                        help='append the SimAM energy maps of the stem (fmap1) and layer1 (fmap3) as 2 extra channels, excluded from random selection (explored variant)')
    parser.add_argument('--add_f3', action='store_true',
                        help='add the output of LDCF block 3 (256 ch, H/4) back to layer1 (explored variant of the three-block cascade)')
    parser.add_argument('--arch2', action='store_true',
                        help='two-block structure (final model): A = cross-scale LDCF (layer2 -> layer1, transposed conv); B = same-scale LDCF (F_A -> stem, 1x1 conv); '
                             'x_l1 = layer1 + F_A, x_stem = stem + F_B, with no upsampling-pooling round trip')
    parser.add_argument('--arch2_ablate', type=str, choices=['none', 'noA', 'noB', 'noAB'], default='none',
                        help='arch2 feedback ablation: noA = do not add F_map2 to layer1 (F_map2 still feeds block B); noB = do not add F_map1 to the stem; noAB = neither (w/o LDCF)')
    parser.add_argument('--vis_pct', type=float, default=99.5,
                        help='upper bound of the visualisation colour scale: this percentile of all test scores (lower bound set by --vis_low); affects figures only, not metrics')
    parser.add_argument('--inset', type=str, choices=['both', 'none', 'only'], default='both',
                        help='figures: both = two folders without / with zoomed insets; none = without insets only; only = with insets only')
    parser.add_argument('--vis_low', type=float, default=1.0,
                        help='lower bound of the visualisation colour scale: this percentile of all test scores (e.g. 50 gives a uniform dark-blue background); affects figures only')
    parser.add_argument('--vis_ldg', action='store_true',
                        help='export the difference map |x_h-x_l| and the gate A of the last LDCF block (same-scale block B in arch2) and report their means on scratches / background')
    parser.add_argument('--calib_ratio', type=float, default=0.0,
                        help='[CALIB] hold out this fraction of the defect-free training images, used only to compute the training-normal scores for the deployment threshold; '
                             'they are excluded from the BN statistics and the Gaussian fitting. 0 = no hold-out')
    parser.add_argument('--time_infer', action='store_true',
                        help='per-image end-to-end inference time (backbone + fusion + scoring + upsampling + smoothing, no cache), reported as mean ms per image')
    return parser.parse_args()


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


def conv3x3(in_planes, out_planes, stride=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


class LDCF(nn.Module):
    def __init__(self, channels_high, channels_low, variant='full', gate='simam', low_simam=False, same_scale=False):
        super(LDCF, self).__init__()
        self.variant = variant
        self.gate = gate
        self.low_simam = low_simam
        self.same_scale = same_scale   # True: use a 1x1 conv (self.conv1) instead of the transposed conv; resolution unchanged
        self.keep = False              # True: keep the difference map and gate of this forward pass (for visualisation)
        self.deConv = nn.ConvTranspose2d(channels_high, channels_low, 2, stride=2)

        self.ChannelGate = ChannelGate(channels_high)
        self.SpatialGate = SpatialGate()
        # the two random gates above are still created only to preserve the random-number order: with the same seed, deConv/conv2/diff_conv get the same random weights as the original model
        self.simam = SimAM()
        self.conv1 = conv1x1(channels_high, channels_low)
        self.conv2 = conv3x3(channels_low, channels_low)
        self.relu = nn.ReLU(inplace=True)

        # Layer Difference attention branch
        self.diff_conv = nn.Sequential(
            conv3x3(channels_low, channels_low),
            nn.ReLU(inplace=True),
            conv1x1(channels_low, 1),
            nn.Sigmoid()
        )

    def forward(self, fms_high, fms_low):
        v = self.variant
        # ---- CSAF: attention -> transform (upsampling) -> attention ----
        # [ABL] no_csaf removes only the two attention operators and keeps the transform and LDG
        cg = self.simam if self.gate == 'simam' else self.ChannelGate
        sg = self.simam if self.gate == 'simam' else self.SpatialGate
        h = fms_high if v in ('no_channel', 'no_csaf') else cg(fms_high)
        x1 = self.conv1(h) if self.same_scale else self.deConv(h)
        if v not in ('no_spatial', 'no_csaf'):
            x1 = sg(x1)

        x3 = self.conv2(fms_low)
        if self.low_simam:
            x3 = self.simam(x3)          # SimAM on the shallow branch
        x3_resized = F.interpolate(x3, size=x1.shape[2:], mode='bilinear', align_corners=False)

        # ---- LDG: layer-difference attention. Only no_ldg reduces it to plain addition (attn=1) ----
        # [ABL] in the original code no_csaf also took this path (disabling LDG); it is now triggered only by no_ldg, so each variant removes one module
        if v == 'no_ldg':
            out = x1 + x3_resized
        else:
            diff = torch.abs(x1 - x3_resized)
            attn = self.diff_conv(diff)
            if self.keep:
                self.last_diff = diff.mean(1, keepdim=True).detach().cpu()
                self.last_attn = attn.detach().cpu()
            out = x1 + x3_resized * attn

        out = self.relu(out)
        return out


def group_reduce(x, out_ch):
    """Deterministic group-average channel reduction: split the channels into out_ch groups and average. Parameter-free and backbone-agnostic.
    The number of channels of x must be divisible by out_ch."""
    B, C, H, W = x.size()
    assert C % out_ch == 0, "channel %d not divisible by %d" % (C, out_ch)
    return x.view(B, out_ch, C // out_ch, H, W).mean(dim=2)


@torch.no_grad()
def build_embedding(fmap1, fmap2, fmap3, fmap4,
                    ldcf1, ldcf2, ldcf3,
                    w_512_256, w_256_128, w_512_512, idx, variant='full', energy=False, add_f3=False, arch2=False, arch2_ablate='none'):
    """
    Fuse the intermediate features of one batch into an embedding (no_grad, computed on the device).
    All channel reductions use deterministic group averaging (no pretrained weights), so resnet50 and wide_resnet50_2 are both supported.
    Inputs (same shapes for both backbones):
      fmap1: stem maxpool  (64,  H/4)
      fmap2: layer1        (256, H/4)  -> reduced to 64 inside
      fmap3: layer1        (256, H/4)
      fmap4: layer2        (512, H/8)
    """
    H4 = fmap1.shape[2:]                      # layer1 resolution, e.g. 56x56
    if arch2:
        # two-block structure: stem / layer1 / layer2 each used once, no resolution round trip
        F_A = ldcf3(fmap4, fmap3)                 # LDCF↑(layer2 -> layer1): 256, H/4
        F_B = ldcf1(F_A, fmap1)                   # LDCF=(F_A -> stem):      64,  H/4
        if arch2_ablate not in ('noA', 'noAB'):
            fmap3 = fmap3 + F_A                   # x̂_l1
        if arch2_ablate not in ('noB', 'noAB'):
            fmap1 = fmap1 + F_B                   # x̂_stem
        fmap2 = group_reduce(fmap3, 64)           # G(x̂_l1)
        del F_A, F_B
        return _embedding_tail(fmap1, fmap2, fmap3, fmap4, idx, energy)
    fmap2 = group_reduce(fmap2, 64)           # 256 -> 64, matching the fmap2 channels of the original pipeline

    fmap1_resized = F.interpolate(fmap1, scale_factor=4, mode='bilinear', align_corners=False)        # 64, H
    fmap_cat12 = embedding_concat(fmap1, fmap2)                                   # 128, H/4
    fmap_cat12_resized = F.interpolate(fmap_cat12, scale_factor=2, mode='bilinear', align_corners=False)  # 128, H/2
    # ---- LDCF ----
    f_ldcf3 = ldcf3(fmap4, fmap3)                                                # 256, H/4
    f_ldcf2 = ldcf2(f_ldcf3, fmap_cat12_resized)                                 # 128, H/2
    f_ldcf1 = ldcf1(f_ldcf2, fmap1_resized)                                      # 64,  H
    f_ldcf1 = F.max_pool2d(f_ldcf1, kernel_size=4, stride=4)                     # 64,  H/4
    f_ldcf1 = F.interpolate(f_ldcf1, size=H4, mode='nearest')                    # align to the layer1 resolution
    if add_f3:
        fmap3 = embedding_add(fmap3, f_ldcf3)                                    # x_fmap3_hat = Add(x_fmap3, F_map^(3))
    del f_ldcf3, f_ldcf2, fmap1_resized, fmap_cat12_resized

    fmap1 = embedding_add(fmap1, f_ldcf1)
    #fmap1 =  f_ldcf1
    del f_ldcf1

    return _embedding_tail(fmap1, fmap2, fmap3, fmap4, idx, energy)


def _embedding_tail(fmap1, fmap2, fmap3, fmap4, idx, energy=False):
    """Shared multi-branch aggregation: concatenate F_out1/F_out3/F_out2 into 512 channels, select random dimensions, optional energy channels."""
    size1 = fmap1.size()[2:]
    fmap_cat12 = embedding_concat(fmap1, fmap2)                                  # 128, H/4 (recomputed from the updated fmap1)

    fmap4_resized = F.interpolate(fmap4, size=size1, mode='nearest')             # 512, H/4
    fmap4_256 = group_reduce(fmap4_resized, 256)                                 # 512 -> 256
    del fmap4_resized
    fmap_add34 = embedding_add(fmap3, fmap4_256)                                 # 256
    fmap_add34_128 = group_reduce(fmap_add34, 128)                               # 256 -> 128
    del fmap_add34
    fmap_cat34 = embedding_concat(fmap3, fmap4_256)                              # 512
    del fmap4_256
    fmap_cat34_256 = group_reduce(fmap_cat34, 256)                               # 512 -> 256
    del fmap_cat34
    fmap_cat12add34 = embedding_concat(fmap_cat12, fmap_add34_128)               # 256
    del fmap_cat12, fmap_add34_128
    fmap_cat1234 = embedding_concat(fmap_cat12add34, fmap_cat34_256)             # 512
    del fmap_cat12add34, fmap_cat34_256

    # [FFM] only the features before FFM are returned here (after selecting d random dimensions). FFM is applied in main()
    # with BN statistics calibrated on the training set. Per-channel BN commutes with channel selection, so selecting first is equivalent and saves memory.
    embedding = torch.index_select(fmap_cat1234, 1, idx)
    del fmap_cat1234
    if energy:
        # energy channels: the SimAM energy is modelled directly by the Gaussian model (not a multiplicative modulation)
        embedding = torch.cat([embedding, simam_energy(fmap1), simam_energy(fmap3)], dim=1)
    return embedding


class FFM(nn.Module):
    """[FFM] forward fusion module: F* = F + BN(F).
    The per-channel BN statistics are estimated once on the training embeddings (calibrate) and then kept in eval mode;
    gamma=1 and beta=0 are left at their defaults and never trained."""
    def __init__(self, channels):
        super(FFM, self).__init__()
        self.bn = nn.BatchNorm2d(channels)
        self.bn.eval()

    @torch.no_grad()
    def calibrate(self, emb, chunk=64):
        """emb: CPU tensor [N, C, H, W] (training set, before FFM). Mean and unbiased variance are accumulated in float64 chunks."""
        C = emb.size(1)
        s1 = torch.zeros(C, dtype=torch.float64)
        s2 = torch.zeros(C, dtype=torch.float64)
        n = 0
        for i in range(0, emb.size(0), chunk):
            e = emb[i:i + chunk].to(torch.float64)
            s1 += e.sum(dim=(0, 2, 3))
            s2 += (e * e).sum(dim=(0, 2, 3))
            n += e.size(0) * e.size(2) * e.size(3)
        mean = s1 / n
        var = (s2 - n * mean * mean) / max(n - 1, 1)
        var = torch.clamp(var, min=0.0)
        self.bn.running_mean.copy_(mean.to(self.bn.running_mean))
        self.bn.running_var.copy_(var.to(self.bn.running_var))
        self.bn.eval()

    def forward(self, x):
        return x + self.bn(x)


@torch.no_grad()
def apply_ffm(ffm, emb, chunk=64):
    """[FFM] apply FFM chunk-wise to an embedding tensor on the CPU (returned unchanged if ffm is None)."""
    if ffm is None:
        return emb
    outs = []
    for i in range(0, emb.size(0), chunk):
        outs.append(ffm(emb[i:i + chunk].to(device)).cpu())
    return torch.cat(outs, 0)


@torch.no_grad()
def build_embedding_padim(layer1, layer2, layer3, idx):
    """Standard PaDiM embedding: concatenate layer1+layer2+layer3 and select d random dimensions."""
    emb = embedding_concat(layer1, layer2)
    emb = embedding_concat(emb, layer3)
    emb = torch.index_select(emb, 1, idx)
    return emb


def main():
    args = parse_args()

    # load model
    if args.arch == 'resnet18':
        model = resnet18(pretrained=True, progress=True)
        t_d = 448
    elif args.arch == 'wide_resnet50_2':
        model = wide_resnet50_2(pretrained=True, progress=True)
        t_d = 1792
    elif args.arch == 'resnet50':
        model = resnet50(pretrained=True, progress=True)
        t_d = 512
    d = min(args.feature_dim, t_d)
    model.to(device)
    model.eval()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if use_cuda:
        torch.cuda.manual_seed_all(args.seed)

    # number of embedding channels depends on embed_mode:
    #   ldcf  : 512 channels after fusion
    #   padim : standard PaDiM, concatenation of layer1+layer2+layer3
    if args.embed_mode == 'padim':
        emb_dim = 448 if args.arch == 'resnet18' else 1792
    else:
        emb_dim = 512
    d = min(args.feature_dim, emb_dim)
    idx = torch.tensor(sample(range(0, emb_dim), d)).to(device)

    # the fusion modules are needed only in ldcf mode (fixed random weights, shared by train/test, eval mode)
    ldcf1 = ldcf2 = ldcf3 = None
    w_512_256 = w_256_128 = w_512_512 = None   # deprecated: channel reduction now uses group_reduce, no pretrained weights
    if args.embed_mode == 'ldcf':
        ldcf3 = LDCF(512, 256, variant=args.ldcf_variant, gate=args.gate, low_simam=args.low_simam).to(device).eval()
        if args.arch2:   # block A reuses ldcf3 (512->256); block B is a same-scale LDCF (256->64)
            ldcf2 = None
            ldcf1 = LDCF(256, 64, variant=args.ldcf_variant, gate=args.gate, low_simam=args.low_simam,
                         same_scale=True).to(device).eval()
        else:
            ldcf2 = LDCF(256, 128, variant=args.ldcf_variant, gate=args.gate, low_simam=args.low_simam).to(device).eval()
            ldcf1 = LDCF(128, 64, variant=args.ldcf_variant, gate=args.gate, low_simam=args.low_simam).to(device).eval()
    # [FFM] BN acts only on the d selected dimensions; FFM is not used for the no_ffm ablation or in padim mode
    ffm = None
    if args.embed_mode == 'ldcf' and args.ldcf_variant != 'no_ffm':
        ffm = FFM(d + (2 if args.energy_ch else 0)).to(device).eval()

    # set model's intermediate outputs
    outputs = []

    def hook(module, input, output):
        outputs.append(output)

    if args.embed_mode == 'ldcf':
        model.maxpool.register_forward_hook(hook)          # fmap1 = stem maxpool, 64,  H/4
        model.layer1[-1].register_forward_hook(hook)       # fmap2 = layer1,       256, H/4 (reduced to 64)
        model.layer1[-1].register_forward_hook(hook)       # fmap3 = layer1,       256, H/4
        model.layer2[-1].register_forward_hook(hook)       # fmap4 = layer2,       512, H/8
    else:  # padim
        model.layer1[-1].register_forward_hook(hook)       # layer1
        model.layer2[-1].register_forward_hook(hook)       # layer2
        model.layer3[-1].register_forward_hook(hook)       # layer3

    os.makedirs(os.path.join(args.save_path, 'temp_%s' % args.arch), exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(20, 8))
    fig_img_rocauc = ax[0]
    fig_pixel_rocauc = ax[1]

    total_roc_auc = []
    total_pixel_roc_auc = []

    for class_name in mvtec.CLASS_NAMES:

        train_dataset = mvtec.MVTecDataset(args, class_name=class_name, is_train=True)
        train_dataloader = DataLoader(train_dataset, batch_size=32, pin_memory=True)
        test_dataset = mvtec.MVTecDataset(args, class_name=class_name, is_train=False)
        test_dataloader = DataLoader(test_dataset, batch_size=32, pin_memory=True)

        # sample a percentage of the training set
        full_dataset = train_dataloader.dataset
        data_len = len(full_dataset)
        used_len = int(data_len * args.data_percent)
        indices = random.sample(range(data_len), used_len)
        subset = Subset(full_dataset, indices)
        train_dataloader = torch.utils.data.DataLoader(subset, batch_size=train_dataloader.batch_size, shuffle=False)

        emb_train_path = os.path.join(
            args.save_path, 'temp_%s' % args.arch,
            # [FFM] cache names include the training proportion p, so different proportions never share a cache
            'v3_emb_train_%s_%s_%s_%s_s%d_D%d_p%g.pt' % (class_name, args.embed_mode, args.ldcf_variant, args.gate + ('_low' if args.low_simam else '') + ('_E' if args.energy_ch else '') + ('_F3' if args.add_f3 else '') + ('_A2' if args.arch2 else '') + ('' if args.arch2_ablate == 'none' else '_' + args.arch2_ablate),
                                                    args.seed, d, args.data_percent))
        dist_path = os.path.join(
            args.save_path, 'temp_%s' % args.arch,
            'v3_dist_%s_%s_%s_%s_%s_%s_s%d_reg%.0e_D%d_p%g_c%g.pkl' % (
                class_name, args.embed_mode, args.ldcf_variant, args.gate + ('_low' if args.low_simam else '') + ('_E' if args.energy_ch else '') + ('_F3' if args.add_f3 else '') + ('_A2' if args.arch2 else '') + ('' if args.arch2_ablate == 'none' else '_' + args.arch2_ablate), args.covariance_mode,
                args.cov_method, args.seed, args.gmm_reg_covar, d, args.data_percent, args.calib_ratio))

        # ---- 1) load/build training embeddings: cached, shared by different cov_method runs for a fair comparison ----
        if os.path.exists(emb_train_path):
            embedding_vectors = torch.load(emb_train_path, weights_only=False)
        else:
            embedding_list = []
            for (x, _, _) in tqdm(train_dataloader, '| feature extraction | train | %s |' % class_name):
                with torch.no_grad():
                    _ = model(x.to(device))
                if args.embed_mode == 'padim':
                    emb = build_embedding_padim(outputs[0], outputs[1], outputs[2], idx)
                else:
                    emb = build_embedding(outputs[0], outputs[1], outputs[2], outputs[3],
                                          ldcf1, ldcf2, ldcf3,
                                          w_512_256, w_256_128, w_512_512, idx,
                                          variant=args.ldcf_variant, energy=args.energy_ch, add_f3=args.add_f3, arch2=args.arch2, arch2_ablate=args.arch2_ablate)
                embedding_list.append(emb.cpu())
                outputs = []
            embedding_vectors = torch.cat(embedding_list, 0)
            del embedding_list
            torch.save(embedding_vectors, emb_train_path)

        # ---- [CALIB] split the training embeddings into a fitting set and a held-out calibration set (fixed by seed) ----
        n_all = embedding_vectors.size(0)
        n_calib = int(round(n_all * args.calib_ratio)) if args.calib_ratio > 0 else 0
        n_calib = min(n_calib, max(n_all - 2, 0))          # keep at least 2 fitting images
        if n_calib > 0:
            g = torch.Generator().manual_seed(args.seed)
            perm = torch.randperm(n_all, generator=g)
            calib_vectors = embedding_vectors[perm[:n_calib]]
            embedding_vectors = embedding_vectors[perm[n_calib:]]
            # record the calibration file names (same order as calib_vectors / train_amaps) for visual inspection of outlier calibration images
            src = getattr(full_dataset, 'x', None)
            calib_names = [str(src[indices[j]]) for j in perm[:n_calib].tolist()] if src is not None else []
        else:
            calib_vectors = None
            calib_names = []
        print('| %s | fit images: %d | held-out calibration images: %d |' % (
            class_name, embedding_vectors.size(0), n_calib))

        # ---- [FFM] estimate the BN statistics on the fitting set only, then apply FFM (test set not involved) ----
        if ffm is not None:
            ffm.calibrate(embedding_vectors)
            embedding_vectors = apply_ffm(ffm, embedding_vectors)
            if calib_vectors is not None:
                calib_vectors = apply_ffm(ffm, calib_vectors)

        # ---- 2) fit the single Gaussians with the selected covariance estimator ----
        if os.path.exists(dist_path):
            print('load distribution from: %s' % dist_path)
            with open(dist_path, 'rb') as f:
                train_outputs = pickle.load(f)
        else:
            train_outputs = fit_gaussian_distribution(
                embedding_vectors,
                reg_covar=args.gmm_reg_covar,
                covariance_mode=args.covariance_mode,
                cov_method=args.cov_method,
            )
            with open(dist_path, 'wb') as f:
                pickle.dump(train_outputs, f)

        # ---- scores of the defect-free training images (for the label-free deployment threshold: 99th percentile of training-normal scores) ----
        train_amaps = None
        if args.dump_scores:
            # [CALIB] if a hold-out set exists, score it (a true held-out set); otherwise fall back to scoring the fitting set itself
            score_src = calib_vectors if calib_vectors is not None else embedding_vectors
            tr_dist = compute_lw_gaussian_score(score_src, train_outputs,
                                                chunk_size=args.score_chunk_size)
            train_amaps = torch.tensor(tr_dist)
            train_amaps = F.interpolate(train_amaps.unsqueeze(1), size=(224, 224),
                                        mode='bilinear', align_corners=False).squeeze(1).numpy()
            for ti in range(train_amaps.shape[0]):
                train_amaps[ti] = gaussian_filter(train_amaps[ti], sigma=2)
            train_amaps = train_amaps.astype(np.float32)
            if calib_names:
                cmax = train_amaps.reshape(train_amaps.shape[0], -1).max(1)
                print('| calibration images sorted by max score (top 10) |')
                for j in np.argsort(cmax)[::-1][:10]:
                    print('    %.1f  %s' % (cmax[j], calib_names[j]))
        del embedding_vectors, calib_vectors

        gt_list = []
        gt_mask_list = []
        test_imgs = []

        # sample a percentage of the test set
        full_dataset = test_dataloader.dataset
        data_len = len(full_dataset)
        used_len = int(data_len * args.data_percentest)
        indices = random.sample(range(data_len), used_len)
        subset = Subset(full_dataset, indices)
        test_dataloader = torch.utils.data.DataLoader(subset, batch_size=test_dataloader.batch_size, shuffle=False)

        # ===== load/build test embeddings (cached together with labels/masks/images for fast reloading in ablations) =====
        emb_test_path = os.path.join(
            args.save_path, 'temp_%s' % args.arch,
            'v4_emb_test_%s_%s_%s_%s_s%d_D%d_t%g.pt' % (class_name, args.embed_mode, args.ldcf_variant,
                                                   args.gate + ('_low' if args.low_simam else '') + ('_E' if args.energy_ch else '') + ('_F3' if args.add_f3 else '') + ('_A2' if args.arch2 else '') + ('' if args.arch2_ablate == 'none' else '_' + args.arch2_ablate),
                                                   args.seed, d, args.data_percentest))
        ldg_diff, ldg_attn = [], []
        if args.vis_ldg and args.embed_mode == 'ldcf':
            ldcf1.keep = True            # last LDCF block (arch2: same-scale block B, resolution H/4)
        if os.path.exists(emb_test_path) and not args.vis_ldg:
            bundle = torch.load(emb_test_path, weights_only=False)
            embedding_vectors = bundle['emb']
            test_imgs = bundle['imgs']
            gt_list = bundle['gt']
            gt_mask_list = bundle['mask']
            img_size = bundle['size']
        else:
            test_embedding_list = []
            img_size = None
            for (x, y, mask) in tqdm(test_dataloader, '| feature extraction | test | %s |' % class_name):
                test_imgs.extend(x.cpu().detach().numpy())
                gt_list.extend(y.cpu().detach().numpy())
                gt_mask_list.extend(mask.cpu().detach().numpy())
                img_size = x.size()[2:]
                with torch.no_grad():
                    _ = model(x.to(device))
                if args.embed_mode == 'padim':
                    emb = build_embedding_padim(outputs[0], outputs[1], outputs[2], idx)
                else:
                    emb = build_embedding(outputs[0], outputs[1], outputs[2], outputs[3],
                                          ldcf1, ldcf2, ldcf3,
                                          w_512_256, w_256_128, w_512_512, idx,
                                          variant=args.ldcf_variant, energy=args.energy_ch, add_f3=args.add_f3, arch2=args.arch2, arch2_ablate=args.arch2_ablate)
                test_embedding_list.append(emb.cpu())
                if args.vis_ldg and args.embed_mode == 'ldcf' and args.ldcf_variant != 'no_ldg':
                    ldg_diff.append(ldcf1.last_diff)
                    ldg_attn.append(ldcf1.last_attn)
                outputs = []
            embedding_vectors = torch.cat(test_embedding_list, 0)
            del test_embedding_list
            torch.save({'emb': embedding_vectors, 'imgs': test_imgs, 'gt': gt_list,
                        'mask': gt_mask_list, 'size': img_size}, emb_test_path)

        # [FFM] test embeddings use the same BN statistics calibrated on the training set (the cache stores features before FFM)
        embedding_vectors = apply_ffm(ffm, embedding_vectors)

        # calculate distance matrix
        inference_start = time.time()
        dist_list = compute_lw_gaussian_score(
            embedding_vectors,
            train_outputs,
            chunk_size=args.score_chunk_size
        )
        del embedding_vectors

        # upsample
        dist_list = torch.tensor(dist_list)
        score_map = F.interpolate(dist_list.unsqueeze(1), size=img_size, mode='bilinear',
                                  align_corners=False).squeeze(1).numpy()

        # apply gaussian smoothing on the score map
        for i in range(score_map.shape[0]):
            score_map[i] = gaussian_filter(score_map[i], sigma=2)
        inference_time = time.time() - inference_start
        n_test = score_map.shape[0]
        per_image_ms = inference_time / max(n_test, 1) * 1000.0
        print('{} inference time: total {:.3f}s | per-image {:.2f} ms (scoring stage, {} imgs)'.format(
            class_name, inference_time, per_image_ms, n_test))

        # ---- per-image end-to-end inference timing (backbone + fusion + scoring + upsampling + smoothing), no cache ----
        e2e_ms = float('nan')
        if args.time_infer:
            per_times = []
            warmup = 2
            for ti, im in enumerate(test_imgs):
                xt = torch.from_numpy(np.asarray(im))[None].to(device)
                if use_cuda:
                    torch.cuda.synchronize()
                t0 = time.time()
                with torch.no_grad():
                    _ = model(xt)
                    if args.embed_mode == 'padim':
                        emb1 = build_embedding_padim(outputs[0], outputs[1], outputs[2], idx)
                    else:
                        emb1 = build_embedding(outputs[0], outputs[1], outputs[2], outputs[3],
                                               ldcf1, ldcf2, ldcf3,
                                               w_512_256, w_256_128, w_512_512, idx,
                                               variant=args.ldcf_variant, energy=args.energy_ch, add_f3=args.add_f3, arch2=args.arch2, arch2_ablate=args.arch2_ablate)
                        if ffm is not None:          # [FFM] end-to-end timing includes FFM
                            emb1 = ffm(emb1)
                d1 = compute_lw_gaussian_score(emb1, train_outputs, chunk_size=args.score_chunk_size)
                d1 = torch.tensor(d1)
                sm = F.interpolate(d1.unsqueeze(1), size=img_size, mode='bilinear',
                                   align_corners=False).squeeze(1).numpy()
                sm[0] = gaussian_filter(sm[0], sigma=2)
                if use_cuda:
                    torch.cuda.synchronize()
                outputs = []
                if ti >= warmup:                       # skip the first warm-up images
                    per_times.append(time.time() - t0)
            if per_times:
                e2e_ms = float(np.mean(per_times) * 1000.0)
                print('{} end-to-end per-image inference: {:.2f} ± {:.2f} ms (n={})'.format(
                    class_name, e2e_ms, float(np.std(per_times) * 1000.0), len(per_times)))

        # Normalization
        max_score = score_map.max()
        min_score = score_map.min()
        scores = (score_map - min_score) / (max_score - min_score + 1e-12)

        # calculate image-level ROC AUC score
        img_scores = scores.reshape(scores.shape[0], -1).max(axis=1)
        gt_list = np.asarray(gt_list)
        fpr, tpr, _ = roc_curve(gt_list, img_scores)
        img_roc_auc = roc_auc_score(gt_list, img_scores)
        total_roc_auc.append(img_roc_auc)
        print('image ROCAUC: %.3f' % (img_roc_auc))
        fig_img_rocauc.plot(fpr, tpr, label='%s img_ROCAUC: %.3f' % (class_name, img_roc_auc), linewidth=4)

        # get optimal threshold
        # binarise masks: in some datasets (e.g. MTDD) resized masks contain values between 0 and 1, whereas the metrics require {0,1}
        gt_mask = (np.asarray(gt_mask_list) > 0.5).astype(np.uint8)
        precision, recall, thresholds = precision_recall_curve(gt_mask.flatten(), scores.flatten())
        a = 2 * precision * recall
        b = precision + recall
        f1 = np.divide(a, b, out=np.zeros_like(a), where=b != 0)
        threshold = thresholds[np.argmax(f1)]

        # calculate per-pixel level ROCAUC
        fpr, tpr, _ = roc_curve(gt_mask.flatten(), scores.flatten())
        per_pixel_rocauc = roc_auc_score(gt_mask.flatten(), scores.flatten())
        total_pixel_roc_auc.append(per_pixel_rocauc)
        print('pixel ROCAUC: %.3f' % (per_pixel_rocauc))

        predictions = (scores > threshold).astype(int)
        f1 = calculate_f1_score(gt_mask.flatten(), predictions.flatten())
        print('F1 Score:', f1)

        gt_mask_np = gt_mask.squeeze(1)
        aupro = compute_pro(gt_mask_np, scores)
        print('PRO AUC: {:.3f}'.format(aupro))

        # machine-readable result line for aggregation (last two columns: scoring-stage ms / end-to-end ms)
        print('RESULT,%s,%s,%s,%d,%.6f,%.6f,%.6f,%.6f,%.3f,%.3f' % (
            args.embed_mode, args.ldcf_variant + ('_simam' if args.gate == 'simam' else '') + ('_low' if args.low_simam else '') + ('_E' if args.energy_ch else '') + ('_F3' if args.add_f3 else '') + ('_A2' if args.arch2 else '') + ('' if args.arch2_ablate == 'none' else '_' + args.arch2_ablate), class_name, args.seed,
            img_roc_auc, per_pixel_rocauc, f1, aupro, per_image_ms, e2e_ms))

        if args.dump_scores:
            # store the raw score maps (smoothed, without min-max normalisation) for the label-free deployment threshold
            dump_dir = os.path.join(args.save_path, 'scores_dump')
            os.makedirs(dump_dir, exist_ok=True)
            amaps_raw = score_map.astype(np.float32)                       # (N, H, W)
            masks_bin = gt_mask_np                                         # (N, H, W) in {0,1}
            labels_arr = np.asarray(gt_list).astype(np.uint8)             # (N,)
            imgs_u8 = np.stack([denormalization(im) for im in test_imgs]).astype(np.uint8)  # (N,H,W,3)
            out_npz = os.path.join(dump_dir, '%s_%s_%s_%s_D%d.npz' % (
                class_name, args.arch, args.embed_mode, args.cov_method, d))
            np.savez_compressed(out_npz, amaps=amaps_raw, masks=masks_bin,
                                labels=labels_arr, imgs=imgs_u8,
                                train_amaps=(train_amaps if train_amaps is not None
                                             else np.zeros((0, 1, 1), np.float32)),
                                calib_names=np.array(calib_names))
            print('dumped scores to: %s' % out_npz)

        fig_pixel_rocauc.plot(fpr, tpr, label='%s ROCAUC: %.3f' % (class_name, per_pixel_rocauc), linewidth=4)
        if not args.no_plot:
            # colour scale: percentiles vis_low and vis_pct of all test scores (shared by all figures, comparable; no labels used)
            vmin_v = float(np.percentile(scores, args.vis_low))
            vmax_v = float(np.percentile(scores, args.vis_pct))
            print('| vis colour scale: [%.3f, %.3f] (%.1f%%, %.1f%% percentiles) |' % (vmin_v, vmax_v, args.vis_low, args.vis_pct))
            sets = {'both': [('', False), ('_inset', True)], 'none': [('', False)], 'only': [('_inset', True)]}[args.inset]
            for sub, ins in sets:   # without insets -> pictures_<arch>; with insets -> pictures_<arch>_inset
                save_dir = args.save_path + '/' + f'pictures_{args.arch}{sub}'
                os.makedirs(save_dir, exist_ok=True)
                plot_fig(test_imgs, scores, gt_mask_list, threshold, save_dir, class_name,
                         vmin=vmin_v, vmax=vmax_v, px_per_mm=args.px_per_mm, inset=ins)

        if args.vis_ldg and ldg_diff:
            ldcf1.keep = False
            plot_ldg(test_imgs, torch.cat(ldg_diff, 0), torch.cat(ldg_attn, 0), scores, gt_mask, np.asarray(gt_list),
                     os.path.join(args.save_path, 'pictures_ldg_%s' % args.arch), class_name,
                     args.vis_low, args.vis_pct)

    print('Average ROCAUC: %.3f' % np.mean(total_roc_auc))
    fig_img_rocauc.set_title('Average image ROCAUC: %.3f' % np.mean(total_roc_auc), fontsize=28)
    fig_img_rocauc.legend(loc="lower right")

    print('Average pixel ROCUAC: %.3f' % np.mean(total_pixel_roc_auc))
    fig_pixel_rocauc.set_title('Average pixel ROCAUC: %.3f' % np.mean(total_pixel_roc_auc), fontsize=28)
    fig_pixel_rocauc.legend(loc="lower right", fontsize=28)

    fig_img_rocauc.legend(loc="lower right", fontsize=28)
    fig_pixel_rocauc.legend(loc="lower right", fontsize=28)

    fig_img_rocauc.set_yticks([0, 0.5, 1])
    fig_pixel_rocauc.set_yticks([0, 0.5, 1])

    fig_img_rocauc.set_xlabel('False Positive Rate', fontsize=28)
    fig_img_rocauc.set_ylabel('True Positive Rate', fontsize=28)
    fig_pixel_rocauc.set_xlabel('False Positive Rate', fontsize=28)
    fig_pixel_rocauc.set_ylabel('True Positive Rate', fontsize=28)

    fig_img_rocauc.tick_params(axis='both', which='major', labelsize=28)
    fig_img_rocauc.tick_params(axis='both', which='minor', labelsize=28)
    fig_pixel_rocauc.tick_params(axis='both', which='major', labelsize=28)
    fig_pixel_rocauc.tick_params(axis='both', which='minor', labelsize=28)

    fig.tight_layout()
    fig.savefig(os.path.join(args.save_path, 'roc_curve.png'), dpi=100)



def plot_ldg(test_imgs, diff, attn, scores, gt_mask, labels, save_dir, class_name, vis_low, vis_pct):
    """Visualisation for the reviewers: difference map |x_h-x_l| (channel mean), gate A and final anomaly map.
    Also reports the means inside / outside the scratches on defective images, showing how the gate responds to scratches and to normal texture."""
    os.makedirs(save_dir, exist_ok=True)
    H, W = scores.shape[1:]
    up = lambda t: F.interpolate(t, size=(H, W), mode='bilinear', align_corners=False)[:, 0].numpy()
    D, A = up(diff.float()), up(attn.float())
    gt = gt_mask.reshape(len(scores), H, W).astype(bool)
    # ---- quantitative: inside vs outside the scratches on defective images; normal images overall ----
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    def stat(M):
        inside = np.concatenate([M[i][gt[i]] for i in pos if gt[i].any()])
        outside = np.concatenate([M[i][~gt[i]] for i in pos if gt[i].any()])
        normal = M[neg].ravel() if len(neg) else np.array([np.nan])
        return inside.mean(), outside.mean(), normal.mean()
    for name, M in [('difference |x_h-x_l|', D), ('gate A', A), ('anomaly map', scores)]:
        a, b, c = stat(M)
        print('| %s | %-22s | scratch %.4f | background (defective imgs) %.4f | normal imgs %.4f | ratio %.2f |'
              % (class_name, name, a, b, c, a / max(b, 1e-12)))
    # ---- image selection: 2 most strongly textured normal images + 2 weakest scratches ----
    imgs = np.stack([denormalization(im) for im in test_imgs])
    tex = np.array([imgs[i].std() for i in range(len(imgs))])
    def take(order, k=2):                            # take k images in order, skipping images identical (or nearly identical) to those already selected
        out = []
        for i in order:
            if all(np.abs(imgs[i].astype(np.float32) - imgs[j].astype(np.float32)).mean() > 1.0 for j in out):
                out.append(int(i))
            if len(out) == k:
                break
        return out
    pick_n = take(neg[np.argsort(tex[neg])[::-1]]) if len(neg) else []
    contrast = np.array([scores[i][gt[i]].mean() - scores[i][~gt[i]].mean() if gt[i].any() else np.inf for i in pos])
    pick_p = take(pos[np.argsort(contrast)]) if len(pos) else []
    pick = pick_n + pick_p
    lo = lambda M: (np.percentile(M, vis_low), np.percentile(M, vis_pct))
    dl, dh = lo(D); sl, sh = lo(scores)
    al, ah = np.percentile(A, 1.0), np.percentile(A, 99.5)   # the gate varies very little, so its display range is stretched; report the range in the caption
    print('| %s | gate A display range: [%.3f, %.3f] |' % (class_name, al, ah))
    titles = ['Input', 'Ground truth', 'Difference $|x_h-x_l|$', 'Gate $A$', 'Anomaly map']
    def row(axs, i):
        axs[0].imshow(imgs[i]); axs[1].imshow(gt[i], cmap='gray', vmin=0, vmax=1)
        axs[2].imshow(D[i], cmap='jet', vmin=dl, vmax=dh)
        axs[3].imshow(A[i], cmap='jet', vmin=al, vmax=ah)
        axs[4].imshow(imgs[i]); axs[4].imshow(scores[i], cmap='jet', vmin=sl, vmax=sh, alpha=0.7)
        for a in axs: a.set_xticks([]); a.set_yticks([])
    if pick:
        # full journal width ~17.4 cm (6.85 in), 9 pt fonts: final size when inserted without scaling
        fig, ax = plt.subplots(len(pick), 5, figsize=(6.85, 1.42 * len(pick) + 0.25))
        ax = np.atleast_2d(ax)
        for r, i in enumerate(pick):
            row(ax[r], i)
            ax[r, 0].set_ylabel('Normal' if labels[i] == 0 else 'Weak scratch', fontsize=9)
        for c in range(5):
            ax[0, c].set_title(titles[c], fontsize=9)
        fig.tight_layout(pad=0.3, w_pad=0.2, h_pad=0.3)
        fig.savefig(os.path.join(save_dir, '%s_ldg_summary.png' % class_name), dpi=600)
        fig.savefig(os.path.join(save_dir, '%s_ldg_summary.pdf' % class_name))
        plt.close(fig)
    for i in range(len(scores)):                      # one figure per test image
        fig, ax = plt.subplots(1, 5, figsize=(16, 3.4))
        row(ax, i)
        for c in range(5):
            ax[c].set_title(titles[c], fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(save_dir, '%s_%d.png' % (class_name, i)), dpi=150)
        plt.close(fig)
    print('| LDG visualisations saved to %s |' % save_dir)

def plot_fig(test_img, scores, gts, threshold, save_dir, class_name,
             vmin=None, vmax=None, px_per_mm=None, inset=True, dpi=300):
    """
    Publication-quality visualisation:
      - all figures share a fixed colour scale vmin/vmax (comparable across samples) and one colorbar;
      - the defect region is located automatically and shown in a zoomed inset, to make weak/small defects visible;
      - optional scale bar (requires px_per_mm);
      - larger fonts and standard titles; the input scores are not modified (metrics are unaffected).
    """
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
    num = len(scores)
    # fixed colour scale, consistent across samples
    if vmin is None:
        vmin = float(np.min(scores))
    if vmax is None:
        vmax = float(np.max(scores))
    norm = matplotlib.colors.Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap('jet')
    titles = ['Input', 'Ground truth', 'Anomaly heat map', 'Predicted mask', 'Overlay']

    for i in range(num):
        img = denormalization(test_img[i])
        gt = gts[i].transpose(1, 2, 0).squeeze()
        amap = scores[i]                                   # not modified in place
        H, W = amap.shape

        mask = (amap > threshold).astype(np.uint8)
        mask = morphology.opening(mask, morphology.disk(4))
        vis_img = mark_boundaries(img, mask, color=(1, 0, 0), mode='thick')

        fig_img, ax_img = plt.subplots(1, 5, figsize=(16, 3.4))
        fig_img.subplots_adjust(right=0.9, wspace=0.06)
        for ax_i in ax_img:
            ax_i.set_xticks([]); ax_i.set_yticks([])

        ax_img[0].imshow(img)
        ax_img[1].imshow(gt, cmap='gray', vmin=0, vmax=1)
        ax_img[2].imshow(img)
        im = ax_img[2].imshow(amap, cmap=cmap, norm=norm, alpha=0.7, interpolation='nearest')
        ax_img[3].imshow(mask, cmap='gray', vmin=0, vmax=1)
        ax_img[4].imshow(vis_img)
        for c in range(5):
            ax_img[c].set_title(titles[c], fontsize=13)

        # ---- zoomed inset centred on the defect centroid (heat-map peak if no GT) ----
        if inset:
            if gt.sum() > 0:
                ys, xs = np.where(gt > 0)
                cy, cx = int(ys.mean()), int(xs.mean())
            else:
                cy, cx = np.unravel_index(int(np.argmax(amap)), amap.shape)
            half = max(H, W) // 6
            y0, y1 = max(0, cy - half), min(H, cy + half)
            x0, x1 = max(0, cx - half), min(W, cx + half)
            # one zoomed inset in each of the Input and Heat map columns
            for col, base in [(0, img), (2, None)]:
                axins = inset_axes(ax_img[col], width='45%', height='45%', loc='lower right')
                if base is not None:
                    axins.imshow(img)
                else:
                    axins.imshow(img)
                    axins.imshow(amap, cmap=cmap, norm=norm, alpha=0.7, interpolation='nearest')
                axins.set_xlim(x0, x1); axins.set_ylim(y1, y0)
                axins.set_xticks([]); axins.set_yticks([])
                for spine in axins.spines.values():
                    spine.set_edgecolor('yellow'); spine.set_linewidth(1.5)
                mark_inset(ax_img[col], axins, loc1=2, loc2=4, fc='none', ec='yellow', lw=1.0)

        # ---- scale bar (requires px_per_mm) ----
        if px_per_mm is not None:
            bar_mm = 1.0
            bar_px = bar_mm * px_per_mm
            x_start = W * 0.06
            y_pos = H * 0.92
            ax_img[0].plot([x_start, x_start + bar_px], [y_pos, y_pos], color='white', lw=3)
            ax_img[0].text(x_start + bar_px / 2, y_pos - H * 0.03, '%g mm' % bar_mm,
                           color='white', ha='center', va='bottom', fontsize=10)

        # ---- shared colorbar (common scale) ----
        cbar_ax = fig_img.add_axes([0.915, 0.15, 0.012, 0.7])
        cb = fig_img.colorbar(im, cax=cbar_ax)
        cb.set_label('Anomaly score', fontsize=11)
        cb.ax.tick_params(labelsize=9)

        fig_img.savefig(os.path.join(save_dir, '%s_%d.png' % (class_name, i)),
                        dpi=dpi, bbox_inches='tight')
        plt.close(fig_img)


def denormalization(x):
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    x = (((x.transpose(1, 2, 0) * std) + mean) * 255.).astype(np.uint8)
    return x


def embedding_concat(x, y):
    """Vectorised version: no Python loop or explicit zeros allocation; numerically identical to the original implementation."""
    B, C1, H1, W1 = x.size()
    _, C2, H2, W2 = y.size()
    s = H1 // H2
    x = F.unfold(x, kernel_size=s, dilation=1, stride=s)        # (B, C1*s*s, H2*W2)
    x = x.view(B, C1, s * s, H2, W2)
    y = y.unsqueeze(2).expand(-1, -1, s * s, -1, -1)            # (B, C2, s*s, H2, W2)
    z = torch.cat([x, y], dim=1)                               # (B, C1+C2, s*s, H2, W2)
    z = z.view(B, (C1 + C2) * s * s, H2 * W2)
    z = F.fold(z, kernel_size=s, output_size=(H1, W1), stride=s)
    return z


def embedding_add(x, y):
    B, C1, H1, W1 = x.size()
    _, C2, H2, W2 = y.size()

    assert C1 == C2, "Channel numbers of x and y must be the same for addition."

    if H1 == H2 and W1 == W2:
        return x + y

    if H1 > H2 or W1 > W2:
        y_resized = F.interpolate(y, size=(H1, W1), mode='nearest')
        return x + y_resized

    x_resized = F.interpolate(x, size=(H2, W2), mode='nearest')
    return x_resized + y


def calculate_f1_score(predictions, ground_truth):
    f1 = f1_score(predictions, ground_truth)
    return f1


def calc_pro(binary_maps: ndarray, gt_masks: ndarray):
    pros = []
    for binary_map, gt_mask in zip(binary_maps, gt_masks):
        for region in measure.regionprops(measure.label(gt_mask)):
            axes0_ids = region.coords[:, 0]
            axes1_ids = region.coords[:, 1]
            tp_pixels = binary_map[axes0_ids, axes1_ids].sum()
            pros.append(tp_pixels / region.area)
    return np.array(pros).mean()


def conv_custom(input_tensor, weights, bias=None):
    """Uses functional F.conv2d instead of creating a new nn.Conv2d each call (faster, no extra graph, no_grad friendly)."""
    kh, kw = weights.shape[2], weights.shape[3]
    if kh == 1 and kw == 1:
        padding = 0
    elif kh == 3 and kw == 3:
        padding = 1
    else:
        raise ValueError("Unsupported kernel size. Only 1x1 and 3x3 are supported.")
    return F.conv2d(input_tensor, weights, bias=bias, stride=1, padding=padding)


def compute_pro(masks: ndarray, amaps: ndarray, num_th: int = 200) -> float:
    """
    Compute the area under the curve of per-region overlapping (PRO) with FPR from 0 to 0.3.
    Optimisation: connected components of each mask are labelled once (not at every threshold); results are collected in a list and turned into a DataFrame once.
    """
    assert isinstance(amaps, ndarray), "type(amaps) must be ndarray"
    assert isinstance(masks, ndarray), "type(masks) must be ndarray"
    assert amaps.ndim == 3, "amaps.ndim must be 3 (num_test_data, h, w)"
    assert masks.ndim == 3, "masks.ndim must be 3 (num_test_data, h, w)"
    assert amaps.shape == masks.shape, "amaps.shape and masks.shape must be same"
    assert set(np.unique(masks)).issubset({0, 1}), "masks must be binary {0, 1}"
    assert isinstance(num_th, int), "type(num_th) must be int"

    # connected components of each mask, computed once (unchanged across thresholds)
    region_list = [measure.regionprops(measure.label(m)) for m in masks]
    inverse_masks = 1 - masks
    inv_sum = inverse_masks.sum()

    min_th, max_th = amaps.min(), amaps.max()
    delta = (max_th - min_th) / num_th

    rows = []
    for th in np.arange(min_th, max_th, delta):
        binary_amaps = amaps > th

        pros = []
        for binary_amap, regions in zip(binary_amaps, region_list):
            for region in regions:
                coords = region.coords
                tp_pixels = binary_amap[coords[:, 0], coords[:, 1]].sum()
                pros.append(tp_pixels / region.area)

        fp_pixels = np.logical_and(inverse_masks, binary_amaps).sum()
        fpr = fp_pixels / inv_sum
        rows.append({"pro": np.mean(pros) if pros else 0.0, "fpr": fpr, "threshold": th})

    df = pd.DataFrame(rows)
    df = df[df["fpr"] <= 0.3].copy()
    df["fpr"] = df["fpr"] / df["fpr"].max()
    pro_auc = auc(df["fpr"], df["pro"])
    return pro_auc


if __name__ == '__main__':
    main()
