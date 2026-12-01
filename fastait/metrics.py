"""Metric definitions, contexts, and reusable SNR calculations."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
import torch
import math
from kornia.contrib import connected_components_union_find, distance_transform
from kornia.filters import spatial_gradient
from kornia.morphology import erosion


class EvaluationContext:
    """Hold one image sequence and the geometry used to evaluate its defects.

    Treat images, masks and cached tensors as read-only. A new context can
    share defect masks, bounding boxes, SNR regions and contours with a prior
    context. Each image sequence has its own cache of SNR statistics.
    """

    def __init__(
        self,
        images: torch.Tensor,
        *,
        mask: torch.Tensor | None = None,
        eval_context: EvaluationContext | None = None,
    ):
        """Accept (H, W) or (N, H, W) images and exactly one named geometry source.

        The boolean mask or prior context must match the image height, width
        and device. A single image is stored as a sequence of length one.
        """
        if not isinstance(images, torch.Tensor) or not images.is_floating_point():
            raise TypeError('images must be a floating-point PyTorch tensor.')
        if images.ndim not in (2, 3) or any(size == 0 for size in images.shape):
            raise ValueError('images must have nonempty shape (H, W) or (N, H, W).')
        if (mask is None) == (eval_context is None):
            raise ValueError('Provide exactly one of mask or eval_context.')
        if eval_context is not None and not isinstance(eval_context, EvaluationContext):
            raise TypeError('eval_context must be an EvaluationContext.')
        if isinstance(mask, EvaluationContext):
            raise TypeError('Pass an EvaluationContext using eval_context=.')
        if mask is not None and (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool):
            raise TypeError('mask must be a boolean PyTorch tensor.')

        self.images = images[None] if images.ndim == 2 else images
        self.cache = {}
        if eval_context is not None:
            if images.device != eval_context.mask.device or images.shape[-2:] != eval_context.mask.shape:
                raise ValueError('A reused context must have the same height and width as images and match their device.')
            self.mask = eval_context.mask
            self.defects = eval_context.defects
            self._geometry_cache = eval_context._geometry_cache
        else:
            if mask.shape != images.shape[-2:]:
                raise ValueError('mask must have the same height and width as images.')
            if images.device != mask.device:
                raise ValueError('images and mask must be on the same device.')
            self.mask = mask
            self.defects = extract_defects(mask)
            self._geometry_cache = {}

    @staticmethod
    def cached(cache, key, compute):
        """Compute and store a missing entry, then return its cached value."""
        if key not in cache:
            cache[key] = compute()
        return cache[key]


@dataclass(frozen=True)
class Metric:
    """
    Describe an independent metric evaluated for an image and defect.

    Parameters:
        name (str): Unique result key.
        function (callable): Receives (context, image_index, defect_id): the evaluation
            context and explicit image and defect indices. Returns a real scalar, or NaN when undefined.
            Each metric chooses its pixels, preprocessing, and handling of
            nonfinite values. Exceptions propagate. Treat inputs as read-only.
        high_is_better (bool): Whether larger values are better; False selects minima.
    """

    name: str
    function: Callable[[EvaluationContext, int, int], float | torch.Tensor]
    high_is_better: bool = True


_registry: dict[str, Metric] = {}


def register_metric(name: str, *, high_is_better: bool = True):
    """Return a decorator that registers the function under a unique result name.

    The decorator returns the original function. During evaluation,
    high_is_better selects the largest finite value when true and the
    smallest finite value when false.
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError('Metric names must be nonempty strings.')
    if not isinstance(high_is_better, bool):
        raise TypeError(f'Metric {name!r}: high_is_better must be boolean.')

    def decorate(function):
        if name in _registry or name in {'mask', 'bbox'}:
            raise ValueError(f'Duplicate or reserved metric name: {name!r}.')
        if not callable(function):
            raise TypeError(f'Metric {name!r} must have a callable function.')
        _registry[name] = Metric(name, function, high_is_better)
        return function

    return decorate


def registered_metrics() -> tuple[Metric, ...]:
    """Return a snapshot of the registered metrics in registration order."""
    return tuple(_registry.values())


def extract_defects(mask: torch.Tensor) -> dict:
    """
    Extract eight-connected defects without metric-specific preprocessing.

    Parameters:
        mask (torch.Tensor): Nonempty boolean mask (H, W) on CPU or CUDA.

    Returns:
        dict: Defect IDs (starting at 1) mapped to dictionaries with 'mask' and
            'bbox'. The mask is boolean (H, W). The bounding box is
            (top, bottom, left, right), with exclusive bottom/right bounds,
            so image[top:bottom, left:right] crops the defect's location.
            A mask with no defects returns {}. No SNR regions are computed.

    Raises:
        TypeError: mask is not a boolean PyTorch tensor.
        ValueError: mask is not two-dimensional or has an empty dimension.
    """
    if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool:
        raise TypeError('mask must be a boolean PyTorch tensor.')
    if mask.ndim != 2 or any(size == 0 for size in mask.shape):
        raise ValueError('mask must have nonempty shape (H, W).')

    labels = connected_components_union_find(mask[None, None])[0, 0]
    height, width = mask.shape
    flat = labels.flatten()
    positions = torch.arange(flat.numel(), device=mask.device)
    first = torch.full((flat.numel() + 1,), flat.numel(), device=mask.device, dtype=flat.dtype)
    first.scatter_reduce_(0, flat, positions, reduce='amin')
    ids = (first[1:] < flat.numel()).nonzero(as_tuple=True)[0] + 1
    ids = ids[first[ids].argsort()]

    rows = positions // width
    cols = positions % width
    limits = []
    for coords, default, reduction in (
        (rows, height, 'amin'), (rows + 1, 0, 'amax'),
        (cols, width, 'amin'), (cols + 1, 0, 'amax'),
    ):
        bounds = torch.full_like(first, default)
        bounds.scatter_reduce_(0, flat, coords, reduce=reduction)
        limits.append(bounds[ids])
    boxes = torch.stack(limits, dim=1).tolist()
    return {
        index: {'mask': labels == label, 'bbox': tuple(box)}
        for index, (label, box) in enumerate(zip(ids.unbind(), boxes), start=1)
    }



def _dilate_from_area(region: torch.Tensor) -> torch.Tensor:
    """Dilate a 2D boolean mask by a radius derived from its area."""
    radius = (region.sum(dtype=torch.float64) / math.pi).sqrt().ceil()
    distances = distance_transform(region[None, None].to(torch.float64))[0, 0]
    return distances <= radius


def snr_regions(context: EvaluationContext, defect_id: int) -> dict:
    """Return the defect mask, transition band, noise mask and outer dilation.

    The first dilation surrounds the signal with a transition band. The
    second adds a noise band that excludes every labeled defect. Signal
    and noise areas count pixels. All images share these masks and counts.
    """
    cache = context._geometry_cache
    key = ('snr_regions', defect_id)
    if key in cache:
        return cache[key]

    signal = context.defects[defect_id]['mask']
    exclusion = _dilate_from_area(signal)
    outer = _dilate_from_area(exclusion)
    noise = outer & ~exclusion & ~context.mask

    signal_area, noise_area = torch.stack((signal.sum(), noise.sum())).tolist()

    regions = {
        'signal': signal,
        'transient': exclusion & ~signal,
        'noise': noise,
        'sound_outer': outer,
        'signal_area': signal_area,
        'noise_area': noise_area,
    }
    cache[key] = regions
    return regions


def snr_statistics(context: EvaluationContext, image_index: int, defect_id: int):
    """Cache float64 means and population standard deviations for signal and noise.

    All four scalars are NaN if the noise region is empty or either region
    contains a nonfinite pixel.
    """
    key = ('snr_statistics', image_index, defect_id)
    if key in context.cache:
        return context.cache[key]

    image = context.images[image_index]
    regions = snr_regions(context, defect_id)
    signal = image[regions['signal']].to(torch.float64)
    noise = image[regions['noise']].to(torch.float64)
    if noise.numel() == 0:
        statistics = dict.fromkeys(
            ('signal_mean', 'noise_mean', 'signal_std', 'noise_std'),
            signal.new_full((), torch.nan),
        )
    else:
        valid = torch.isfinite(signal).all() & torch.isfinite(noise).all()
        signal_std, signal_mean = torch.std_mean(signal, correction=0)
        noise_std, noise_mean = torch.std_mean(noise, correction=0)
        statistics = {
            'signal_mean': signal_mean.masked_fill(~valid, torch.nan),
            'noise_mean': noise_mean.masked_fill(~valid, torch.nan),
            'signal_std': signal_std.masked_fill(~valid, torch.nan),
            'noise_std': noise_std.masked_fill(~valid, torch.nan),
        }

    context.cache[key] = statistics
    return statistics


@register_metric('SNR_A', high_is_better=True)
def snr_a(context: EvaluationContext, image_index: int, defect_id: int) -> torch.Tensor:
    """Return linear SNR_A using the cached statistics for this image and defect.

    Uses |mean(signal) - mean(noise)| / (std(noise) + 1e-8).
    Returns NaN for missing noise or nonfinite SNR pixels.
    """
    stats = snr_statistics(context, image_index, defect_id)
    return abs(stats['signal_mean'] - stats['noise_mean']) / (stats['noise_std'] + 1e-8)


@register_metric('SNR_B', high_is_better=True)
def snr_b(context: EvaluationContext, image_index: int, defect_id: int) -> torch.Tensor:
    """Return linear SNR_B using the cached statistics for this image and defect.

    Uses |mean(signal) - mean(noise)| / (sqrt((std(signal)**2 + std(noise)**2) / 2) + 1e-8).
    Returns NaN for missing noise or nonfinite SNR pixels.
    """
    stats = snr_statistics(context, image_index, defect_id)
    variance = (stats['signal_std'] ** 2 + stats['noise_std'] ** 2) / 2
    return abs(stats['signal_mean'] - stats['noise_mean']) / (variance.sqrt() + 1e-8)


@register_metric('WEBER_CONTRAST', high_is_better=True)
def weber_contrast(context: EvaluationContext, image_index: int, defect_id: int) -> torch.Tensor:
    """Return absolute Weber contrast using cached signal and noise means.

    Computes abs((signal_mean - noise_mean) / noise_mean), with the signal
    representing the object and noise representing the background. Returns
    NaN for a zero background mean, missing noise, or nonfinite region pixels.
    """
    stats = snr_statistics(context, image_index, defect_id)
    signal = stats['signal_mean']
    background = stats['noise_mean']
    contrast = ((signal - background) / background).abs()
    return contrast.masked_fill(background == 0, torch.nan)


def _defect_boundary(mask):
    """Compute the inner eight-neighbor boundary, treating pixels outside the image as background."""
    if isinstance(mask, torch.Tensor):
        if mask.is_cuda:
            kernel = torch.ones((3, 3), device=mask.device)
            eroded = erosion(mask[None, None].float(), kernel, border_type='constant',
                             border_value=0)[0, 0].bool()
            return mask & ~eroded
        return torch.as_tensor(_defect_boundary(mask.cpu().numpy()), device=mask.device)
    return mask & ~ndimage.binary_erosion(
        mask, structure=np.ones((3, 3), dtype=bool), border_value=0,
    )


def boundary(context: EvaluationContext, defect_id: int):
    """Return the cached inner boundary of one defect."""
    return context.cached(
        context._geometry_cache, ('boundary', defect_id),
        lambda: _defect_boundary(context.defects[defect_id]['mask']),
    )


@register_metric('BOUNDARY_GRADIENT_ENERGY', high_is_better=True)
def boundary_gradient_energy(context: EvaluationContext, image_index: int, defect_id: int) -> torch.Tensor:
    """Return mean squared Sobel gradient magnitude on the defect's inner boundary.

    For finite input images, normalize the full image to [0, 1] and apply
    unnormalized 3x3 Sobel kernels with replicated edge pixels. Average
    Gx² + Gy² over the cached inner contour. Constant images yield zero.
    """
    image = context.images[image_index].to(torch.float64)
    low, high = torch.aminmax(image)
    scale = torch.where(high == low, 1.0, high - low)
    normalized = (image - low) / scale
    gradients = spatial_gradient(normalized[None, None], mode='sobel', normalized=False)[0, 0]
    energy = gradients.square().sum(dim=0)
    return energy[boundary(context, defect_id)].mean()
