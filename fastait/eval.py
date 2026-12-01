"""Extract defect regions and evaluate result images with extensible metrics."""

import numpy as np
import torch

from .metrics import EvaluationContext, registered_metrics


def evaluate(
    images: torch.Tensor,
    mask: torch.Tensor | None = None,
    *,
    eval_context: EvaluationContext | None = None,
) -> tuple[dict, EvaluationContext]:
    """
    Evaluate each image and connected defect using every registered metric.

    Parameters:
        images (torch.Tensor): Floating-point image (H, W) or image set
            (N, H, W). N may represent frames, frequencies, or components.
        mask (torch.Tensor): Boolean (H, W) defect mask on the image device.
        eval_context (EvaluationContext or None): Previous context whose geometry
            is reused with new images of the same spatial shape and device.
            Provide either mask or eval_context.

    Returns:
        tuple[dict, EvaluationContext]: Results and the context used to compute
            them. The context exposes images, mask, defects,
            and lazily cached regions, boundaries and image statistics.
            Defect masks are available only in context.defects.
            Results contain defect IDs mapped to 'bbox' as
            (top, bottom, left, right) with exclusive bottom/right, and a result
            per metric name containing 'values' (a float64 NumPy array with one value per image),
            'best_value', and 'best_index' (zero-based within images).
            The best image maximizes or minimizes according to Metric.high_is_better;
            ties select the first image. A 2D input yields one value.
            Each metric handles invalid data independently. SNR metrics return
            NaN for missing noise or nonfinite signal/noise pixels. Nonfinite metric values cannot
            be selected as best. If none are finite, best_index is None and
            best_value is NaN. A mask with no defects returns ({}, context).

    Raises:
        TypeError: Invalid array types/dtypes, or nonscalar
            metric return values.
        ValueError: Missing or conflicting geometry sources, invalid dimensions,
            or a mismatch in spatial shape or device. Exceptions from metrics propagate.

    Example:
        results, context = evaluate(images, mask)
        best = results[1]['SNR_A']
        print(best['best_value'], best['best_index'])
    """

    if (mask is None) == (eval_context is None):
        raise ValueError('Provide exactly one of mask or eval_context.')
    if eval_context is None:
        context = EvaluationContext(images, mask=mask)
    else:
        context = EvaluationContext(images, eval_context=eval_context)
    metrics = registered_metrics()
    results = {
        defect_id: {'bbox': defect['bbox']}
        for defect_id, defect in context.defects.items()
    }

    for defect_result in results.values():
        for metric in metrics:
            values = torch.full((len(context.images),), torch.nan,
                                dtype=torch.float64, device=images.device)
            defect_result[metric.name] = {'values': values}

    if results and metrics:
        for image_index in range(len(context.images)):
            for defect_id, result in results.items():
                for metric in metrics:
                    value = metric.function(context, image_index, defect_id)
                    if isinstance(value, torch.Tensor):
                        valid = value.ndim == 0 and not (
                            value.is_complex() or value.dtype == torch.bool
                        )
                        value = value.detach()
                    else:
                        value = np.asarray(value)
                        valid = value.ndim == 0 and value.dtype.kind in 'iuf'
                        if valid:
                            value = float(value)
                    if not valid:
                        raise TypeError(f'Metric {metric.name!r} must return a real scalar.')
                    result[metric.name]['values'][image_index] = value

    series = [
        (metric, result[metric.name])
        for result in results.values()
        for metric in metrics
    ]
    if series:
        values = torch.stack([entry['values'] for _, entry in series])
        finite = torch.isfinite(values)
        high_is_better = torch.tensor([metric.high_is_better for metric, _ in series],
                                device=values.device)[:, None]
        scores = torch.where(high_is_better, values, -values).masked_fill(~finite, -torch.inf)
        indices = scores.argmax(dim=1).masked_fill(~finite.any(dim=1), -1)
        values_cpu = values.cpu().numpy()
        indices_cpu = indices.cpu().tolist()
        for (_, entry), values, best in zip(series, values_cpu, indices_cpu):
            entry['values'] = values
            entry['best_index'] = best if best >= 0 else None
            entry['best_value'] = float(values[best]) if best >= 0 else np.nan
    return results, context
