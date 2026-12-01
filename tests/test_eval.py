import numpy as np
import pytest
import torch

from fastait.eval import evaluate
import fastait.metrics as metric_definitions
from fastait.metrics import EvaluationContext, register_metric, snr_a, snr_regions, snr_statistics
from fastait.metrics import boundary as defect_boundary


def test_snr_formulas_and_best_indices():
    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    base = np.indices(mask.shape).sum(axis=0).astype(float)
    output = np.stack([base, base.copy()])
    output[1, mask] += 20
    results, context = evaluate(torch.from_numpy(output), torch.from_numpy(mask))
    result = results[1]
    regions = snr_regions(context, 1)
    noise = regions['noise'].numpy()
    assert not np.any(noise & mask)
    assert not np.any(noise & regions['transient'].numpy())
    for index, frame in enumerate(output):
        s, n = frame[mask], frame[noise]
        difference = abs(s.mean() - n.mean())
        assert result['SNR_A']['values'][index] == pytest.approx(difference / (n.std() + 1e-8))
        assert result['SNR_B']['values'][index] == pytest.approx(
            difference / (np.sqrt((s.var() + n.var()) / 2) + 1e-8), rel=1e-12
        )
    assert result['SNR_A']['best_index'] == result['SNR_B']['best_index'] == 1
    single = evaluate(torch.as_tensor(output[1], dtype=torch.float64), torch.from_numpy(mask))[0][1]
    assert single['SNR_A']['best_index'] == 0
    assert single['SNR_A']['best_value'] == result['SNR_A']['best_value']


def test_connected_defects_and_invalid_results():
    mask = np.zeros((21, 21), dtype=bool)
    mask[5, 5] = mask[6, 6] = mask[15, 15] = True
    result, context = evaluate(torch.as_tensor(np.ones(mask.shape), dtype=torch.float64), torch.from_numpy(mask))
    assert len(result) == 2
    assert context.defects[1]['mask'].sum() == 2
    assert all('mask' not in defect for defect in result.values())
    for defect_id, defect in result.items():
        regions = snr_regions(context, defect_id)
        assert not np.any(regions['noise'].numpy() & mask)
    assert evaluate(torch.as_tensor(np.ones(mask.shape), dtype=torch.float64), torch.from_numpy(np.zeros_like(mask)))[0] == {}
    for output, defect_mask in [(np.full(mask.shape, np.nan), mask), (np.ones(mask.shape), np.ones_like(mask))]:
        snr = evaluate(torch.as_tensor(output, dtype=torch.float64), torch.from_numpy(defect_mask))[0][1]['SNR_A']
        assert snr['best_index'] is None
        assert np.isnan(snr['best_value'])


@pytest.mark.parametrize('output,mask,error', [
    (np.ones((2, 2)), np.ones((2, 2), dtype=bool), TypeError),
    ([[1]], np.ones((1, 1), dtype=bool), TypeError),
    (torch.ones((2, 2)), torch.ones((2, 2)), TypeError),
    (torch.ones((2, 2)), np.ones((2, 2), dtype=bool), TypeError),
    (torch.as_tensor(np.ones((2, 2), dtype=complex)), np.zeros((2, 2), dtype=bool), TypeError),
    (torch.as_tensor(np.ones((2,))), torch.zeros((2, 2), dtype=torch.bool), ValueError),
    (torch.ones((2, 2)), torch.zeros((3, 2), dtype=torch.bool), ValueError),
    (torch.as_tensor(np.ones((0, 2, 2))), torch.zeros((2, 2), dtype=torch.bool), ValueError),
])
def test_invalid_inputs(output, mask, error):
    with pytest.raises(error):
        evaluate(output, mask)[0]


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.setattr(metric_definitions, '_registry', metric_definitions._registry.copy())


def test_custom_metrics_and_minimization(isolated_registry):

    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    images = np.ones((3, 21, 21))
    images[:, mask] = np.array([[4], [2], [2]])
    register_metric('Error', high_is_better=False)(lambda ctx, i, d: abs(ctx.images[i][ctx.defects[d]['mask']].mean() - 1))
    result = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0][1]
    np.testing.assert_equal(result['Error']['values'], [3, 1, 1])
    assert result['Error']['best_index'] == 1
    assert result['Error']['best_value'] == 1
    assert 'best_snr' not in result['SNR_A']


def test_geometry_without_evaluation():
    from fastait.metrics import extract_defects

    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    extracted = extract_defects(torch.from_numpy(mask))
    context = EvaluationContext(torch.ones(mask.shape), mask=torch.from_numpy(mask))
    torch.testing.assert_close(extracted[1]['mask'], context.defects[1]['mask'])
    assert extracted[1]['bbox'] == context.defects[1]['bbox'] == (10, 11, 10, 11)


def test_global_default_metric_extension(isolated_registry):
    @register_metric('Mean')
    def mean(context, index, defect_id):
        return context.images[index][context.defects[defect_id]['mask']].mean()

    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    assert evaluate(torch.as_tensor(np.ones(mask.shape), dtype=torch.float64), torch.from_numpy(mask))[0][1]['Mean']['best_value'] == 1


def test_invalid_metric_definitions():
    with pytest.raises(TypeError):
        register_metric('Valid')(None)
    with pytest.raises(ValueError):
        register_metric('')
    with pytest.raises(ValueError, match='Duplicate'):
        register_metric('SNR_A')(snr_a)


@pytest.mark.parametrize('value', [[1, 2], complex(1, 2)])
def test_invalid_metric_returns(value, isolated_registry):
    register_metric('Invalid')(lambda ctx, i, d: value)
    mask = torch.ones((5, 5), dtype=torch.bool)
    with pytest.raises(TypeError, match='real scalar'):
        evaluate(torch.ones(mask.shape), mask)


def test_custom_metric_nonfinite_values(isolated_registry):

    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    images = np.ones((2, 21, 21))
    images[1, mask] = 2
    register_metric('Custom')(lambda ctx, i, d: np.inf if ctx.images[i][ctx.defects[d]['mask']].mean() == 1 else 5.)
    result = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0][1]['Custom']
    assert result['best_index'] == 1
    assert result['best_value'] == 5


def test_no_snr_preprocessing_for_other_metrics(monkeypatch):
    import importlib
    module = importlib.import_module('fastait.metrics')

    def unexpected(*args):
        raise AssertionError('SNR preprocessing should not run')

    monkeypatch.setattr(module, '_dilate_from_area', unexpected)
    mask = np.ones((5, 5), dtype=bool)
    assert set(module.extract_defects(torch.from_numpy(mask))) == {1}
    monkeypatch.setattr(module, '_registry', {})
    register_metric('Mean')(lambda ctx, i, d: ctx.images[i][ctx.defects[d]['mask']].mean())
    result = evaluate(torch.as_tensor(np.ones((2, 5, 5)), dtype=torch.float64), torch.from_numpy(mask))[0][1]
    np.testing.assert_equal(result['Mean']['values'], [1, 1])
    assert set(result) == {'bbox', 'Mean'}


def test_snr_regions_cached_across_metrics_and_images(monkeypatch):
    import importlib
    module = importlib.import_module('fastait.metrics')
    original = module._dilate_from_area
    calls = []

    def tracked(region):
        calls.append(1)
        return original(region)

    monkeypatch.setattr(module, '_dilate_from_area', tracked)
    mask = np.zeros((21, 21), dtype=bool)
    mask[5, 5] = mask[15, 15] = True
    images = np.ones((3, 21, 21))
    evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0]
    assert len(calls) == 4  # Two dilations per defect, shared by both SNRs and all images.
    evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0]
    assert len(calls) == 8  # A new call has its own cache.


def test_invalid_snr_does_not_skip_independent_metric(isolated_registry):
    mask = np.ones((5, 5), dtype=bool)  # No noise pixels exist.
    register_metric('Area')(lambda ctx, i, d: ctx.defects[d]['mask'].sum())
    result = evaluate(torch.as_tensor(np.ones(mask.shape), dtype=torch.float64), torch.from_numpy(mask))[0][1]
    assert np.isnan(result['SNR_A']['best_value'])
    assert result['Area']['best_value'] == 25


def test_defect_bboxes_at_boundaries_and_diagonal_connectivity():
    from fastait.metrics import extract_defects

    mask = np.zeros((7, 9), dtype=bool)
    mask[0, 0] = mask[1, 1] = True
    mask[5:7, 6:9] = True
    with pytest.raises(TypeError, match='boolean PyTorch tensor'):
        extract_defects(mask)
    defects = extract_defects(torch.from_numpy(mask))
    assert all(isinstance(defect['mask'], torch.Tensor) for defect in defects.values())
    assert set(defects) == {1, 2}
    assert defects[1]['bbox'] == (0, 2, 0, 2)
    assert defects[2]['bbox'] == (5, 7, 6, 9)
    for defect in defects.values():
        assert set(defect) == {'mask', 'bbox'}
        top, bottom, left, right = defect['bbox']
        crop = defect['mask'][top:bottom, left:right]
        assert crop.sum() == defect['mask'].sum()
        assert crop[0].any() and crop[-1].any()
        assert crop[:, 0].any() and crop[:, -1].any()
    assert extract_defects(torch.zeros(mask.shape, dtype=torch.bool)) == {}


def test_bbox_is_reserved_metric_name():

    with pytest.raises(ValueError, match='reserved'):
        register_metric('bbox')(lambda ctx, i, d: 1)


def test_snr_statistics_are_shared_per_image_and_defect(isolated_registry):

    mask = np.zeros((21, 21), dtype=bool)
    mask[5, 5] = mask[15, 15] = True
    images = np.indices((21, 21)).sum(axis=0).astype(float)[None] * np.array([1, 2, 3])[:, None, None]
    seen = {}
    contexts = {}

    @register_metric('Inspect')
    def inspect(ctx, i, d):
        first = snr_statistics(ctx, i, d)
        assert first is snr_statistics(ctx, i, d)
        seen[d, i] = first
        contexts[d] = ctx
        return first['signal_mean']

    results, context = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))
    assert len(seen) == 6
    assert all(ctx is context for ctx in contexts.values())
    for defect_id in context.defects:
        for index, image in enumerate(images):
            regions = snr_regions(context, defect_id)
            stats = seen[defect_id, index]
            assert context.cache['snr_statistics', index, defect_id] is stats
            for name, region in [('signal', regions['signal']), ('noise', regions['noise'])]:
                assert stats[name + '_mean'] == pytest.approx(image[region].mean())
                assert stats[name + '_std'] == pytest.approx(image[region].std())
        assert len({id(seen[defect_id, i]) for i in range(3)}) == 3
        assert results[defect_id]['Inspect']['best_index'] == 2


@pytest.mark.parametrize('background,objects,expected', [
    (2., [4., 8.], [1., 3.]),
    (-2., [4., -8.], [3., 3.]),
    (2., [2., 1.], [0., .5]),
])
def test_weber_contrast(background, objects, expected):
    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    images = np.full((2, 21, 21), background)
    images[:, mask] = np.asarray(objects)[:, None]
    result = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0][1]['WEBER_CONTRAST']
    np.testing.assert_allclose(result['values'], expected)
    assert result['best_index'] == int(np.argmax(expected))
    assert result['best_value'] == max(expected)


def test_weber_contrast_undefined_background():

    mask = np.zeros((21, 21), dtype=bool)
    mask[10, 10] = True
    for background in (0., np.nan):
        image = np.full(mask.shape, background)
        image[mask] = 3
        result = evaluate(torch.as_tensor(image, dtype=torch.float64), torch.from_numpy(mask))[0][1]['WEBER_CONTRAST']
        assert np.isnan(result['best_value'])
        assert result['best_index'] is None


def test_boundary_gradient_energy_constant_and_linear_images():
    mask = np.zeros((15, 15), dtype=bool)
    mask[5:10, 5:10] = True
    rows, cols = np.indices(mask.shape)
    images = np.stack([np.ones(mask.shape), 2 * cols + 3 * rows]).astype(float)
    result = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0][1]['BOUNDARY_GRADIENT_ENERGY']
    # Min-max divides the ramp slopes by the full-image range.
    image_range = np.ptp(images[1])
    np.testing.assert_allclose(result['values'], [0., ((8 * 2) ** 2 + (8 * 3) ** 2) / image_range ** 2])
    assert result['best_index'] == 1


def test_boundary_energy_for_multiple_defects_without_snr(monkeypatch):
    import fastait.metrics as module
    calls = []
    original = module.spatial_gradient

    def tracked(image, **kwargs):
        calls.append(1)
        return original(image, **kwargs)

    def unexpected(*args):
        raise AssertionError('Boundary energy must not calculate SNR regions')

    monkeypatch.setattr(module, 'spatial_gradient', tracked)
    monkeypatch.setattr(module, '_dilate_from_area', unexpected)
    boundary = module._registry['BOUNDARY_GRADIENT_ENERGY']
    monkeypatch.setattr(module, '_registry', {boundary.name: boundary})
    mask = np.zeros((15, 15), dtype=bool)
    mask[3, 3] = mask[10, 10] = True
    result = evaluate(torch.as_tensor(np.ones((3, 15, 15)), dtype=torch.float64), torch.from_numpy(mask))[0]
    assert len(calls) == 6
    assert len(result) == 2
    for defect in result.values():
        np.testing.assert_equal(defect['BOUNDARY_GRADIENT_ENERGY']['values'], [0, 0, 0])


def test_boundary_energy_image_edges_and_nonfinite_values():
    mask = np.ones((3, 3), dtype=bool)
    images = np.stack([np.ones((3, 3)), np.full((3, 3), np.nan)])
    result = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0][1]['BOUNDARY_GRADIENT_ENERGY']
    assert result['values'][0] == 0
    assert np.isnan(result['values'][1])
    assert result['best_index'] == 0


def test_boundary_energy_minmax_invariant_to_intensity_scale_and_offset():

    mask = np.zeros((15, 15), dtype=bool)
    mask[5:10, 5:10] = True
    rows, cols = np.indices(mask.shape)
    image = (2 * cols + 3 * rows).astype(float)
    images = np.stack([image, image * 10 + 100, image * -2 + 30])
    result = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))[0][1]
    values = result['BOUNDARY_GRADIENT_ENERGY']['values']
    np.testing.assert_allclose(values, np.repeat(values[0], 3))


def test_returned_context_supports_post_evaluation_visualization():
    mask = np.zeros((15, 15), dtype=bool)
    mask[3:5, 3:5] = mask[10, 10] = True
    images = np.ones((2, 15, 15))
    results, context = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))
    assert not hasattr(context, 'results')
    assert set(context.defects) == {1, 2}
    for defect_id, defect in context.defects.items():
        regions = snr_regions(context, defect_id)
        np.testing.assert_array_equal(regions['signal'], defect['mask'])
        assert regions is snr_regions(context, defect_id)
        assert not (regions['noise'] & mask).any()
        assert defect_boundary(context, defect_id).any()


def test_returned_context_retains_statistics_without_sobel():
    images = np.arange(3 * 15 * 15).reshape(3, 15, 15)
    mask = np.zeros((15, 15), dtype=bool)
    mask[5:8, 5:8] = True
    results, context = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))
    assert not hasattr(context, 'results')
    for index in range(3):
        assert ('snr_statistics', index, 1) in context.cache
    assert all(key[0] != 'sobel_energy' for key in context.cache)


def test_empty_mask_still_returns_context():
    results, context = evaluate(torch.as_tensor(np.ones((3, 3)), dtype=torch.float64), torch.from_numpy(np.zeros((3, 3), dtype=bool)))
    assert results == context.defects == {}
    assert context.images.shape == (1, 3, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA')
def test_cuda_matches_cpu_for_connected_defects_and_nonfinite_pixels():
    mask = np.zeros((13, 15), dtype=bool)
    mask[1, 1] = mask[2, 2] = mask[10, 11] = True
    images = np.random.default_rng(22).uniform(1, 5, (67, *mask.shape))
    images[0, 2, 2] = np.nan
    images[1, 2, 1] = np.inf
    images[2] = 3

    expected, _ = evaluate(torch.as_tensor(images, dtype=torch.float64), torch.from_numpy(mask))
    actual, context = evaluate(torch.from_numpy(images).cuda(), torch.from_numpy(mask).cuda())

    assert list(actual) == list(expected)
    for defect_id, result in actual.items():
        assert context.defects[defect_id]['mask'].is_cuda
        assert result['bbox'] == expected[defect_id]['bbox']
        for name, entry in result.items():
            if name == 'bbox':
                continue
            reference = expected[defect_id][name]
            np.testing.assert_allclose(entry['values'], reference['values'],
                                       rtol=1e-10, atol=1e-12, equal_nan=True)
            assert entry['best_index'] == reference['best_index']


@pytest.mark.skipif(not torch.cuda.is_available(), reason='Requires CUDA')
def test_cuda_geometry_matches_cpu_and_is_reused_across_methods():
    mask = np.zeros((15, 17), dtype=bool)
    mask[:3, :2] = True
    mask[9:11, 11:13] = True
    image = np.arange(mask.size, dtype=float).reshape(mask.shape)
    reference = EvaluationContext(torch.as_tensor(image, dtype=torch.float64), mask=torch.from_numpy(mask))
    tensor = torch.from_numpy(image).cuda()
    prepared = EvaluationContext(tensor, mask=torch.from_numpy(mask).cuda())
    results, reused = evaluate(tensor + 1, eval_context=prepared)
    expected, _ = evaluate(torch.as_tensor(image + 1, dtype=torch.float64), torch.from_numpy(mask))

    assert list(results) == list(expected)
    assert reused.defects is prepared.defects
    for defect_id, result in results.items():
        assert result['bbox'] == expected[defect_id]['bbox']
        prepared_regions = snr_regions(prepared, defect_id)
        assert snr_regions(reused, defect_id) is prepared_regions
        for name, region in snr_regions(reference, defect_id).items():
            actual = prepared_regions[name]
            if isinstance(actual, torch.Tensor):
                assert actual.is_cuda
                np.testing.assert_array_equal(actual.cpu().numpy(), region)
            else:
                assert actual == region
        boundary = defect_boundary(reused, defect_id)
        assert boundary is defect_boundary(prepared, defect_id)
        np.testing.assert_array_equal(boundary.cpu().numpy(), defect_boundary(reference, defect_id))
        for name in result.keys() - {'bbox'}:
            np.testing.assert_allclose(result[name]['values'], expected[defect_id][name]['values'])


def test_evaluate_reuses_context_geometry_with_new_images():
    mask = torch.zeros((21, 21), dtype=torch.bool)
    mask[10, 10] = True
    base = torch.arange(21, dtype=torch.float64).expand(21, 21)
    images = torch.stack((base, base))
    images[1, mask] += 20

    first, context = evaluate(images, mask=mask)
    second, reused = evaluate(images.flip(0), eval_context=context)

    assert reused is not context
    assert reused.defects is context.defects
    assert snr_regions(reused, 1) is snr_regions(context, 1)
    assert defect_boundary(reused, 1) is defect_boundary(context, 1)
    assert reused.cache is not context.cache
    assert first[1]['SNR_A']['best_index'] == 1
    assert second[1]['SNR_A']['best_index'] == 0
    np.testing.assert_allclose(second[1]['SNR_A']['values'],
                               first[1]['SNR_A']['values'][::-1])


def test_evaluate_requires_exactly_one_mask_or_context():
    images = torch.zeros((5, 5))
    mask = torch.zeros_like(images, dtype=torch.bool)
    _, context = evaluate(images, mask=mask)

    with pytest.raises(ValueError, match='Provide exactly one of mask or eval_context'):
        evaluate(images, mask=mask, eval_context=context)

    with pytest.raises(ValueError, match='Provide exactly one of mask or eval_context'):
        evaluate(images)


def test_evaluate_rejects_context_with_incompatible_spatial_shape():
    images = torch.zeros((5, 5))
    mask = torch.zeros_like(images, dtype=torch.bool)
    _, context = evaluate(images, mask=mask)

    with pytest.raises(ValueError, match='same height and width as images'):
        evaluate(torch.zeros((2, 5, 6)), eval_context=context)


@pytest.mark.parametrize('positional', [True, False])
def test_evaluate_rejects_context_as_mask(positional):
    images = torch.zeros((5, 5))
    mask = torch.zeros_like(images, dtype=torch.bool)
    _, context = evaluate(images, mask=mask)

    with pytest.raises(TypeError, match='using eval_context='):
        if positional:
            evaluate(images, context)
        else:
            evaluate(images, mask=context)


@pytest.mark.parametrize('device', [
    'cpu',
    pytest.param('cuda', marks=pytest.mark.skipif(
        not torch.cuda.is_available(), reason='Requires CUDA',
    )),
])
def test_custom_metric_runs_once_per_image(device, isolated_registry):
    images = torch.arange(12, device=device, dtype=torch.float32).reshape(3, 2, 2)
    mask = torch.ones_like(images[0], dtype=torch.bool)
    calls = []

    @register_metric('Mean')
    def frame_mean(context, index, defect_id):
        calls.append((index, defect_id))
        return context.images[index].mean()

    results, _ = evaluate(images, mask)

    assert calls == [(0, 1), (1, 1), (2, 1)]
    np.testing.assert_array_equal(results[1]['Mean']['values'], [1.5, 5.5, 9.5])


def test_context_requires_one_named_geometry_source():
    images = torch.zeros((2, 2))
    mask = torch.ones_like(images, dtype=torch.bool)
    context = EvaluationContext(images, mask=mask)

    with pytest.raises(TypeError):
        EvaluationContext(images, mask)
    with pytest.raises(ValueError, match='exactly one'):
        EvaluationContext(images)
    with pytest.raises(ValueError, match='exactly one'):
        EvaluationContext(images, mask=mask, eval_context=context)

    for invalid_mask in (mask.numpy(), mask.to(torch.uint8)):
        with pytest.raises(TypeError, match='boolean PyTorch tensor'):
            EvaluationContext(images, mask=invalid_mask)

    reused = EvaluationContext(images, eval_context=context)
    assert reused.defects is context.defects
