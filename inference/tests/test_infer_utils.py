import numpy as np
import pytest

from inference.codebase.infer import (
    zscore_normalize_per_image,
    normalize_per_image,
    percentile_normalize_per_image,
    otsu_threshold_per_image,
    has_large_component,
    get_dominance_ratio
)

# --- Fixtures ---

@pytest.fixture
def mock_softmaps():
    return [
        np.random.rand(256, 256),
        np.random.rand(256, 256) * 2,
        np.ones((256, 256)) * 5
    ]

@pytest.fixture
def binary_mask_with_large_component():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[100:120, 100:120] = 1  # area = 400
    return mask

@pytest.fixture
def binary_mask_with_small_component():
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[10:12, 10:12] = 1  # area = 4
    return mask

# --- Tests ---

def test_zscore_normalize_per_image_output(mock_softmaps):
    result = zscore_normalize_per_image(mock_softmaps)
    assert result.shape == (3, 256, 256)
    assert np.all((result >= 0) & (result <= 1)) or np.all(result == 0)

def test_normalize_per_image_range(mock_softmaps):
    result = normalize_per_image(mock_softmaps)
    assert result.shape == (3, 256, 256)
    assert np.all((result >= 0) & (result <= 1))

def test_percentile_normalize_per_image_range(mock_softmaps):
    result = percentile_normalize_per_image(mock_softmaps, percentile=95)
    assert result.shape == (3, 256, 256)
    assert np.all((result >= 0) & (result <= 1))

def test_otsu_threshold_per_image_outputs(mock_softmaps):
    norm = percentile_normalize_per_image(mock_softmaps)
    thresholds = otsu_threshold_per_image(norm)
    assert isinstance(thresholds, list)
    assert len(thresholds) == 3
    for t in thresholds:
        assert 0 <= t <= 1

def test_has_large_component_true(binary_mask_with_large_component):
    assert has_large_component(binary_mask_with_large_component, min_area=50)

def test_has_large_component_false(binary_mask_with_small_component):
    assert not has_large_component(binary_mask_with_small_component, min_area=50)

def test_get_dominance_ratio_expected(binary_mask_with_large_component):
    ratio, _ = get_dominance_ratio(binary_mask_with_large_component)
    assert isinstance(ratio, float)
    assert 0 <= ratio <= 1
    assert ratio > 0.9
