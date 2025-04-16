import numpy as np
import pytest
import cv2

from inference.codebase.cropping import detect_crop_boundary, crop_fabric_region, add_border

def create_test_image(width=300, height=100, start_col=80):
    """
    Creates a synthetic grayscale fabric-like image with a visible start column.
    """
    image = np.zeros((height, width), dtype=np.uint8)
    image[:, start_col:] = 200  # Simulated fabric texture starting at column `start_col`
    return image


def test_detect_crop_boundary_returns_int():
    img = create_test_image()
    result = detect_crop_boundary(img)
    
    assert isinstance(result, (int, np.integer))


def test_detect_crop_boundary_accuracy():
    img = create_test_image(start_col=50)
    detected_start = detect_crop_boundary(img)
    
    # Allow a small margin due to smoothing
    assert 45 <= detected_start <= 55


def test_crop_fabric_region_output_shape():
    img = create_test_image(width=300, start_col=50)
    cropped = crop_fabric_region(img, crop_offset=10)
    
    assert cropped.shape[0] == img.shape[0]
    assert cropped.shape[1] < img.shape[1]  # Width should decrease


def test_crop_fabric_region_content():
    img = create_test_image(start_col=60)
    cropped = crop_fabric_region(img, crop_offset=0)
    
    # Should mostly contain the bright fabric region (value ≈ 200)
    assert cropped.mean() > 150


def test_add_border_shape():
    img = np.ones((50, 100), dtype=np.uint8) * 128
    bordered = add_border(img, border_size=5)
    
    assert bordered.shape == (60, 110)  # 5 pixels added on each side


def test_add_border_color():
    img = np.ones((10, 10), dtype=np.uint8) * 255
    bordered = add_border(img, border_size=2, color=0)
    
    assert bordered[0, 0] == 0
    assert bordered[-1, -1] == 0
    assert bordered[2:-2, 2:-2].mean() == 255
