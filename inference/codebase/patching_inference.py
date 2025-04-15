# patching_inference.py

import cv2
import numpy as np
from typing import List, Tuple
from pathlib import Path
from codebase.cropping import crop_fabric_region  # keep this import

class InferencePatchCreator:
    def __init__(self, patch_size: Tuple[int, int] = (256, 256), crop_offset: int = 100):
        """
        Create patches from full-size AITEX fabric images for inference.
        """
        self.patch_size = patch_size
        self.crop_offset = crop_offset

    def load_and_crop_image(self, path: Path) -> np.ndarray:
        """
        Loads a grayscale image and crops the fabric region.
        """
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Image could not be read: {path}")
        
        cropped = crop_fabric_region(img, crop_offset=self.crop_offset)

        return cropped

    def extract_patches(self, image: np.ndarray) -> List[np.ndarray]:
        """
        Splits a single image into non-overlapping patches.
        """
        patch_h, patch_w = self.patch_size
        img_h, img_w = image.shape
        patches = []

        for y in range(0, img_h - patch_h + 1, patch_h):
            for x in range(0, img_w - patch_w + 1, patch_w):
                patch = image[y:y + patch_h, x:x + patch_w]
                patches.append(patch)

        return patches

    def get_patches_from_images(self, image_paths: List[Path]) -> List[np.ndarray]:
        """
        Processes a list of full-size images and returns a flat list of patches.
        """
        all_patches = []
        for path in image_paths:
            cropped = self.load_and_crop_image(path)
            patches = self.extract_patches(cropped)
            all_patches.extend(patches)

        return all_patches
