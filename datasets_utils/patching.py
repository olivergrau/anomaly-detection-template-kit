import os
import cv2
import numpy as np
from typing import Tuple, List

from datasets_utils.cropping import crop_fabric_region

def extract_patches(image: np.ndarray, patch_size: Tuple[int, int]) -> List[np.ndarray]:
    """
    Splits image into non-overlapping patches of given size. 
    Skips any patches that don't fit fully.

    Args:
        image (np.ndarray): Cropped grayscale image
        patch_size (Tuple[int, int]): (height, width) of patches

    Returns:
        List[np.ndarray]: List of patches
    """
    patch_h, patch_w = patch_size
    img_h, img_w = image.shape

    patches = []
    for y in range(0, img_h - patch_h + 1, patch_h):
        for x in range(0, img_w - patch_w + 1, patch_w):
            patch = image[y:y + patch_h, x:x + patch_w]
            patches.append(patch)
    return patches

def list_image_files_recursively(folder: str) -> List[str]:
    """
    Recursively finds all image files in the given folder and subfolders.

    Args:
        folder (str): Root folder path.

    Returns:
        List[str]: List of full file paths.
    """
    image_files = []
    for root, _, files in os.walk(folder):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_files.append(os.path.join(root, file))
    return image_files


def process_and_save_patches(
        input_folder: str,
        output_folder: str,
        patch_size: Tuple[int, int] = (256, 256),
        prefix: str = "patch"
):
    """
    Processes all images in a folder (including subfolders): crops and tiles them into patches, then saves to disk.

    Args:
        input_folder (str): Path to input images (can contain subfolders)
        output_folder (str): Where to save the resulting patches
        patch_size (Tuple[int, int], optional): (height, width) of patches. Defaults to (256, 256).
        prefix (str, optional): Prefix for saved patch filenames. Defaults to "patch".
    """
    os.makedirs(output_folder, exist_ok=True)
    image_paths = list_image_files_recursively(input_folder)

    patch_counter = 0
    for img_path in image_paths:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"Skipping unreadable file: {img_path}")
            continue

        cropped = crop_fabric_region(img, crop_offset=100)
        patches = extract_patches(cropped, patch_size)

        for i, patch in enumerate(patches):
            filename = f"{prefix}_{patch_counter:05d}.png"
            save_path = os.path.join(output_folder, filename)
            cv2.imwrite(save_path, patch)
            patch_counter += 1

    print(f"Saved {patch_counter} patches to {output_folder}")