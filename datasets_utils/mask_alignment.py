import os
import cv2
from typing import Tuple

from datasets_utils.cropping import detect_crop_boundary
from datasets_utils.patching import extract_patches, list_image_files_recursively

def find_corresponding_mask(image_path: str, defect_root: str, mask_root: str) -> str:
    """
    Given a defect image path, find the corresponding mask path.
    The mask filename format is assumed to be: <basename>_mask.png

    Args:
        image_path (str): Full path to defect image
        defect_root (str): Root path of defect images
        mask_root (str): Root path of mask images

    Returns:
        str: Full path to corresponding mask image
    """
    rel_path = os.path.relpath(image_path, defect_root)
    dir_part, file_part = os.path.split(rel_path)
    base_name, _ = os.path.splitext(file_part)
    mask_filename = f"{base_name}_mask.png"

    return os.path.join(mask_root, dir_part, mask_filename)


import os
import cv2
from typing import Tuple
import re

def extract_fabric_code(filename: str) -> str:
    """
    Extracts the fabric code (ff) from filenames in the format: nnnn_ddd_ff.png
    """
    match = re.match(r"^\d+_\d+_(\d+)\.png$", filename)
    if match:
        return match.group(1).zfill(5)
    else:
        return "xxxxx"  # fallback code

def process_defect_images_with_masks(
        defect_folder: str,
        mask_folder: str,
        image_output_folder: str,
        mask_output_folder: str,
        patch_size: Tuple[int, int] = (256, 256),
        prefix: str = "defect"
):
    """
    Process defect images and their masks: crop both, tile both, and save aligned patches,
    preserving the fabric code in filenames.
    """
    os.makedirs(image_output_folder, exist_ok=True)
    os.makedirs(mask_output_folder, exist_ok=True)

    image_paths = list_image_files_recursively(defect_folder)
    patch_counter = 0

    for img_path in image_paths:
        mask_path = find_corresponding_mask(img_path, defect_folder, mask_folder)

        if not os.path.exists(mask_path):
            print(f"[!] No corresponding mask for: {img_path}")
            continue

        # Load image and mask
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if img is None or mask is None:
            print(f"[!] Skipping unreadable file: {img_path} or {mask_path}")
            continue

        # Extract fabric code
        filename = os.path.basename(img_path)
        fabric_code = extract_fabric_code(filename)

        # Crop both image and mask
        start_col = detect_crop_boundary(img)
        cropped_img = img[:, start_col + 100:]
        cropped_mask = mask[:, start_col + 100:]

        assert cropped_img.shape == cropped_mask.shape, f"Shape mismatch after crop: {img_path}"

        # Extract and save patches
        img_patches = extract_patches(cropped_img, patch_size)
        mask_patches = extract_patches(cropped_mask, patch_size)

        for i, (img_patch, mask_patch) in enumerate(zip(img_patches, mask_patches)):
            patch_id = f"{prefix}_{fabric_code}_{patch_counter:05d}.png"
            img_save_path = os.path.join(image_output_folder, patch_id)
            mask_save_path = os.path.join(mask_output_folder, patch_id)

            cv2.imwrite(img_save_path, img_patch)
            cv2.imwrite(mask_save_path, mask_patch)
            patch_counter += 1

    print(f"Saved {patch_counter} image+mask patch pairs to:")
    print(f"- Images: {image_output_folder}")
    print(f"- Masks:  {mask_output_folder}")

