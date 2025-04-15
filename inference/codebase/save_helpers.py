# codebase/save_helpers.py

import os
import csv
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Tuple

def save_summary_csv(summary: List[Dict], output_dir: str = "outputs") -> str:
    """
    Saves the summary list of dictionaries as a CSV file.
    Returns the full path to the CSV.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "inference_summary.csv")

    if not summary:
        return path

    keys = summary[0].keys()
    with open(path, mode='w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(summary)

    return path

def save_stitched_outputs(
    report: Dict,
    output_dir: str = "outputs",
    prefix: str = "image"
) -> Tuple[List[str], List[str]]:
    """
    Saves stitched softmaps and binary masks as images (uint8).
    Returns: list of softmap image paths, list of binary mask paths
    """
    os.makedirs(output_dir, exist_ok=True)
    softmap_paths = []
    binary_paths = []

    for i, (softmap, binary) in enumerate(zip(report["softmaps"], report["binary_masks"])):
        softmap_uint8 = (softmap * 255).clip(0, 255).astype(np.uint8)
        binary_uint8 = (binary * 255).clip(0, 255).astype(np.uint8)

        soft_path = os.path.join(output_dir, f"{prefix}_{i:02d}_softmap.png")
        binary_path = os.path.join(output_dir, f"{prefix}_{i:02d}_binary.png")

        plt.imsave(soft_path, softmap_uint8, cmap="hot")
        plt.imsave(binary_path, binary_uint8, cmap="gray")

        softmap_paths.append(soft_path)
        binary_paths.append(binary_path)

    return softmap_paths, binary_paths

