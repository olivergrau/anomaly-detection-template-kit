# infer.py

from matplotlib import pyplot as plt
import torch
import numpy as np
import cv2
from inference.codebase.preprocess import preprocess_full_images
import matplotlib.patches as patches
from typing import List, Union, Optional, Dict, Tuple
from inference.codebase.preprocess import preprocess_full_images

# --- Normalization methods ---

def zscore_normalize_per_image(preds):
    norm_preds = []
    for p in preds:
        mean = np.mean(p)
        std = np.std(p)
        if std < 1e-6:
            norm = np.zeros_like(p)
        else:
            norm = (p - mean) / std
            norm = (norm - norm.min()) / (norm.max() - norm.min() + 1e-6)
        norm_preds.append(norm)
    return np.stack(norm_preds)

def normalize_per_image(preds):
    norm_preds = []
    for p in preds:
        min_val = np.min(p)
        max_val = np.max(p)
        if max_val - min_val < 1e-6:
            norm = np.zeros_like(p)
        else:
            norm = (p - min_val) / (max_val - min_val)
        norm_preds.append(norm)
    return np.stack(norm_preds)

def percentile_normalize_per_image(preds, percentile=99.5):
    norm_preds = []
    for p in preds:
        min_val = np.min(p)
        top_val = np.percentile(p, percentile)
        denom = top_val - min_val
        if denom < 1e-6:
            norm = np.zeros_like(p)
        else:
            norm = (p - min_val) / denom
            norm = np.clip(norm, 0, 1)
        norm_preds.append(norm)
    return np.stack(norm_preds)

def otsu_threshold_per_image(preds: np.ndarray) -> List[float]:
    thresholds = []
    for p in preds:
        p_uint8 = (p * 255).astype(np.uint8)
        thresh_val, _ = cv2.threshold(p_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresholds.append(thresh_val / 255.0)
    return thresholds

def has_large_component(binary: np.ndarray, min_area: int = 50) -> bool:
    """
    Checks if there's any connected component larger than min_area.
    """
    binary_uint8 = (binary * 255).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_uint8)
    for i in range(1, num_labels):  # skip background
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            return True

    return False


def get_dominance_ratio(
    binary: np.ndarray
) -> Tuple[float, float]:
    """
    Calculates two things:
    - Dominance ratio: Largest blob area divided by total detected blob area.
    - Largest blob to image ratio: Largest blob area divided by full image size.

    Args:
        binary (np.ndarray): Binary mask (values 0 or 1).

    Returns:
        Tuple[float, float]: (dominance_ratio, largest_blob_to_image_ratio)
    """
    binary_uint8 = (binary * 255).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_uint8)

    if num_labels <= 1:
        return 0.0, 0.0

    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
    total_area = sum(areas)
    
    if total_area == 0:
        return 0.0, 0.0

    max_area = max(areas)
    image_area = binary.shape[0] * binary.shape[1]

    dominance_ratio = max_area / total_area
    largest_blob_to_image_ratio = max_area / image_area

    return dominance_ratio, largest_blob_to_image_ratio

# --- Inference with normalization + optional Otsu thresholding ---

def show_inference_result(results: List[Dict], count: int = 5):
    """
    Visualize a sample of inference results and key statistics:
    - Input image
    - Soft anomaly map
    - Thresholded binary mask
    - Debug stats: std, pixel count, threshold, suppression, soft_range
    """
    for i in range(min(count, len(results))):
        result = results[i]
        soft = result["pred_mask"].squeeze().numpy()
        binary = result["binary_mask"].squeeze().numpy()

        threshold_black = 0.05
        std_val = float(np.std(soft))
        
        soft_range = float(np.percentile(soft, 90) - np.percentile(soft, 10))
        
        nonzero_pixel_count = int(np.sum(soft > threshold_black))
        binary_pixel_count = int(np.sum(binary))
        was_suppressed = result.get("was_suppressed", False)
        threshold_used = float(result["anomaly_score"]) if binary_pixel_count == 0 else float(soft[binary == 1].min())

        fig, axs = plt.subplots(1, 3, figsize=(14, 4))

        axs[0].imshow(result["input"].squeeze(), cmap="gray")
        axs[0].set_title("Input")

        axs[1].imshow(soft, cmap="hot")
        axs[1].set_title("Anomaly Score")

        axs[2].imshow(binary, cmap="gray")
        axs[2].set_title(f"Binary Mask\nDetected: {result['anomaly_detected']}")

        for ax in axs:
            ax.axis("off")
        
        dominance_ratio = result.get("dominance_ratio", 0.0)

        plt.suptitle(
            f"Patch {i+1} | Std: {std_val:.4f} | Range: {soft_range:.4f} | "
            f"Soft > {threshold_black}: {nonzero_pixel_count} px | "
            f"Anomaly Area: {binary_pixel_count} px | Threshold: {threshold_used:.3f} | "
            f"Dominance: {dominance_ratio:.2f} | "
            f"Suppressed: {was_suppressed}",
            fontsize=10, y=1.05
        )
        plt.tight_layout()
        plt.show()

def show_horizontal_patch_row(results: List[Dict]):
    """
    Reconstructs and displays three horizontally stitched rows:
    - Top: Input images
    - Middle: Soft anomaly maps
    - Bottom: Binary masks
    Assumes patches form a single-row image.
    """
    def stitch_row(patches: List[np.ndarray]) -> np.ndarray:
        return np.concatenate(patches, axis=1)

    # Extract and convert
    inputs = [r["input"].squeeze().numpy() for r in results]
    softmaps = [r["pred_mask"].squeeze().numpy() for r in results]
    binaries = [r["binary_mask"].squeeze().numpy() for r in results]

    full_input = stitch_row(inputs)
    full_softmap = stitch_row(softmaps)
    full_binary = stitch_row(binaries)

    # Plot the 3 stacked rows
    _, axs = plt.subplots(3, 1, figsize=(18, 6))

    axs[0].imshow(full_input, cmap="gray")
    axs[0].set_title("Full Input Image (stitched)")

    axs[1].imshow(full_softmap, cmap="hot")
    axs[1].set_title("Full Anomaly Score Map (stitched)")

    axs[2].imshow(full_binary, cmap="gray")
    axs[2].set_title("Full Binary Mask (stitched)")

    for ax in axs:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


def generate_inference_report_batch(
    images: List[np.ndarray],
    model,
    device: str = "cuda",
    normalize_input: bool = False, # -1 and 1 instead of 0 and 1d
    threshold: Union[str, float] = "otsu",
    norm_strategy_mask: str = None,
    min_large_component_area=20,
    max_anomaly_ratio=0.5,
    min_std=0.01,
    min_range=0.1,
    min_dominance_ratio=0.3,
    min_area=20
) -> Dict:
    """
    Runs inference in batch mode across multiple full-size images (as np.ndarrays),
    and returns a stitched + summarized report.
    """

    all_patches = []
    image_patch_ranges = []  # (start_idx, end_idx) per image

    for image in images:
        patches = preprocess_full_images([image], normalize=normalize_input)
        start_idx = len(all_patches)
        all_patches.extend(patches)
        end_idx = len(all_patches)
        image_patch_ranges.append((start_idx, end_idx))

    print(f"🔁 Total patches across {len(images)} images: {len(all_patches)}")

    # Step 2: Run model on all patches in one batch
    batch_tensor = torch.stack(all_patches).to(device)

    model.eval()
    with torch.no_grad():
        _, preds = model(batch_tensor)

    preds_np = preds.squeeze(1).cpu().numpy()

    # Step 3: Normalize softmaps
    if norm_strategy_mask == "zscore":
        preds_np = zscore_normalize_per_image(preds_np)
    elif norm_strategy_mask == "minmax":
        preds_np = normalize_per_image(preds_np)
    elif norm_strategy_mask == "percentile":
        preds_np = percentile_normalize_per_image(preds_np)

    # Step 4: Compute thresholds
    if threshold == "otsu":
        thresholds = otsu_threshold_per_image(preds_np)
    else:
        thresholds = [float(threshold)] * len(preds_np)

    results = []
    suppression_logs = []

    # Step 5: Patch-level analysis
    for i, (soft_np, thres) in enumerate(zip(preds_np, thresholds)):
        soft = torch.tensor(soft_np)
        binary = (soft > thres).float()
        anomaly_detected = int(binary.max() > 0)

        soft_std = soft.std().item()
        soft_range = np.percentile(soft_np, 90) - np.percentile(soft_np, 10)
        binary_area = binary.sum().item()
        total_pixels = binary.numel()
        anomaly_ratio = binary_area / total_pixels
        dominance_ratio, _ = get_dominance_ratio(binary.numpy())

        reasons = []
        if soft_std < min_std and soft_range < min_range:
            reasons.append("low_std+narrow_range")
        if binary_area < min_area:
            reasons.append("tiny_binary_area")
        if not has_large_component(binary.numpy(), min_area=min_large_component_area):
            reasons.append("no_large_component")
        if anomaly_ratio > max_anomaly_ratio:
            reasons.append("high_coverage")
        if dominance_ratio < min_dominance_ratio:
            reasons.append("low_dominance")

        suppress = len(reasons) > 0
        if suppress:
            binary.zero_()
            anomaly_detected = 0

        results.append({
            "input": all_patches[i],
            "pred_mask": soft.unsqueeze(0),
            "binary_mask": binary.unsqueeze(0),
            "anomaly_detected": anomaly_detected,
            "anomaly_score": float(soft.max()),
            "anomaly_area": float(binary.sum()),
            "anomaly_ratio": anomaly_ratio,
            "was_suppressed": suppress,
            "dominance_ratio": dominance_ratio,
        })
        suppression_logs.append(", ".join(reasons) if suppress else "none")

    # Step 6: Reconstruct per-image results
    full_softmaps = []
    full_binaries = []
    all_logs = []
    summaries = []

    for img_idx, (start, end) in enumerate(image_patch_ranges):
        patch_results = results[start:end]
        patch_logs = suppression_logs[start:end]

        soft = np.concatenate([r["pred_mask"].squeeze().numpy() for r in patch_results], axis=1)
        binary = np.concatenate([r["binary_mask"].squeeze().numpy() for r in patch_results], axis=1)

        full_softmaps.append(soft)
        full_binaries.append(binary)
        all_logs.append(patch_logs)

        summary = {
            "image_index": img_idx,
            "num_patches": end - start,
            "anomalous_patches": sum(r["anomaly_detected"] for r in patch_results),
            "suppressed_patches": sum(r["was_suppressed"] for r in patch_results),
            "avg_anomaly_area": float(np.mean([r["anomaly_area"] for r in patch_results])),
            "max_dominance_ratio": float(np.max([r["dominance_ratio"] for r in patch_results])),
        }

        summaries.append(summary)

    return {
        "softmaps": full_softmaps,
        "binary_masks": full_binaries,
        "suppression_logs": all_logs,
        "summary": summaries
    }

def visualize_inference_report(report: Dict, original_images: List[np.ndarray], max_images: int = 5, patch_size: int = 256):
    """
    Displays original images (wide above), stitched softmaps, binary masks, and suppression logs,
    with colored overlays for suppressed (red) and accepted (green) patches.

    Args:
        report (dict): Output from generate_inference_report_batch
        original_images (List[np.ndarray]): List of original full-size input images [N, H, W]
        max_images (int): Max number of images to display
        patch_size (int): Width of each patch (used for overlay box placement)
    """
    softmaps = report["softmaps"]
    binary_masks = report["binary_masks"]
    suppression_logs = report["suppression_logs"]
    summaries = report["summary"]

    num_images = min(len(softmaps), max_images)

    for i in range(num_images):
        print("="*100)
        print(f"🖼️ Image {i+1}: {summaries[i]['image_index']}")
        print(f"📊 Summary:")

        print("\n🧾 Suppression log (per patch):")
        for patch_idx, reason in enumerate(suppression_logs[i]):
            print(f"  Patch {patch_idx+1:02d}: {reason}")
        print("="*100)

        # Create 2-row layout: 1 full-width image above, 2 side-by-side below
        fig = plt.figure(figsize=(20, 8))
        gs = fig.add_gridspec(2, 2, height_ratios=[1, 2])

        # Top row: full-width original image
        ax0 = fig.add_subplot(gs[0, :])
        ax0.imshow(original_images[i], cmap="gray")
        ax0.set_title("Original Input Image", fontsize=14)
        ax0.axis("off")

        # Bottom left: softmap
        ax1 = fig.add_subplot(gs[1, 0])
        ax1.imshow(softmaps[i], cmap="hot")
        ax1.set_title("Stitched Anomaly Score Map", fontsize=14)
        ax1.axis("off")

        # Bottom right: binary mask
        ax2 = fig.add_subplot(gs[1, 1])
        ax2.imshow(binary_masks[i], cmap="gray")
        ax2.set_title("Stitched Binary Mask", fontsize=14)
        ax2.axis("off")

        # Overlay rectangles on softmap and binary mask
        num_patches = len(suppression_logs[i])
        for p_idx in range(num_patches):
            x = p_idx * patch_size
            rect_color = None

            if "none" not in suppression_logs[i][p_idx]:
                rect_color = "red"  # suppressed
            elif report["summary"][i]["anomalous_patches"] > 0:
                rect_color = "lime"  # accepted anomaly

            if rect_color:
                for ax in [ax1, ax2]:  # overlay on softmap + binary
                    rect = patches.Rectangle((x, 0), patch_size, patch_size,
                                             linewidth=2, edgecolor=rect_color, facecolor='none')
                    ax.add_patch(rect)

        plt.tight_layout()
        plt.show()

# def visualize_inference_report(report: Dict, max_images: int = 5, patch_size: int = 256):
#     """
#     Displays stitched softmaps, binary masks, summaries, and suppression logs,
#     including colored overlays for suppressed (red) and true positive (green) patches.
#     """
#     softmaps = report["softmaps"]
#     binary_masks = report["binary_masks"]
#     suppression_logs = report["suppression_logs"]
#     summaries = report["summary"]

#     num_images = min(len(softmaps), max_images)

#     for i in range(num_images):
#         print("="*80)
#         print(f"🖼️ Image {i+1}: {summaries[i]['image_index']}")
#         print(f"📊 Summary:")

#         print("\n🧾 Suppression log (per patch):")
#         for patch_idx, reason in enumerate(suppression_logs[i]):
#             print(f"  Patch {patch_idx+1:02d}: {reason}")
#         print("="*80)

#         # Visual display
#         fig, axs = plt.subplots(1, 2, figsize=(18, 5))

#         # Softmap
#         axs[0].imshow(softmaps[i], cmap="hot")
#         axs[0].set_title("Stitched Anomaly Score Map")
#         axs[0].axis("off")

#         # Binary mask
#         axs[1].imshow(binary_masks[i], cmap="gray")
#         axs[1].set_title("Stitched Binary Mask")
#         axs[1].axis("off")

#         # Overlays on both images
#         num_patches = len(suppression_logs[i])
#         for p_idx in range(num_patches):
#             x = p_idx * patch_size
#             rect_color = None

#             if "none" not in suppression_logs[i][p_idx]:
#                 rect_color = "red"  # suppressed
#             elif report["summary"][i]["anomalous_patches"] > 0:
#                 rect_color = "lime"  # accepted anomaly

#             if rect_color:
#                 for ax in axs:
#                     rect = patches.Rectangle((x, 0), patch_size, patch_size,
#                                              linewidth=2, edgecolor=rect_color, facecolor='none')
#                     ax.add_patch(rect)

#         plt.tight_layout()
#         plt.show()


def visualize_inference_report_basic(report: Dict, max_images: int = 5):
    """
    Displays stitched softmaps, binary masks, summaries, and suppression logs
    for the inference report of a batch of full images.
    """
    softmaps = report["softmaps"]
    binary_masks = report["binary_masks"]
    suppression_logs = report["suppression_logs"]
    summaries = report["summary"]

    num_images = min(len(softmaps), max_images)

    for i in range(num_images):
        print("="*80)
        print(f"🖼️ Image {i+1}: {summaries[i]['image_path']}")
        print(f"📊 Summary:")
        for key, val in summaries[i].items():
            if key != "image_path":
                print(f"  - {key.replace('_', ' ').capitalize()}: {val}")

        print("\n🧾 Suppression log (per patch):")
        for patch_idx, reason in enumerate(suppression_logs[i]):
            print(f"  Patch {patch_idx+1:02d}: {reason}")
        print("="*80)

        # Visual side-by-side
        fig, axs = plt.subplots(1, 2, figsize=(18, 5))
        axs[0].imshow(softmaps[i], cmap="hot")
        axs[0].set_title("Stitched Anomaly Score Map")
        axs[0].axis("off")

        axs[1].imshow(binary_masks[i], cmap="gray")
        axs[1].set_title("Stitched Binary Mask")
        axs[1].axis("off")

        plt.tight_layout()
        plt.show()
