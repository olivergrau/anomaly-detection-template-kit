from typing import List
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    roc_curve,
    f1_score
)

from scipy.ndimage import center_of_mass
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import seaborn as sns
from sklearn.metrics import roc_auc_score, precision_recall_curve, f1_score, accuracy_score, precision_score, recall_score, roc_curve
import cv2
from tqdm.notebook import tqdm

def predict_soft_masks_from_bin(model, bin_samples, device='cuda'):
    """
    Runs model inference on all samples in a given bin.

    Args:
        model: Trained DRAEM model
        bin_samples: List of dicts with keys ["image", "mask", ...]
        device: 'cuda' or 'cpu'

    Returns:
        List of dicts with keys:
            - "image" : [1, H, W] tensor
            - "gt_mask" : [1, H, W] tensor
            - "pred_score_map" : [H, W] tensor (soft mask)
            - "idx": optional image index
    """
    model.eval()
    results = []

    with torch.no_grad():
        for sample in bin_samples:
            image = sample["image"].unsqueeze(0).to(device)  # [1, 1, H, W]
            gt_mask = sample["mask"].unsqueeze(0).to(device)  # [1, 1, H, W]
            idx = sample.get("idx", None)

            _, pred = model(image)  # pred: [1, 1, H, W]
            pred_score_map = pred.squeeze().cpu()  # [H, W]

            results.append({
                "image": image.squeeze().cpu(),       # [1, H, W]
                "gt_mask": gt_mask.squeeze().cpu(),   # [H, W]
                "pred_score_map": pred_score_map,     # [H, W]
                "idx": idx
            })

    return results

def compute_testset_anomaly_statistics_only_positive(loader):
    """
    Computes anomaly statistics for real test data, filtering only anomaly-containing samples (y_patch == 1).
    """
    coverage_list = []
    pixel_intensity_foreground = []
    pixel_intensity_background = []

    skipped = 0
    kept = 0

    for batch in loader:
        corrupted, mask, y_patch = batch[:3]

        # Filter: only keep samples where y_patch == 1
        y_patch = y_patch.numpy()
        keep_idxs = np.where(y_patch == 1)[0]
        if len(keep_idxs) == 0:
            skipped += len(y_patch)
            continue

        corrupted = corrupted[keep_idxs].numpy()
        mask = mask[keep_idxs].numpy()
        kept += len(keep_idxs)

        for img, m in zip(corrupted, mask):
            img = img.squeeze()
            m = m.squeeze()
            total_pixels = np.prod(m.shape)
            anomaly_pixels = np.sum(m > 0.5)
            coverage = (anomaly_pixels / total_pixels) * 100
            coverage_list.append(coverage)

            if anomaly_pixels > 0:
                pixel_intensity_foreground.extend(img[m > 0.5].flatten())
            pixel_intensity_background.extend(img[m <= 0.5].flatten())    

    return coverage_list, pixel_intensity_foreground, pixel_intensity_background

def compute_anomaly_statistics(loader):
    """
    Computes basic statistics about anomaly masks in the dataset.
    Args:
        loader: PyTorch DataLoader
        name: String name to display
    Returns:
        coverage_list: List of anomaly coverage percentages
    """
    coverage_list = []
    pixel_intensity_foreground = []
    pixel_intensity_background = []

    for batch in loader:
        if len(batch) == 3:  # likely train (orig, corrupted, mask)
            _, corrupted, mask = batch
        else:                # likely test (x, y_mask, y_patch, os.path.basename(img_path), idx)
            corrupted, mask = batch[:2]

        corrupted = corrupted.numpy()
        mask = mask.numpy()

        for img, m in zip(corrupted, mask):
            img = img.squeeze()
            m = m.squeeze()
            total_pixels = np.prod(m.shape)
            anomaly_pixels = np.sum(m > 0.5)
            coverage = (anomaly_pixels / total_pixels) * 100
            coverage_list.append(coverage)

            if anomaly_pixels > 0:
                pixel_intensity_foreground.extend(img[m > 0.5].flatten())
            pixel_intensity_background.extend(img[m <= 0.5].flatten())    

    return coverage_list, pixel_intensity_foreground, pixel_intensity_background

def summarize_coverage_distribution(coverage_list, name="Dataset", color="royalblue"):
    """
    Enhanced visualization and statistical summary of anomaly coverage distributions.
    Includes histogram, percentiles, and bootstrapped confidence intervals.
    """
    # Convert to numpy array
    coverage_arr = np.array(coverage_list)
    
    # Histogram
    plt.figure(figsize=(10, 4))
    plt.hist(coverage_arr, bins=30, alpha=0.7, edgecolor='black', color=color)
    plt.title(f"Anomaly Coverage per Sample ({name})")
    plt.xlabel("Coverage [%]")
    plt.ylabel("Sample Count")
    plt.grid(True)
    plt.show()

    # Basic stats
    mean_ = np.mean(coverage_arr)
    std_ = np.std(coverage_arr)
    min_ = np.min(coverage_arr)
    max_ = np.max(coverage_arr)

    # Percentiles
    p25, p50, p75 = np.percentile(coverage_arr, [25, 50, 75])

    # Bootstrapped mean confidence interval (95%)
    boot_means = []
    for _ in range(1000):
        sample = np.random.choice(coverage_arr, size=len(coverage_arr), replace=True)
        boot_means.append(np.mean(sample))
    ci_lower, ci_upper = np.percentile(boot_means, [2.5, 97.5])

    # Report
    print(f"📊 {name} Anomaly Coverage Summary")
    print(f"  Mean: {mean_:.2f}%, Std: {std_:.2f}%")
    print(f"  Min: {min_:.4f}%, Max: {max_:.4f}%")
    print(f"  Percentiles: 25% = {p25:.2f}%, 50% (median) = {p50:.2f}%, 75% = {p75:.2f}%")
    print(f"  Bootstrapped Mean 95% CI: [{ci_lower:.2f}%, {ci_upper:.2f}%]")

    return {
        "mean": mean_,
        "std": std_,
        "min": min_,
        "max": max_,
        "p25": p25,
        "p50": p50,
        "p75": p75,
        "boot_ci": (ci_lower, ci_upper)
    }

def sweep_localization_threshold(
    preds: np.ndarray,
    gts: np.ndarray,
    thresholds=None,
    max_center_distance=15,
    metric_to_optimize="localization_hit_rate",
    compute_fn=None
):
    """
    Sweeps different thresholds for binary conversion, calls `compute_localization_metrics`,
    and returns the best threshold and corresponding metrics based on a chosen metric.

    Args:
        preds (np.ndarray):
            Normalized predicted soft masks [N, H, W].
        gts (np.ndarray):
            Ground truth masks [N, H, W].
        thresholds (list or np.ndarray, optional):
            List of thresholds to try. If None, uses np.linspace(0.0, 1.0, 21).
        max_center_distance (int):
            Distance threshold in pixels for a 'hit'.
        metric_to_optimize (str):
            Which metric to maximize. 
            Options: "localization_hit_rate", "mean_center_distance" (though that is a 'minimize' metric),
            or "num_hits".
        compute_fn (callable):
            A function that computes localization metrics:
            e.g. `compute_localization_metrics(preds, gts, threshold, max_center_distance)`.
            If None, it must be defined in this scope.

    Returns:
        dict:
            {
                "best_threshold": float,
                "best_metrics": dict (output of compute_fn),
                "all_metrics": list of (threshold, metrics),
            }
    """
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 21)  # e.g. 21 steps in [0..1]

    if compute_fn is None:
        raise ValueError("You must pass in your `compute_localization_metrics` function via compute_fn.")

    best_threshold = thresholds[0]
    best_metrics = None

    # For example, if we want to maximize 'localization_hit_rate'
    # or minimize 'mean_center_distance'. We'll do it in a generic way.
    def get_key_val(m):
        # Return the metric value we want to sort on
        val = m[metric_to_optimize]
        return val

    # Decide if we are maximizing or minimizing
    # By default, we assume we want to MAXIMIZE 'localization_hit_rate', 'num_hits'.
    # But 'mean_center_distance' is something you'd want to MINIMIZE.
    want_to_minimize = (metric_to_optimize == "mean_center_distance")

    best_val = float('inf') if want_to_minimize else float('-inf')

    all_metrics = []

    for t in thresholds:
        metrics = compute_fn(preds, gts, threshold=t, max_center_distance=max_center_distance)
        val = get_key_val(metrics)

        # Check if we found a better metric
        if want_to_minimize:
            if val < best_val:
                best_val = val
                best_threshold = t
                best_metrics = metrics
        else:
            if val > best_val:
                best_val = val
                best_threshold = t
                best_metrics = metrics

        all_metrics.append((t, metrics))

    return {
        "best_threshold": best_threshold,
        "best_metrics": best_metrics,
        "all_metrics": all_metrics
    }


def compute_localization_metrics(preds, gts, threshold=0.5, max_center_distance=15):
    """
    Computes localization metrics for segmentation:
    - mean_center_distance: mean Euclidean distance between predicted and GT masks' centers of mass
    - localization_hit_rate: fraction of anomalies whose predicted center is within max_center_distance
    - num_hits, num_misses, total_anomalies: counts

    Args:
        preds (np.ndarray): Soft predicted masks [N, H, W], values in [0, 1]
        gts (np.ndarray): Binary ground truth masks [N, H, W], values in {0, 1}
        threshold (float): Threshold to binarize predicted masks
        max_center_distance (float): Maximum distance in pixels for a 'hit'

    Returns:
        dict: {
            'mean_center_distance': float,
            'localization_hit_rate': float,
            'num_hits': int,
            'num_misses': int,
            'total_anomalies': int
        }
    """
    N = preds.shape[0]
    distances = []
    hits = 0
    misses = 0
    total_anomalies = 0

    for i in range(N):
        # Binarize
        pred_bin = (preds[i] > threshold).astype(np.uint8)
        gt_bin   = (gts[i] > 0.5).astype(np.uint8)

        # If no GT anomaly, skip
        if np.sum(gt_bin) == 0:
            continue

        total_anomalies += 1

        # Compute center-of-mass for GT (safe check for empty)
        if np.sum(gt_bin) > 0:
            gt_center = center_of_mass(gt_bin)
        else:
            # no anomaly in GT
            gt_center = (np.nan, np.nan)

        # center-of-mass for pred
        if np.sum(pred_bin) > 0:
            pred_center = center_of_mass(pred_bin)
        else:
            # no predicted anomaly => large penalty or skip
            distances.append(np.nan)
            misses += 1
            continue

        # If either center is NaN, skip
        if any(np.isnan(gt_center)) or any(np.isnan(pred_center)):
            distances.append(np.nan)
            misses += 1
            continue

        # Euclidean distance
        distance = np.linalg.norm(
            np.array(pred_center) - np.array(gt_center)
        )
        distances.append(distance)

        # Determine hit/miss
        if distance <= max_center_distance:
            hits += 1
        else:
            misses += 1

    # Filter out NaNs before computing mean
    valid_distances = [d for d in distances if not np.isnan(d)]
    if len(valid_distances) > 0:
        mean_distance = np.mean(valid_distances)
    else:
        mean_distance = np.nan

    if total_anomalies > 0:
        hit_rate = hits / total_anomalies
    else:
        hit_rate = 0.0

    return {
        "mean_center_distance": mean_distance,
        "localization_hit_rate": hit_rate,
        "num_hits": hits,
        "num_misses": misses,
        "total_anomalies": total_anomalies
    }

def evaluate_pixel_wise_with_soft_metrics(preds, gts, visualize_curve=True):
    """
    Evaluate segmentation predictions using hard and soft metrics.

    Args:
        preds (np.ndarray): Predicted soft masks [N, H, W], float32 in [0, 1]
        gts (np.ndarray): Ground truth binary masks [N, H, W], {0, 1}
        thresholds (list): List of thresholds to evaluate binary metrics
        visualize_curve (bool): Whether to plot ROC curve with AUROC

    Returns:
        results (dict): Dictionary of metrics including AUROC, soft Dice, and best F1
    """
    preds_flat = preds.reshape(-1)
    gts_flat = gts.reshape(-1).astype(np.uint8)

    # Soft metrics
    try:
        auroc = roc_auc_score(gts_flat, preds_flat)
    except:
        auroc = np.nan

    intersection = np.sum(preds * gts)
    soft_dice = 2 * intersection / (np.sum(preds) + np.sum(gts) + 1e-8)

    # Precision-Recall-F1 sweep (optional)
    try:
        precision, recall, thresh = precision_recall_curve(gts_flat, preds_flat)
        f1 = 2 * precision * recall / (precision + recall + 1e-8)
    except:
        precision = recall = f1 = np.array([0])
        thresh = np.array([0])

    best_f1_idx = np.argmax(f1)
    best_threshold = thresh[best_f1_idx] if len(thresh) > 0 else 0.5
    best_f1 = f1[best_f1_idx]

    # Visualize ROC curve with AUROC
    if visualize_curve:
        try:
            fpr, tpr, _ = roc_curve(gts_flat, preds_flat)
            plt.figure(figsize=(8, 5))
            plt.plot(fpr, tpr, label=f"ROC curve (AUROC = {auroc:.4f})")
            plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate (Recall)")
            plt.title("ROC Curve")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()
        except:
            print("⚠️ Unable to plot ROC curve.")    

    return {
        "SoftDice": soft_dice,
        "AUROC": auroc,
        "BestF1": best_f1,
        "BestThreshold": best_threshold,        
    }



def evaluate_image_wise_level(preds_np, labels_np, threshold=0.5, min_area=20, visualize_cm=True):
    """
    Evaluate image-level classification based on soft anomaly maps.

    Args:
        preds_np (np.ndarray): Soft predicted masks [N, H, W], float32 in [0, 1].
        labels_np (np.ndarray): Ground truth image labels [N], {0: normal, 1: anomaly}.
        threshold (float): Threshold to binarize soft masks.
        min_area (int): Minimum number of positive pixels to consider an image anomalous.
        visualize_cm (bool): Whether to plot confusion matrix.

    Returns:
        results (dict): Dictionary with image-level Accuracy, Precision, Recall, F1 Score.
    """
    N, H, W = preds_np.shape
    preds_bin = np.zeros((N, H, W), dtype=np.uint8)

    # Step 1: Threshold soft masks (handle Otsu case)
    for i in range(N):
        if isinstance(threshold, str) and threshold.lower() == "otsu":
            local_threshold = otsu_threshold_single(preds_np[i])
        else:
            local_threshold = threshold

        preds_bin[i] = (preds_np[i] > local_threshold).astype(np.uint8)

    # Step 2: Count positive pixels per image
    anomaly_pixel_counts = preds_bin.reshape(N, -1).sum(axis=1)

    # Step 3: Predict image-level anomaly if anomaly pixels > min_area
    preds_labels = (anomaly_pixel_counts > min_area).astype(np.uint8)

    # Step 4: Compute image-level metrics
    acc = accuracy_score(labels_np, preds_labels)
    prec = precision_score(labels_np, preds_labels, zero_division=0)
    rec = recall_score(labels_np, preds_labels, zero_division=0)
    f1 = f1_score(labels_np, preds_labels, zero_division=0)

    results = {
        "ImageAccuracy": acc,
        "ImagePrecision": prec,
        "ImageRecall": rec,
        "ImageF1": f1,
    }

    # Step 5: Optionally plot confusion matrix
    if visualize_cm:
        cm = confusion_matrix(labels_np, preds_labels)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=["Normal (pred)", "Anomaly (pred)"],
                    yticklabels=["Normal (true)", "Anomaly (true)"])
        plt.title("Image-level Confusion Matrix")
        plt.ylabel("True label")
        plt.xlabel("Predicted label")
        plt.tight_layout()
        plt.show()

    return results



def sweep_threshold_minarea(preds_np, labels_np, 
                             thresholds=np.linspace(0.2, 0.8, 13), 
                             min_areas=[0, 10, 20, 30, 40, 50],
                             verbose=True):
    """
    Sweep over multiple thresholds and min_area values to find the best image-level F1 Score.

    Args:
        preds_np (np.ndarray): Soft predicted masks [N, H, W], float32 in [0, 1].
        labels_np (np.ndarray): Ground truth image labels [N], {0: normal, 1: anomaly}.
        thresholds (array-like): List of thresholds to try.
        min_areas (list): List of min_area values to try.
        verbose (bool): If True, print the best combination.

    Returns:
        dict: Best result {'best_threshold', 'best_min_area', 'best_f1', 'results_table'}
    """
    results = []

    for th in tqdm(thresholds, desc="Sweeping thresholds"):
        for area in min_areas:
            preds_bin = (preds_np > th).astype(np.uint8)
            anomaly_pixel_counts = preds_bin.reshape(preds_np.shape[0], -1).sum(axis=1)
            preds_labels = (anomaly_pixel_counts > area).astype(np.uint8)

            f1 = f1_score(labels_np, preds_labels, zero_division=0)

            results.append({
                'threshold': th,
                'min_area': area,
                'f1': f1
            })

    # Find the best setting
    best = max(results, key=lambda x: x['f1'])

    if verbose:
        print(f"🏆 Best F1: {best['f1']:.4f} at threshold={best['threshold']:.2f}, min_area={best['min_area']}")

    return {
        'best_threshold': best['threshold'],
        'best_min_area': best['min_area'],
        'best_f1': best['f1'],
        'results_table': results
    }


def has_large_component(binary: np.ndarray, min_area: int = 50) -> bool:
    binary_uint8 = (binary * 255).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_uint8)
    for i in range(1, num_labels):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            return True
    return False

def get_dominance_ratio(binary: np.ndarray) -> float:
    binary_uint8 = (binary * 255).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary_uint8)
    if num_labels <= 1:
        return 0.0
    areas = [stats[i, cv2.CC_STAT_AREA] for i in range(1, num_labels)]
    total = sum(areas)
    if total == 0:
        return 0.0
    return max(areas) / total

def otsu_threshold_single(softmap: np.ndarray) -> float:
    softmap_uint8 = (softmap * 255).astype(np.uint8)
    thresh_val, _ = cv2.threshold(softmap_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh_val / 255.0

def suppress_softmap_full(
    softmap, 
    threshold=0.5, 
    min_area=20, 
    min_large_component_area=50, 
    max_anomaly_ratio=0.5,
    min_std=0.03, 
    min_range=0.1,
    min_dominance_ratio=0.5
):
    """
    Applies full suppression logic to a softmap.
    """
    soft_std = np.std(softmap)
    soft_range = np.percentile(softmap, 90) - np.percentile(softmap, 10)
    
    binary = (softmap > threshold).astype(np.uint8)
    area = np.sum(binary)
    anomaly_ratio = area / binary.size
    dominance_ratio = get_dominance_ratio(binary)
    
    reasons = []
    if soft_std < min_std and soft_range < min_range:
        reasons.append("low_std+narrow_range")
    if area < min_area:
        reasons.append("tiny_binary_area")
    if not has_large_component(binary, min_area=min_large_component_area):
        reasons.append("no_large_component")
    if anomaly_ratio > max_anomaly_ratio:
        reasons.append("high_coverage")
    if dominance_ratio < min_dominance_ratio:
        reasons.append("low_dominance")

    if reasons:
        return np.zeros_like(binary), reasons
    else:
        return binary, ["none"]

def evaluate_model_with_suppression(
    preds_np, gts_np, labels_np, 
    threshold=0.5,
    min_area=20,
    min_large_component_area=50,
    max_anomaly_ratio=0.5,
    min_std=0.03,
    min_range=0.1,
    min_dominance_ratio=0.5,
    visualize_curves=True
):
    """
    Evaluate model predictions using pixel-wise and image-level metrics after suppression.
    Supports Otsu thresholding per sample.
    """
    N = preds_np.shape[0]
    
    suppressed_binary_masks = []
    suppression_reasons = []

    for i in range(N):
        # --- Otsu threshold per image ---
        if isinstance(threshold, str) and threshold.lower() == "otsu":
            local_threshold = otsu_threshold_single(preds_np[i])
        else:
            local_threshold = threshold

        suppressed_binary, reasons = suppress_softmap_full(
            preds_np[i], 
            threshold=local_threshold,
            min_area=min_area,
            min_large_component_area=min_large_component_area,
            max_anomaly_ratio=max_anomaly_ratio,
            min_std=min_std,
            min_range=min_range,
            min_dominance_ratio=min_dominance_ratio
        )
        suppressed_binary_masks.append(suppressed_binary)
        suppression_reasons.append(reasons)
    
    suppressed_binary_masks = np.stack(suppressed_binary_masks)

    # ----- PIXEL-WISE EVALUATION -----

    preds_flat = preds_np.reshape(-1)
    gts_flat = gts_np.reshape(-1).astype(np.uint8)

    try:
        auroc = roc_auc_score(gts_flat, preds_flat)
    except:
        auroc = np.nan

    intersection = np.sum(preds_np * gts_np)
    soft_dice = 2 * intersection / (np.sum(preds_np) + np.sum(gts_np) + 1e-8)

    try:
        precision, recall, thresholds = precision_recall_curve(gts_flat, preds_flat)
        f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
        best_f1_idx = np.argmax(f1_scores)
        best_threshold = thresholds[best_f1_idx] if len(thresholds) > 0 else 0.5
        best_pixel_f1 = f1_scores[best_f1_idx]
    except:
        best_pixel_f1 = np.nan
        best_threshold = 0.5

    if visualize_curves:
        try:
            fpr, tpr, _ = roc_curve(gts_flat, preds_flat)
            plt.figure(figsize=(7,5))
            plt.plot(fpr, tpr, label=f"ROC curve (AUROC = {auroc:.4f})")
            plt.plot([0,1], [0,1], linestyle="--", color="gray")
            plt.xlabel("False Positive Rate")
            plt.ylabel("True Positive Rate (Recall)")
            plt.title("Pixel-wise ROC Curve")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.show()
        except:
            print("⚠️ Warning: Could not plot ROC curve.")

    # ----- IMAGE-LEVEL EVALUATION -----

    anomaly_pixel_counts = suppressed_binary_masks.reshape(N, -1).sum(axis=1)
    preds_image_labels = (anomaly_pixel_counts > 0).astype(np.uint8)

    image_acc = accuracy_score(labels_np, preds_image_labels)
    image_prec = precision_score(labels_np, preds_image_labels, zero_division=0)
    image_rec = recall_score(labels_np, preds_image_labels, zero_division=0)
    image_f1 = f1_score(labels_np, preds_image_labels, zero_division=0)

    return {
        # Pixel-wise
        "Pixel_AUROC": auroc,
        "Pixel_SoftDice": soft_dice,
        "Pixel_BestF1": best_pixel_f1,
        "Pixel_BestThreshold": best_threshold,

        # Image-level
        "Image_Accuracy": image_acc,
        "Image_Precision": image_prec,
        "Image_Recall": image_rec,
        "Image_F1": image_f1,

        # Suppression
        "Suppression_Logs": suppression_reasons
    }
