import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score,
    precision_recall_curve,
    roc_curve
)

from scipy.ndimage import center_of_mass
import torch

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

def evaluate_with_soft_metrics(preds, gts, visualize_curve=True):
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
