import numpy as np
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, roc_curve
import matplotlib.pyplot as plt
from typing import List, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

def evaluate_model(
        model: nn.Module,
        dataloader: DataLoader,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        postprocess: bool = False,
        show_progress: bool = True
) -> Tuple[List[float], List[int]]:
    """
    Evaluates a trained autoencoder on a test set with ground-truth masks.
    Returns patch-wise anomaly scores and ground-truth binary labels.
    """
    model.eval()
    model.to(device)

    errors = []
    labels = []

    data_iter = tqdm(dataloader, desc="Evaluating") if show_progress else dataloader

    with torch.no_grad():
        for images, masks, patch_labels in data_iter:
            images = images.to(device)
            outputs, _, _ = model(images)

            if postprocess:
                error_map = torch.abs(outputs - images)
                if error_map.shape[1] > 1:
                    error_map = error_map.mean(dim=1, keepdim=True)

                error_map_blurred = F.avg_pool2d(error_map, kernel_size=7, stride=1, padding=3)

                patch_scores = []
                for i in range(error_map_blurred.shape[0]):
                    single_map = error_map_blurred[i, 0]
                    min_val = single_map.min()
                    max_val = single_map.max()
                    normalized_map = (single_map - min_val) / (max_val - min_val + 1e-8)
                    patch_scores.append(normalized_map.mean().item())

                errors.extend(patch_scores)
            else:
                batch_errors = torch.mean((outputs - images) ** 2, dim=[1, 2, 3])
                errors.extend(batch_errors.cpu().numpy())

            labels.extend(patch_labels.cpu().numpy())

    model.train()
    return errors, labels



def evaluate_scores(errors: List[float], labels: List[int], threshold: float = None):
    """
    Computes and prints ROC AUC, precision, recall, F1 score, and optionally plots the ROC curve.
    If no threshold is provided, one is chosen based on the 95th percentile of normal errors.

    Args:
        errors (List[float]): Anomaly scores per patch
        labels (List[int]): Ground truth binary labels (0 = normal, 1 = defective)
        threshold (float, optional): Decision threshold. If None, determined automatically.
    """
    errors = np.array(errors)
    labels = np.array(labels)

    # ROC AUC
    roc_auc = roc_auc_score(labels, errors)
    print(f"ROC AUC Score: {roc_auc:.4f}")

    # Determine threshold if not given (95th percentile of normal scores)
    if threshold is None:
        threshold = np.percentile(errors[labels == 0], 95)
        print(f"Auto-selected threshold (95th percentile of normal scores): {threshold:.4f}")
    else:
        print(f"Using provided threshold: {threshold:.4f}")

    # Predict anomalies using threshold
    preds = (errors > threshold).astype(int)

    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    # Plot ROC Curve
    fpr, tpr, _ = roc_curve(labels, errors)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f'ROC AUC = {roc_auc:.4f}')
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
