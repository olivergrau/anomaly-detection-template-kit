import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    roc_auc_score, precision_recall_fscore_support, roc_curve,
    confusion_matrix, ConfusionMatrixDisplay, precision_recall_curve
)

def load_scores(score_file):
    data = np.load(score_file)
    return data["scores"], data["labels"]

def select_threshold(scores, labels, mode="best_f1", **kwargs):
    """
    Choose a threshold based on the specified mode.
    
    Modes:
      - "best_f1":    Use precision-recall curve to maximize F1 (global).
      - "percentile": Per-image style using a global percentile on normal scores.
                      Requires `percentile` in kwargs (default: 95).
      - "zscore":     Mean+z*std on normal scores. Requires `z` in kwargs (default: 3).
      - "topk":       Mean of the top-k highest normal scores. Requires `k` in kwargs (default: 5).
    """
    # Only consider normal images for percentile/zscore/topk methods
    normal_scores = scores[labels == 0]
    
    if mode == "best_f1":
        precisions, recalls, thresholds = precision_recall_curve(labels, scores)
        f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
        best_idx = np.argmax(f1s)
        threshold = thresholds[best_idx]
    elif mode == "percentile":
        pct = kwargs.get("percentile", 95)
        threshold = np.percentile(normal_scores, pct)
    elif mode == "zscore":
        z = kwargs.get("z", 3.0)
        mean = normal_scores.mean()
        std = normal_scores.std()
        threshold = mean + z * std
    elif mode == "topk":
        k = kwargs.get("k", 5)
        k = min(k, len(normal_scores))
        threshold = normal_scores[np.argsort(normal_scores)[-k:]].mean()
    else:
        raise ValueError(f"Unknown mode: {mode}")
    
    return threshold

def evaluate_and_plot(score_file, mode="best_f1", normalize_scores=False, **mode_kwargs):
    # Load scores and labels
    scores, labels = load_scores(score_file)

    # Optional normalization
    if normalize_scores:
        print("Applying min-max normalization to all scores...")
        scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-8)

    # ROC AUC
    roc_auc = roc_auc_score(labels, scores)
    print(f"ROC AUC Score: {roc_auc:.4f}")

    # Select threshold
    threshold = select_threshold(scores, labels, mode=mode, **mode_kwargs)
    print(f"Using threshold ({mode}): {threshold:.4f}\n")

    # Predictions
    preds = (scores > threshold).astype(int)

    # Precision, Recall, F1
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(labels, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Anomaly"])
    disp.plot(cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.grid(False)
    plt.tight_layout()
    plt.show()

    # ROC Curve
    fpr, tpr, _ = roc_curve(labels, scores)
    plt.figure(figsize=(6, 4))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Score Distribution
    plt.figure(figsize=(6, 4))
    plt.hist(scores[labels == 0], bins=50, alpha=0.6, label="Normal")
    plt.hist(scores[labels == 1], bins=50, alpha=0.6, label="Anomaly")
    plt.axvline(threshold, color="black", linestyle="--", label=f"Threshold = {threshold:.2f}")
    plt.title("Anomaly Score Distribution")
    plt.xlabel("Score")
    plt.ylabel("Count")
    plt.legend()
    plt.tight_layout()
    plt.show()


# def evaluate_and_plot(score_file, mode="best_f1", **mode_kwargs):
#     # Load scores and labels
#     scores, labels = load_scores(score_file)
    
#     # ROC AUC
#     roc_auc = roc_auc_score(labels, scores)
#     print(f"ROC AUC Score: {roc_auc:.4f}")
    
#     # Select threshold
#     threshold = select_threshold(scores, labels, mode=mode, **mode_kwargs)
#     print(f"Using threshold ({mode}): {threshold:.4f}\n")
    
#     # Predictions
#     preds = (scores > threshold).astype(int)
    
#     # Precision, Recall, F1
#     precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average="binary")
#     print(f"Precision: {precision:.4f}")
#     print(f"Recall:    {recall:.4f}")
#     print(f"F1 Score:  {f1:.4f}")
    
#     # Confusion Matrix
#     cm = confusion_matrix(labels, preds)
#     disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Normal", "Anomaly"])
#     disp.plot(cmap=plt.cm.Blues)
#     plt.title("Confusion Matrix")
#     plt.grid(False)
#     plt.tight_layout()
#     plt.show()
    
#     # ROC Curve
#     fpr, tpr, _ = roc_curve(labels, scores)
#     plt.figure(figsize=(6, 4))
#     plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
#     plt.plot([0, 1], [0, 1], "--", color="gray")
#     plt.xlabel("False Positive Rate")
#     plt.ylabel("True Positive Rate")
#     plt.title("ROC Curve")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.show()
    
#     # Score Distribution
#     plt.figure(figsize=(6, 4))
#     plt.hist(scores[labels == 0], bins=50, alpha=0.6, label="Normal")
#     plt.hist(scores[labels == 1], bins=50, alpha=0.6, label="Anomaly")
#     plt.axvline(threshold, color="black", linestyle="--", label=f"Threshold = {threshold:.2f}")
#     plt.title("Anomaly Score Distribution")
#     plt.xlabel("Score")
#     plt.ylabel("Count")
#     plt.legend()
#     plt.tight_layout()
#     plt.show()