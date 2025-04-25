from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import torch
from skimage.filters import threshold_otsu

def visualize_anomaly_prediction(image, gt_mask, pred_score_map, threshold=0.5, idx=None):
    """
    Visualizes original image, ground truth, predicted anomaly map, binary thresholded prediction,
    and OTSU-based prediction.

    Args:
        image (Tensor): [1, H, W] or [H, W], normalized in [0, 1]
        gt_mask (Tensor): [1, H, W] or [H, W], binary ground truth mask
        pred_score_map (Tensor or np.ndarray): [H, W], raw predicted anomaly scores
        threshold (float): Threshold to create binary prediction
        idx (int or None): Optional index for title
    """
    image = image.squeeze().cpu().numpy()
    gt_mask = gt_mask.squeeze().cpu().numpy()
    score_map = pred_score_map.squeeze()
    if isinstance(score_map, torch.Tensor):
        score_map = score_map.cpu().numpy()

    pred_mask_bin = (score_map > threshold).astype(float)

    # --- OTSU threshold ---
    try:
        otsu_thresh = threshold_otsu(score_map)
        pred_mask_otsu = (score_map > otsu_thresh).astype(float)
    except ValueError:
        otsu_thresh = None
        pred_mask_otsu = np.zeros_like(score_map)

    plt.figure(figsize=(15, 4))

    plt.subplot(1, 5, 1)
    plt.imshow(image, cmap='gray', interpolation='nearest')
    plt.title(f"Original Image{'' if idx is None else f' #{idx}'}")
    plt.axis('off')

    plt.subplot(1, 5, 2)
    plt.imshow(gt_mask, cmap='gray', interpolation='nearest', vmin=0, vmax=1)
    plt.title("Ground Truth Mask")
    plt.axis('off')

    plt.subplot(1, 5, 3)
    plt.imshow(score_map, cmap='inferno', interpolation='nearest')
    plt.colorbar(fraction=0.046, pad=0.04)
    plt.title("Predicted Score Map")
    plt.axis('off')

    plt.subplot(1, 5, 4)
    plt.imshow(pred_mask_bin, cmap='gray', interpolation='nearest', vmin=0, vmax=1)
    plt.title(f"Binary Prediction\n(thresh = {threshold:.2f})")
    plt.axis('off')

    plt.subplot(1, 5, 5)
    plt.imshow(pred_mask_otsu, cmap='gray', interpolation='nearest', vmin=0, vmax=1)
    if otsu_thresh is not None:
        plt.title(f"OTSU Prediction\n(thresh = {otsu_thresh:.3f})")
    else:
        plt.title("OTSU Prediction\n(no valid pixels)")
    plt.axis('off')

    plt.tight_layout()
    plt.show()

def show_fft_comparison(orig_tensor: torch.Tensor, corrupted_tensor: torch.Tensor):
    """
    Computes and visualizes FFT magnitude spectra of original and corrupted image patches.

    Args:
        orig_tensor (torch.Tensor): [1, H, W] or [H, W] original grayscale tensor.
        corrupted_tensor (torch.Tensor): [1, H, W] or [H, W] corrupted grayscale tensor.
    """
    def to_numpy(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().squeeze().numpy()
        return x

    orig = to_numpy(orig_tensor)
    corrupted = to_numpy(corrupted_tensor)

    # FFT computation (magnitude spectrum)
    def compute_fft_magnitude(image):
        fft = np.fft.fft2(image)
        fft_shift = np.fft.fftshift(fft)
        magnitude = np.log(np.abs(fft_shift) + 1e-8)
        return magnitude

    orig_mag = compute_fft_magnitude(orig)
    corrupted_mag = compute_fft_magnitude(corrupted)

    # Plotting
    plt.figure(figsize=(10, 6))

    plt.subplot(2, 2, 1)
    plt.imshow(orig, cmap='gray')
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.imshow(corrupted, cmap='gray')
    plt.title("Corrupted Image")
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.imshow(orig_mag, cmap='inferno')
    plt.title("FFT Magnitude (Original)")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.imshow(corrupted_mag, cmap='inferno')
    plt.title("FFT Magnitude (Corrupted)")
    plt.axis("off")

    plt.tight_layout()
    plt.show()

def show_draem_batch(dataset, n: int = 4):
    """
    Plots n samples from the DRÆM Dataset in a row:
    - Original
    - Corrupted
    - Mask
    - Overlay of mask on corrupted image

    Args:
        dataset (DRAEMDataset): The dataset instance.
        n (int): Number of samples to display.
    """
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=n, shuffle=True)
    orig, corrupted, mask = next(iter(loader))  # one batch

    plt.figure(figsize=(n * 4, 12))  # Extra tall for 4 rows
    for i in range(n):
        # Original
        plt.subplot(4, n, i + 1)
        plt.imshow(orig[i].squeeze().cpu(), cmap="gray")
        plt.title("Original")
        plt.axis("off")

        # Corrupted
        plt.subplot(4, n, n + i + 1)
        plt.imshow(corrupted[i].squeeze().cpu(), cmap="gray")
        plt.title("Corrupted")
        plt.axis("off")

        # Mask
        plt.subplot(4, n, 2 * n + i + 1)
        plt.imshow(mask[i].squeeze().cpu(), cmap="hot")
        plt.title("Mask")
        plt.axis("off")

        # Overlay
        plt.subplot(4, n, 3 * n + i + 1)
        corrupted_img = corrupted[i].squeeze().cpu().numpy()
        mask_img = mask[i].squeeze().cpu().numpy()

        # Normalize to [0, 1]
        corrupted_img = (corrupted_img - corrupted_img.min()) / (corrupted_img.ptp() + 1e-6)

        plt.imshow(corrupted_img, cmap="gray")
        plt.imshow(mask_img, cmap="jet", alpha=0.4)  # semi-transparent mask
        plt.title("Overlay")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def show_fabric_patch_batch_horizontal(dataset, n: int = 4, only_defect: bool = False):
    """
    Displays n samples from the FabricPatchDataset (or similar) in horizontal layout.
    Each row contains:
    - Original | Mask

    Args:
        dataset (Dataset): The dataset instance.
        n (int): Number of samples to display.
        only_defected (bool): Whether to filter only patches with label == 1.
    """
    import matplotlib.pyplot as plt
    from torch.utils.data import DataLoader
    import torch

    # Use batch_size=1 to allow fine-grained filtering
    loader = DataLoader(dataset, batch_size=1, shuffle=True)

    samples = []
    for batch in loader:
        x, y_mask, y_patch, _, _ = batch
        if only_defect and y_patch.item() != 1:
            continue
        samples.append((x.squeeze(), y_mask.squeeze()))
        if len(samples) >= n:
            break

    if not samples:
        print("⚠️ No defect samples found in the dataset.")
        return

    plt.figure(figsize=(8, 3 * len(samples)))  # 2 columns: original + mask
    for i, (orig, mask) in enumerate(samples):
        # Original
        plt.subplot(len(samples), 2, i * 2 + 1)
        plt.imshow(orig.cpu(), cmap="gray")
        plt.title("Original")
        plt.axis("off")

        # Mask
        plt.subplot(len(samples), 2, i * 2 + 2)
        plt.imshow(mask.cpu(), cmap="hot")
        plt.title("Mask")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def show_draem_batch_horizontal(dataset, n: int = 4):
    """
    Displays n samples from the DRÆM dataset row-wise:
    Each row contains:
    - Original | Corrupted | Mask | Overlay

    Args:
        dataset (DRAEMDataset): The dataset instance.
        n (int): Number of samples to display.
    """

    loader = DataLoader(dataset, batch_size=n, shuffle=True)
    orig, corrupted, mask = next(iter(loader))  # one batch

    plt.figure(figsize=(4 * 4, n * 3))  # 4 columns, n rows

    for i in range(n):
        # Convert to numpy
        orig_np = orig[i].squeeze().cpu().numpy()
        corrupted_np = corrupted[i].squeeze().cpu().numpy()
        mask_np = mask[i].squeeze().cpu().numpy()

        # Shared min/max for consistent contrast (important otherwise matplotlib blurrs and softened at will)
        common_min = min(orig_np.min(), corrupted_np.min())
        common_max = max(orig_np.max(), corrupted_np.max())

        # Original
        plt.subplot(n, 4, i * 4 + 1)
        plt.imshow(orig_np, cmap="gray", interpolation="nearest", vmin=common_min, vmax=common_max)
        plt.title("Original")
        plt.axis("off")

        # Corrupted
        plt.subplot(n, 4, i * 4 + 2)
        plt.imshow(corrupted_np, cmap="gray", interpolation="nearest", vmin=common_min, vmax=common_max)
        plt.title("Corrupted")
        plt.axis("off")

        # Mask
        plt.subplot(n, 4, i * 4 + 3)
        plt.imshow(mask_np, cmap="hot", interpolation="nearest", vmin=0, vmax=1)
        plt.title("Mask")
        plt.axis("off")

        # Overlay
        plt.subplot(n, 4, i * 4 + 4)
        corrupted_norm = (corrupted_np - corrupted_np.min()) / (corrupted_np.ptp() + 1e-6)
        plt.imshow(corrupted_norm, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
        plt.imshow(mask_np, cmap="jet", alpha=0.4, interpolation="nearest", vmin=0, vmax=1)
        plt.title("Overlay")
        plt.axis("off")

    plt.tight_layout()
    plt.show()
