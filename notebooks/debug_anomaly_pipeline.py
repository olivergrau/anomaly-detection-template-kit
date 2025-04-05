import os
print("Current working directory:", os.getcwd())

# Dynamic pipeline configuration
anomaly_pipeline_config = [
    {
        "name": "cutpaste",
        "prob": 0.9,
        "params": {
            "patch_size": [[32, 96], [32, 96]],
            "max_translation": [16, 64],
            "blend": [True, False],
            "rotate": [True, False]
        }
    },
    {
        "name": "fft_patch",
        "prob": 0.9,
        "params": {
            "patch_size": [[48, 96], [48, 96]],
            "num_patches": [1, 3],
            "edge_weight": (0.3, 1.0),
            "fft_dampening": (0.2, 0.5),
            "fft_radius": [8, 16],
            "normalize_patch": [True]
        }
    },
    {
        "name": "blob_distort",
        "prob": 0.9,
        "params": {
            "num_blobs": [10, 25],
            "radius_range": [[10, 20], [30, 40]],
            "noise_strength": (0.1, 0.3),
            "warp_strength": (2.0, 4.5),
            "blur_prob": (0.3, 0.9)
        }
    },
    {
        "name": "masked_noise",
        "prob": 0.9,
        "params": {
            "noise_strength": (0.1, 0.3),
            "num_blobs": [1, 5]
        }
    },
    {
        "name": "texture_line",
        "prob": 0.1,
        "params": {
            "orientation": [None, 'horizontal', 'vertical', 'diagonal'],
            "line_thickness": [1, 4],
            "blend_alpha": (0.5, 0.9),
            "jitter": [5, 20],
            "length_fraction": [0.1, 0.5]
        }
    },
    {
        "name": "texture_full_line",
        "prob": 0.9,
        "params": {
            "orientation": ['vertical', 'horizontal', 'diagonal'],
            "line_thickness": [1, 3],
            "blend_alpha": (0.6, 0.95),
            "jitter": [5, 15]
        }
    },
    {
        "name": "texture_patch",
        "prob": 0.9,
        "params": {
            "patch_size": [[48, 96], [48, 96]],
            "noise_strength": (0.05, 0.2),
            "contrast_factor": (1.2, 2.0),
            "num_patches": [1, 3],
            "blend": [True, False]
        }
    },
]

from torchvision import transforms as T
from datasets_utils.draem.dataset import DRAEMDataset
from datasets_utils.draem.anomaly_pipeline import AnomalyPipeline

dataset = DRAEMDataset(
    normal_folder="03_draem/normal_data",
    base_transform=T.Compose([
        T.Resize((256, 256)),
        T.ToTensor()
    ]),
    corruption_transform=AnomalyPipeline(anomaly_pipeline_config)
)

import matplotlib.pyplot as plt
import torch

def visualize_anomaly_pipeline_sample(dataset, num_samples=5, figsize=(12, 3)):
    """
    Visualize a few samples from a dataset that returns (original, corrupted, mask).

    Args:
        dataset: A PyTorch Dataset (e.g. DRAEMDataset).
        num_samples (int): Number of samples to show.
        figsize (tuple): Size of each row of subplots.
    """
    assert num_samples <= len(dataset), "Not enough samples in the dataset."

    fig, axs = plt.subplots(num_samples, 3, figsize=(figsize[0], figsize[1] * num_samples))

    for i in range(num_samples):
        orig, corrupted, mask = dataset[i]

        # Convert tensors to numpy
        orig_np = orig.squeeze().cpu().numpy()
        corrupted_np = corrupted.squeeze().cpu().numpy()
        mask_np = mask.squeeze().cpu().numpy()

        # Normalize for display
        orig_np = (orig_np - orig_np.min()) / (orig_np.max() - orig_np.min() + 1e-8)
        corrupted_np = (corrupted_np - corrupted_np.min()) / (corrupted_np.max() - corrupted_np.min() + 1e-8)

        row = axs[i] if num_samples > 1 else axs
        row[0].imshow(orig_np, cmap='gray')
        row[0].set_title("Original")
        row[1].imshow(corrupted_np, cmap='gray')
        row[1].set_title("Corrupted")
        row[2].imshow(mask_np, cmap='gray')
        row[2].set_title("Anomaly Mask")

        for ax in row:
            ax.axis('off')

    plt.tight_layout()
    plt.show()
    
if __name__ == "__main__":
    # print out current working directory
    
    # Visualize a few samples from the dataset
    visualize_anomaly_pipeline_sample(dataset, num_samples=5)