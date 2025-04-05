import torch
from typing import Tuple, Union, Callable
from datasets_utils.draem.anomaly_creation import apply_texture_patch, apply_texture_line
from datasets_utils.draem.anomaly_creation import apply_cutpaste
from datasets_utils.draem.anomaly_creation import apply_blob_noise_with_texture_distortion
from datasets_utils.draem.anomaly_creation import apply_texture_patch_with_edge_and_fft
from datasets_utils.draem.anomaly_creation import apply_masked_noise
import random
from typing import Tuple

def random_patch_size(min_size: int = 16, max_size: int = 96, ratio_range=(0.7, 1.3)) -> Tuple[int, int]:
    """
    Generate a random (H, W) patch size with slight aspect ratio variation.
    """
    base = random.randint(min_size, max_size)
    ratio = random.uniform(*ratio_range)
    h = int(base * ratio)
    w = int(base / ratio)
    
    return h, w


def to_tensor_pair(corrupted_np, mask_np) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(corrupted_np, dtype=torch.float32).unsqueeze(0),
        torch.tensor(mask_np, dtype=torch.float32).unsqueeze(0)
    )

def setup_blob_noise(radius_range=(6, 20),
                     noise_strength=0.25,
                     warp_strength=13.5,
                     blur_prob=0.6):
    return lambda x: to_tensor_pair(
        *apply_blob_noise_with_texture_distortion(
            x.squeeze().numpy(),
            num_blobs=random.randint(1,5),
            radius_range=radius_range,
            noise_strength=noise_strength,
            warp_strength=warp_strength,
            blur_prob=blur_prob,
        )
    )

def setup_texture_patch(patch_size: Union[Tuple[int, int], Callable[[], Tuple[int, int]]] = (64, 64),
                        contrast_factor=1.5,
                        noise_strength=0.05,
                        blend=True
                        ):
    return lambda x: to_tensor_pair(
        *apply_texture_patch(
            x,
            patch_size=patch_size() if callable(patch_size) else patch_size,
            contrast_factor=contrast_factor,
            noise_strength=noise_strength,
            blend=blend,
            num_patches=random.randint(1,5),
        )
    )

def setup_fft_edge(edge_weight=0.4,
                   fft_dampening=0.3,
                   fft_radius=10,
                   normalize_patch=True,
                   patch_size: Union[Tuple[int, int], Callable[[], Tuple[int, int]]] = (64, 64)):
    return lambda x: to_tensor_pair(
        *apply_texture_patch_with_edge_and_fft(
            x,
            edge_weight=edge_weight,
            fft_dampening=fft_dampening,
            fft_radius=fft_radius,
            normalize_patch=normalize_patch,
            num_patches=random.randint(1,5),
            patch_size=patch_size() if callable(patch_size) else patch_size
        )
    )

def setup_cutpaste(patch_size: Union[Tuple[int, int], Callable[[], Tuple[int, int]]] = (64, 64),
                   max_translation=48,
                   blend=False,
                   rotate=True):
    return lambda x: to_tensor_pair(
        *apply_cutpaste(
            x,
            patch_size=patch_size() if callable(patch_size) else patch_size,
            max_translation=max_translation,
            blend=blend,
            rotate=rotate,
        )
    )

def random_line_orientation():
    orientations = ['vertical', 'horizontal', 'diagonal']
    return random.choice(orientations)

def setup_lines(line_thickness: int = 2,
                blend_alpha: float = 0.8,
                jitter: int = 10):
    return lambda x: to_tensor_pair(
        *apply_texture_line(
            x,
            orientation=random_line_orientation(),
            line_thickness=random.randint(1, line_thickness + 1),
            blend_alpha=blend_alpha,
            jitter=jitter,
        )
    )

def wrap_masked_noise(noise_strength=0.3,
                      num_blobs=3):
    return lambda x: to_tensor_pair(
        *apply_masked_noise(
            x,
            noise_strength=noise_strength,
            num_blobs=num_blobs,
        )
    )
