from typing import Tuple, Optional
from scipy.ndimage import sobel
from numpy.fft import fft2, ifft2, fftshift, ifftshift
from skimage.util import random_noise
import random
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.draw import disk
import numpy as np
import torch
import cv2
from scipy.ndimage import label
from typing import Tuple

def generate_perlin_noise_2d(shape: Tuple[int, int], res: Tuple[int, int], seed: int = None) -> np.ndarray:
    # Fade function as defined by Ken Perlin
    def fade(t):
        return 6 * t**5 - 15 * t**4 + 10 * t**3

    if seed is not None:
        np.random.seed(seed)

    H, W = shape
    res_y, res_x = res
    # Create coordinate grid scaled to the noise resolution
    ys = np.linspace(0, res_y, H, endpoint=False)
    xs = np.linspace(0, res_x, W, endpoint=False)
    xs, ys = np.meshgrid(xs, ys)
    # Integer parts of the coordinates
    x0 = xs.astype(int)
    y0 = ys.astype(int)
    # Fractional parts
    xf = xs - x0
    yf = ys - y0
    # Apply the fade function to the fractional parts
    u = fade(xf)
    v = fade(yf)

    # Generate a grid of random gradient vectors at each grid point
    gradients = np.random.rand(res_y + 1, res_x + 1, 2) * 2 - 1
    # Normalize gradients to unit vectors
    norms = np.sqrt(gradients[:,:,0]**2 + gradients[:,:,1]**2)
    gradients[:,:,0] /= norms
    gradients[:,:,1] /= norms

    # Dot product between the gradient and the distance vector
    def dot(ix, iy, x, y):
        return gradients[iy, ix, 0] * x + gradients[iy, ix, 1] * y

    n00 = dot(x0,     y0,     xf,     yf)
    n10 = dot(x0 + 1, y0,     xf - 1, yf)
    n01 = dot(x0,     y0 + 1, xf,     yf - 1)
    n11 = dot(x0 + 1, y0 + 1, xf - 1, yf - 1)

    # Bilinear interpolation using the fade curves
    nx0 = (1 - u) * n00 + u * n10
    nx1 = (1 - u) * n01 + u * n11
    nxy = (1 - v) * nx0 + v * nx1
    return nxy

def apply_perlin_blob_anomaly(x: torch.Tensor,
                              num_blobs: int = 3,
                              scale: int = 6,
                              threshold: float = 0.5,
                              blend_alpha: float = 0.7,
                              noise_type: str = 'gaussian',
                              seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    # Convert input tensor to a single-channel numpy array [H, W]
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    corrupted = img.copy()

    # Decide resolution for Perlin noise generation
    if scale > 0:
        res_H = max(1, H // scale)
        res_W = max(1, W // scale)
    else:
        res_H, res_W = max(1, H // 4), max(1, W // 4)

    # Generate Perlin noise
    noise = generate_perlin_noise_2d((H, W), (res_H, res_W), seed=seed)

    # Optionally, add extra noise texture inside the blob if not using gaussian-like Perlin noise
    if noise_type != 'gaussian':
        # For example, add uniform noise modulation (here you can adjust as needed)
        noise += np.random.uniform(0, 1, size=(H, W))

    # Normalize noise to [0, 1]
    noise_norm = (noise - noise.min()) / (noise.max() - noise.min() + 1e-8)

    # Create initial blob mask by thresholding the noise
    blob_mask = (noise_norm > threshold).astype(np.uint8)

    # If there are more connected components than desired, keep only the largest ones.
    labeled, num_features = label(blob_mask)
    if num_features > num_blobs:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0  # ignore background
        largest_labels = np.argsort(sizes)[::-1][:num_blobs]
        blob_mask = np.isin(labeled, largest_labels).astype(np.uint8)

    # Blend the Perlin noise into the image where the blob mask is active.
    corrupted[blob_mask == 1] = (blend_alpha * noise_norm[blob_mask == 1] +
                                 (1 - blend_alpha) * corrupted[blob_mask == 1])

    return corrupted.astype(np.float32), blob_mask.astype(np.float32)


def apply_perlin_blob_anomaly_without_lib(x: torch.Tensor,
                              num_blobs: int = 3,
                              scale: int = 6,
                              threshold: float = 0.5,
                              blend_alpha: float = 0.7,
                              noise_type: str = 'gaussian',
                              seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    
    img = x.squeeze().cpu().numpy()  # shape: (H, W)
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    if scale > 0:
        res_H, res_W = max(1, H // scale), max(1, W // scale)
    else:
        res_H, res_W = max(1, H // 4), max(1, W // 4)

    if seed is not None:
        np.random.seed(seed)

    if noise_type == 'gaussian':
        low_res_noise = np.random.normal(loc=0.5, scale=0.3, size=(res_H, res_W))
        low_res_noise = np.clip(low_res_noise, 0, 1)
    else:
        low_res_noise = np.random.uniform(0, 1, size=(res_H, res_W))

    noise_full = cv2.resize(low_res_noise, (W, H), interpolation=cv2.INTER_LINEAR)
    noise_full = cv2.GaussianBlur(noise_full, (3, 3), 0)
    noise_norm = (noise_full - noise_full.min()) / (noise_full.max() - noise_full.min() + 1e-8)

    blob_mask = (noise_norm > threshold).astype(np.uint8)

    labeled, num_features = label(blob_mask)
    if num_features > num_blobs:
        sizes = np.bincount(labeled.ravel())
        sizes[0] = 0  # ignore background
        largest_labels = np.argsort(sizes)[::-1][:num_blobs]
        blob_mask = np.isin(labeled, largest_labels).astype(np.uint8)

    corrupted[blob_mask == 1] = blend_alpha * noise_norm[blob_mask == 1] + (1 - blend_alpha) * corrupted[blob_mask == 1]

    return corrupted.astype(np.float32), blob_mask.astype(np.float32)




def apply_curvy_line_anomaly(x: torch.Tensor,
                             num_lines: int = 3,
                             line_thickness: int = 2,
                             length_range: Tuple[int, int] = (50, 150),
                             bendiness: float = 0.2,
                             blend_alpha: float = 0.7,
                             noise_type: str = 'gaussian'
                             ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adds curvy, snake-like line artifacts as anomalies.

    Args:
        x (torch.Tensor): Single-channel input image [1, H, W], in [0, 1]
        num_lines (int): Number of curvy lines to draw
        line_thickness (int): Thickness of the lines
        length_range (Tuple[int, int]): Min/max length of each line
        bendiness (float): How sharply the lines curve (0.0 = straight, 1.0 = very wiggly)
        blend_alpha (float): How strongly to blend noise into the image
        noise_type (str): 'gaussian' or 'uniform' noise inside the line

    Returns:
        Tuple[np.ndarray, np.ndarray]: (corrupted image, binary anomaly mask) both [H, W]
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    for _ in range(num_lines):
        length = random.randint(*length_range)
        center_y = random.randint(0, H)
        center_x = random.randint(0, W)

        # Create curvy path
        points = []
        angle = random.uniform(0, 2 * np.pi)
        for i in range(length):
            dx = int(np.cos(angle) * 3)
            dy = int(np.sin(angle) * 3)
            center_x = np.clip(center_x + dx, 0, W - 1)
            center_y = np.clip(center_y + dy, 0, H - 1)
            points.append((center_x, center_y))
            angle += random.uniform(-bendiness, bendiness)

        if len(points) < 2:
            continue

        # Create a blank canvas to draw the line
        line_mask = np.zeros_like(img, dtype=np.uint8)
        for i in range(1, len(points)):
            cv2.line(line_mask, points[i - 1], points[i], color=1, thickness=line_thickness)

        # Create noise texture
        if noise_type == 'uniform':
            noise_patch = np.random.uniform(0, 1, size=img.shape).astype(np.float32)
        else:  # gaussian
            noise_patch = np.clip(np.random.normal(loc=0.5, scale=0.3, size=img.shape), 0, 1).astype(np.float32)

        # Blur noise a bit for realism
        noise_patch = cv2.GaussianBlur(noise_patch, (3, 3), 0)

        # Blend noise into image where the line mask is
        corrupted[line_mask == 1] = (
                blend_alpha * noise_patch[line_mask == 1] +
                (1 - blend_alpha) * corrupted[line_mask == 1]
        )

        # Update final mask
        mask[line_mask == 1] = 1

    return corrupted.astype(np.float32), mask.astype(np.float32)


def apply_texture_line(x: torch.Tensor,
                       orientation: Optional[str] = None,
                       line_thickness: int = 2,
                       blend_alpha: float = 0.8,
                       jitter: int = 10,
                       length_fraction: Optional[float] = None
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create a synthetic anomaly as a texture-like line (horizontal, vertical, diagonal).

    Args:
        x (torch.Tensor): Single-channel image tensor [1, H, W] in [0, 1]
        orientation (str): 'vertical', 'horizontal', 'diagonal', or None for random.
        line_thickness (int): Thickness of line in pixels
        blend_alpha (float): Blending factor for anomaly region
        jitter (int): Random offset range to simulate imperfections
        length_fraction (float): Fraction of the image dimension used for line length (default random between 0.1 and 0.5)

    Returns:
        Tuple[np.ndarray, np.ndarray]: (corrupted image [H, W], anomaly mask [H, W])
    """
    import cv2
    import numpy as np
    import random

    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    # Randomly select orientation if not provided
    if orientation is None:
        orientation = random.choice(['vertical', 'horizontal', 'diagonal'])

    # Determine random line length fraction if not provided
    if length_fraction is None:
        length_fraction = np.random.uniform(0.1, 0.5)

    if orientation == 'vertical':
        line_length = int(H * length_fraction)
        start_row = np.random.randint(0, H - line_length)
        col = np.random.randint(jitter, W - jitter - line_thickness)
        # Generate a noise patch for the vertical line region
        noise_patch = np.random.uniform(0, 1, size=(line_length, line_thickness))
        noise_patch = cv2.GaussianBlur(noise_patch, (3, 3), 0)
        # Blend the noise patch with the original image region
        corrupted[start_row:start_row + line_length, col:col + line_thickness] = (
                blend_alpha * noise_patch +
                (1 - blend_alpha) * corrupted[start_row:start_row + line_length, col:col + line_thickness]
        )
        mask[start_row:start_row + line_length, col:col + line_thickness] = 1

    elif orientation == 'horizontal':
        line_length = int(W * length_fraction)
        row = np.random.randint(jitter, H - jitter - line_thickness)
        start_col = np.random.randint(0, W - line_length)
        # Generate a noise patch for the horizontal line region
        noise_patch = np.random.uniform(0, 1, size=(line_thickness, line_length))
        noise_patch = cv2.GaussianBlur(noise_patch, (3, 3), 0)
        corrupted[row:row + line_thickness, start_col:start_col + line_length] = (
                blend_alpha * noise_patch +
                (1 - blend_alpha) * corrupted[row:row + line_thickness, start_col:start_col + line_length]
        )
        mask[row:row + line_thickness, start_col:start_col + line_length] = 1

    elif orientation == 'diagonal':
        line_length = int(min(H, W) * length_fraction)
        start_row = np.random.randint(jitter, H - line_length - jitter)
        start_col = np.random.randint(jitter, W - line_length - jitter)
        # For diagonal, blend a small noise block at each step along the diagonal
        for i in range(line_length):
            r = start_row + i
            c = start_col + i
            # Make sure the block is within image boundaries
            if r + line_thickness > H or c + line_thickness > W:
                break
            noise_block = np.random.uniform(0, 1, size=(line_thickness, line_thickness))
            noise_block = cv2.GaussianBlur(noise_block, (3, 3), 0)
            corrupted[r:r + line_thickness, c:c + line_thickness] = (
                    blend_alpha * noise_block +
                    (1 - blend_alpha) * corrupted[r:r + line_thickness, c:c + line_thickness]
            )
            mask[r:r + line_thickness, c:c + line_thickness] = 1

    return corrupted.astype(np.float32), mask


def apply_texture_full_line(x: torch.Tensor,
                       orientation: str = 'vertical',
                       line_thickness: int = 2,
                       blend_alpha: float = 0.8,
                       jitter: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply a line-shaped anomaly by cutting a thin strip from the image and pasting it offset.

    Args:
        x (torch.Tensor): Single-channel image tensor [1, H, W] in [0, 1]
        orientation (str): 'vertical', 'horizontal', or 'diagonal'
        line_thickness (int): Thickness of the line anomaly
        blend_alpha (float): Blending factor (0: original only, 1: patch only)
        jitter (int): Random offset range for the pasted strip

    Returns:
        Tuple[np.ndarray, np.ndarray]: (corrupted image [H, W], anomaly mask [H, W])
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    if orientation == 'vertical':
        src_x = np.random.randint(line_thickness, W - line_thickness)
        offset_x = np.clip(src_x + np.random.randint(-jitter, jitter + 1), 0, W - line_thickness)

        # Extract and paste vertical strip
        patch = img[:, src_x:src_x + line_thickness].copy()
        corrupted[:, offset_x:offset_x + line_thickness] = (
                blend_alpha * patch + (1 - blend_alpha) * corrupted[:, offset_x:offset_x + line_thickness]
        )
        mask[:, offset_x:offset_x + line_thickness] = 1

    elif orientation == 'horizontal':
        src_y = np.random.randint(line_thickness, H - line_thickness)
        offset_y = np.clip(src_y + np.random.randint(-jitter, jitter + 1), 0, H - line_thickness)

        # Extract and paste horizontal strip
        patch = img[src_y:src_y + line_thickness, :].copy()
        corrupted[offset_y:offset_y + line_thickness, :] = (
                blend_alpha * patch + (1 - blend_alpha) * corrupted[offset_y:offset_y + line_thickness, :]
        )
        mask[offset_y:offset_y + line_thickness, :] = 1

    elif orientation == 'diagonal':
        # Diagonal anomalies use a simple offset for the diagonal strip
        diag_len = min(H, W)
        offset = np.random.randint(-jitter, jitter + 1)
        for i in range(diag_len - line_thickness):
            src_y, src_x = i, i
            dst_y, dst_x = np.clip(i + offset, 0, H - line_thickness), np.clip(i + offset, 0, W - line_thickness)
            patch = img[src_y:src_y + line_thickness, src_x:src_x + line_thickness].copy()
            corrupted[dst_y:dst_y + line_thickness, dst_x:dst_x + line_thickness] = (
                    blend_alpha * patch + (1 - blend_alpha) * corrupted[dst_y:dst_y + line_thickness, dst_x:dst_x + line_thickness]
            )
            mask[dst_y:dst_y + line_thickness, dst_x:dst_x + line_thickness] = 1

    return corrupted.astype(np.float32), mask

def apply_masked_noise(x: torch.Tensor,
                       noise_strength: float = 0.2,
                       num_blobs: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies Gaussian noise inside a randomly generated mask.

    Args:
        x (torch.Tensor): Input image [1, H, W]
        noise_strength (float): Standard deviation of Gaussian noise
        num_blobs (int): Number of blobs in the mask

    Returns:
        (corrupted_img, mask): Both as np.ndarray with shape [H, W]
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    mask = generate_random_mask((H, W), num_blobs=num_blobs)
    noise = np.random.normal(loc=0.0, scale=noise_strength, size=(H, W)).astype(np.float32)

    corrupted = img.copy()
    corrupted[mask == 1] += noise[mask == 1]
    corrupted = np.clip(corrupted, 0, 1)

    return corrupted.astype(np.float32), mask.astype(np.float32)


def generate_random_mask(shape: Tuple[int, int],
                         num_blobs: int = 3,
                         radius_range: Tuple[int, int] = (10, 40)) -> np.ndarray:
    """
    Generates a binary mask with random elliptical blobs.

    Args:
        shape (Tuple[int, int]): Shape of the output mask (H, W)
        num_blobs (int): Number of blobs to draw
        radius_range (Tuple[int, int]): Range of blob radii

    Returns:
        np.ndarray: Binary mask of shape [H, W] with values 0 or 1
    """
    H, W = shape
    mask = np.zeros((H, W), dtype=np.uint8)

    for _ in range(num_blobs):
        center_x = np.random.randint(0, W)
        center_y = np.random.randint(0, H)
        rx = np.random.randint(radius_range[0], radius_range[1])
        ry = np.random.randint(radius_range[0], radius_range[1])
        angle = np.random.uniform(0, 360)

        cv2.ellipse(mask,
                    center=(center_x, center_y),
                    axes=(rx, ry),
                    angle=angle,
                    startAngle=0,
                    endAngle=360,
                    color=1,
                    thickness=-1)

    return mask

def apply_cutpaste(x: torch.Tensor,
                   patch_size: Tuple[int, int] = (64, 64),
                   max_translation: int = 32,
                   blend: bool = False,
                   rotate: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Cut a patch from the image and paste it into a different location.

    Args:
        x (torch.Tensor): Single-channel image tensor [1, H, W] in [0, 1]
        patch_size (Tuple[int, int]): Patch size (H, W)
        max_translation (int): Max pixel shift for destination offset
        blend (bool): If True, blend patch instead of hard cut-paste
        rotate (bool): If True, randomly transpose patch

    Returns:
        Tuple[np.ndarray, np.ndarray]: (corrupted image [H, W], anomaly mask [H, W])
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    ph, pw = patch_size

    # 1. Sample source patch position
    src_top = np.random.randint(0, H - ph)
    src_left = np.random.randint(0, W - pw)

    # Extract and optionally rotate the patch
    patch = img[src_top:src_top + ph, src_left:src_left + pw].copy()
    if rotate and np.random.rand() < 0.5:
        patch = patch.T  # transpose

    # 2. Sample destination position with translation offset
    dst_top = np.clip(src_top + np.random.randint(-max_translation, max_translation + 1), 0, H - 1)
    dst_left = np.clip(src_left + np.random.randint(-max_translation, max_translation + 1), 0, W - 1)

    # 3. Determine safe placement region
    dst_h = min(patch.shape[0], H - dst_top)
    dst_w = min(patch.shape[1], W - dst_left)
    patch = patch[:dst_h, :dst_w]

    # 4. Apply paste (blend or hard)
    if blend:
        alpha = np.random.uniform(0.6, 1.0)
        corrupted[dst_top:dst_top + dst_h, dst_left:dst_left + dst_w] = (
                (1 - alpha) * corrupted[dst_top:dst_top + dst_h, dst_left:dst_left + dst_w] + alpha * patch
        )
    else:
        corrupted[dst_top:dst_top + dst_h, dst_left:dst_left + dst_w] = patch

    # 5. Update anomaly mask
    mask[dst_top:dst_top + dst_h, dst_left:dst_left + dst_w] = 1

    return corrupted.astype(np.float32), mask


def apply_texture_patch_with_edge_and_fft(x: torch.Tensor,
                                          patch_size: Tuple[int, int] = (64, 64),
                                          num_patches: int = 2,
                                          edge_weight: float = 0.5,
                                          fft_dampening: float = 0.25,
                                          fft_radius: int = 10,
                                          normalize_patch: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inserts corrupted texture patches using edge exaggeration and FFT distortion.

    Args:
        x (torch.Tensor): Input tensor of shape [1, H, W]
        patch_size (tuple): Size of the patch to corrupt
        num_patches (int): Number of patches to insert
        edge_weight (float): How strongly to amplify Sobel edges (e.g., 0.5–1.0)
        fft_dampening (float): How much to reduce high frequencies (0 = keep, 1 = remove)
        fft_radius (int): Radius around center frequency to preserve
        normalize_patch (bool): Normalize the patch after corruption (optional)

    Returns:
        Tuple of corrupted image and binary mask, both as np.ndarray
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    for _ in range(num_patches):
        top = np.random.randint(0, H - patch_size[0])
        left = np.random.randint(0, W - patch_size[1])

        src_top = np.random.randint(0, H - patch_size[0])
        src_left = np.random.randint(0, W - patch_size[1])
        patch = img[src_top:src_top + patch_size[0], src_left:src_left + patch_size[1]].copy()

        # 🧠 EDGE DISRUPTION
        edge_x = sobel(patch, axis=1)
        edge_y = sobel(patch, axis=0)
        edges = np.sqrt(edge_x ** 2 + edge_y ** 2)
        patch += edge_weight * edges
        patch = np.clip(patch, 0, 1)

        # 🧠 FFT DISRUPTION
        f_patch = fft2(patch)
        f_patch = fftshift(f_patch)
        cy, cx = patch.shape[0] // 2, patch.shape[1] // 2
        rr, cc = np.ogrid[:patch.shape[0], :patch.shape[1]]
        freq_mask = (rr - cy)**2 + (cc - cx)**2 > fft_radius**2
        mask_fft = np.ones_like(f_patch)
        mask_fft[freq_mask] *= (1.0 - fft_dampening)
        f_patch *= mask_fft
        patch = np.real(ifft2(ifftshift(f_patch)))

        # Optional: normalize
        if normalize_patch:
            patch -= patch.min()
            patch /= patch.max() + 1e-8

        patch = np.clip(patch, 0, 1)

        corrupted[top:top + patch_size[0], left:left + patch_size[1]] = patch
        mask[top:top + patch_size[0], left:left + patch_size[1]] = 1

    return corrupted.astype(np.float32), mask


def random_warp(patch: np.ndarray) -> np.ndarray:
    rows, cols = patch.shape
    pts1 = np.float32([[0, 0], [cols - 1, 0], [0, rows - 1]])
    delta = np.random.uniform(-5, 5, size=(3, 2)).astype(np.float32)
    pts2 = pts1 + delta
    M = cv2.getAffineTransform(pts1, pts2)
    warped = cv2.warpAffine(patch, M, (cols, rows), borderMode=cv2.BORDER_REFLECT)
    return warped

def apply_texture_patch(x: torch.Tensor,
                        patch_size: Tuple[int, int] = (64, 64),
                        noise_strength: float = 0.1,
                        contrast_factor: float = 1.5,
                        num_patches: int = 2,
                        blend: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    for _ in range(num_patches):
        top = np.random.randint(0, H - patch_size[0])
        left = np.random.randint(0, W - patch_size[1])

        src_top = np.random.randint(0, H - patch_size[0])
        src_left = np.random.randint(0, W - patch_size[1])
        patch = img[src_top:src_top + patch_size[0], src_left:src_left + patch_size[1]].copy()

        patch = patch * contrast_factor
        patch = np.clip(patch, 0, 1)
        patch = random_noise(patch, mode='gaussian', var=noise_strength ** 2)
        patch = random_warp(patch)  # NEW: Apply random warping

        if blend:
            alpha = np.random.uniform(0.6, 1.0)
            corrupted[top:top + patch_size[0], left:left + patch_size[1]] = (
                    (1 - alpha) * corrupted[top:top + patch_size[0], left:left + patch_size[1]] + alpha * patch
            )
        else:
            corrupted[top:top + patch_size[0], left:left + patch_size[1]] = patch

        mask[top:top + patch_size[0], left:left + patch_size[1]] = 1

    return corrupted.astype(np.float32), mask



def apply_blob_noise_with_texture_distortion(x: torch.Tensor,
                                             num_blobs=20,
                                             radius_range=(10, 30),
                                             noise_strength=0.2,
                                             warp_strength=3.0,
                                             blur_prob=0.5) -> tuple[np.ndarray, np.ndarray]:
    """
    Apply localized blob distortions that break the texture structure.

    Args:
        x (torch.Tensor): Input grayscale tensor [1, H, W] in [0, 1].
        num_blobs (int): Number of blobs to apply.
        radius_range (tuple): Min/max blob radius.
        noise_strength (float): Intensity variation.
        warp_strength (float): Elastic warp strength.
        blur_prob (float): Probability of applying blur.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Corrupted image and binary mask, both [H, W].
    """
    image = x.squeeze().cpu().numpy()
    h, w = image.shape
    corrupted = image.copy()
    mask = np.zeros_like(image, dtype=np.uint8)

    for _ in range(num_blobs):
        r = random.randint(*radius_range)
        cy = random.randint(r, h - r)
        cx = random.randint(r, w - r)

        rr, cc = disk((cy, cx), radius=r, shape=image.shape)
        blob_mask = np.zeros_like(image, dtype=np.uint8)
        blob_mask[rr, cc] = 1

        patch = corrupted[cy - r:cy + r, cx - r:cx + r]
        if patch.shape[0] != 2 * r or patch.shape[1] != 2 * r:
            continue  # Skip invalid blobs

        # Elastic deformation
        dx = gaussian_filter((np.random.rand(*patch.shape) * 2 - 1), sigma=4) * warp_strength
        dy = gaussian_filter((np.random.rand(*patch.shape) * 2 - 1), sigma=4) * warp_strength
        x_grid, y_grid = np.meshgrid(np.arange(patch.shape[1]), np.arange(patch.shape[0]))
        indices = (y_grid + dy, x_grid + dx)
        warped = map_coordinates(patch, indices, order=1, mode='reflect')

        # Optional blur
        if random.random() < blur_prob:
            warped = cv2.GaussianBlur(warped, (3, 3), 0)

        # Noise + clip
        warped += np.random.uniform(-noise_strength, noise_strength, size=warped.shape)
        warped = np.clip(warped, 0.0, 1.0)

        # Blend back into the image
        mask_region = blob_mask[cy - r:cy + r, cx - r:cx + r]
        corrupted_region = corrupted[cy - r:cy + r, cx - r:cx + r]
        corrupted_region[mask_region == 1] = warped[mask_region == 1]
        corrupted[cy - r:cy + r, cx - r:cx + r] = corrupted_region

        # Update anomaly mask
        mask[rr, cc] = 1

    return corrupted.astype(np.float32), mask.astype(np.float32)

def apply_texture_patch_2(x: torch.Tensor,
                        patch_size: Tuple[int, int] = (64, 64),
                        noise_strength: float = 0.1,
                        contrast_factor: float = 1.5,
                        num_patches: int = 2,
                        blend: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Insert one or more foreign patches into the image to simulate thread/weave anomalies.

    Args:
        x (torch.Tensor): Single-channel tensor image [1, H, W], in [0, 1]
        patch_size (tuple): (H, W) of patch to insert
        noise_strength (float): Amount of Gaussian noise to add to patch
        contrast_factor (float): How much to scale patch contrast
        num_patches (int): How many patches to insert
        blend (bool): Whether to alpha blend the patch into background

    Returns:
        Tuple[np.ndarray, np.ndarray]: (corrupted image [H, W], binary anomaly mask [H, W])
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    for _ in range(num_patches):
        # Random top-left corner
        top = np.random.randint(0, H - patch_size[0])
        left = np.random.randint(0, W - patch_size[1])

        # Extract a patch from somewhere else in the image
        src_top = np.random.randint(0, H - patch_size[0])
        src_left = np.random.randint(0, W - patch_size[1])
        patch = img[src_top:src_top + patch_size[0], src_left:src_left + patch_size[1]].copy()

        # Apply texture corruption
        patch = patch * contrast_factor
        patch = np.clip(patch, 0, 1)
        patch = random_noise(patch, mode='gaussian', var=noise_strength ** 2)

        # Optionally alpha blend into background
        if blend:
            alpha = np.random.uniform(0.6, 1.0)
            corrupted[top:top + patch_size[0], left:left + patch_size[1]] = (
                    (1 - alpha) * corrupted[top:top + patch_size[0], left:left + patch_size[1]] + alpha * patch
            )
        else:
            corrupted[top:top + patch_size[0], left:left + patch_size[1]] = patch

        # Mark the region in the mask
        mask[top:top + patch_size[0], left:left + patch_size[1]] = 1

    return corrupted.astype(np.float32), mask
