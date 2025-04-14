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
import matplotlib.pyplot as plt

def apply_masked_noise(x: torch.Tensor,
                       noise_strength: float = 0.2,
                       num_blobs: int = 3,
                       use_fray: bool = False,
                       fray_strength: int = 1
                       ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies Gaussian noise inside a randomly generated mask, and validates conversions.

    Args:
        x (torch.Tensor): Input image [1, H, W]
        noise_strength (float): Std. deviation of Gaussian noise
        num_blobs (int): Number of blobs in the mask
        visualize (bool): If True, displays mask and difference map

    Returns:
        Tuple: (corrupted image, binary mask), both [H, W] np.ndarrays
    """
    # Clone x to avoid in-place contamination
    x_orig = x.clone()

    # Convert tensor to NumPy safely
    img = x.squeeze().cpu().detach().numpy()  # [H, W]
    x_np = x_orig.squeeze().cpu().detach().numpy()  # Just in case

    # Check for any differences between the two
    conversion_diff = np.abs(img - x_np)
    max_conv_diff = np.max(conversion_diff)

    if max_conv_diff > 1e-6:
        print(f"⚠️  WARNING: Tensor → NumPy conversion introduced difference! Max diff: {max_conv_diff:.6f}")

    H, W = img.shape
    mask = generate_random_mask((H, W), num_blobs=num_blobs, fray=use_fray, fray_strength=fray_strength)
    mask = (mask > 0).astype(np.uint8)

    noise = np.random.normal(loc=0.0, scale=noise_strength, size=(H, W)).astype(np.float32)

    corrupted = img.copy()
    corrupted[mask == 1] += noise[mask == 1]
    corrupted = np.clip(corrupted, 0, 1)

    # Check if anything outside the mask changed
    diff_outside = np.abs(corrupted - img)
    max_diff_outside = np.max(diff_outside[mask == 0])
    if max_diff_outside > 1e-6:
        print(f"❌ Pixels outside mask changed! Max diff: {max_diff_outside:.6f}")    

    return corrupted.astype(np.float32), mask.astype(np.float32)



def generate_random_mask(shape: Tuple[int, int],
                         num_blobs: int = 3,
                         radius_range: Tuple[int, int] = (2, 15),
                         fray: bool = True,
                         fray_strength: float = 1.0) -> np.ndarray:
    """
    Generates a binary mask with random elliptical blobs.
    Optionally perturbs the ellipse edges for "fraying".

    Args:
        shape (Tuple[int, int]): Output mask shape (H, W)
        num_blobs (int): Number of ellipses
        radius_range (Tuple[int, int]): Ellipse axis ranges
        fray (bool): Whether to perturb the blob edges
        fray_strength (float): Max pixel displacement for fray

    Returns:
        Binary mask [H, W] with values 0 or 1
    """
    H, W = shape
    mask = np.zeros((H, W), dtype=np.uint8)

    for _ in range(num_blobs):
        center_x = np.random.randint(0, W)
        center_y = np.random.randint(0, H)
        rx = np.random.randint(radius_range[0], radius_range[1])
        ry = np.random.randint(radius_range[0], radius_range[1])
        angle = np.random.uniform(0, 360)

        # Draw filled ellipse
        single_blob = np.zeros((H, W), dtype=np.uint8)
        cv2.ellipse(
            single_blob,
            center=(center_x, center_y),
            axes=(rx, ry),
            angle=angle,
            startAngle=0,
            endAngle=360,
            color=255,
            thickness=-1,
            lineType=cv2.LINE_8  # Explicitly non-antialiased
        )

        if fray:
            contours, _ = cv2.findContours(single_blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cnt = max(contours, key=cv2.contourArea).astype(np.float32)
                perturbation = np.random.uniform(-fray_strength, fray_strength, size=cnt.shape).astype(np.float32)
                perturbed_cnt = (cnt + perturbation).astype(np.int32)
                frayed_blob = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(frayed_blob, [perturbed_cnt], 255)
                single_blob = (frayed_blob > 0).astype(np.uint8)
            else:
                single_blob = (single_blob > 0).astype(np.uint8)
        else:
            single_blob = (single_blob > 0).astype(np.uint8)

        # Combine with the full mask
        mask = np.clip(mask + single_blob, 0, 1)

    return mask

def apply_fissure_anomaly(
    x: torch.Tensor,
    num_fissures: int = 1,
    length_range: Tuple[int, int] = (50, 100),
    thickness_range: Tuple[int, int] = (1, 3),
    color_shift_range: Tuple[float, float] = (-0.3, 0.3),
    continuity: float = 0.9,
    wiggle_strength: float = 0.2,
    blend_alpha: float = 0.8,
    blur_ksize: int = 3,
    blur_sigma: float = 1.0,
    seed: int = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates thin crack-like fissures in the image. Fissures can be bright or dark,
    continuous or partially broken, and vary in thickness and length.

    How it works:
      - For each fissure:
        1. Generate a random path (random walk) of given length.
        2. Randomly skip drawing some path segments based on 'continuity'
           to simulate breaks.
        3. Draw path onto a mask with chosen thickness.
      - Blur the mask to soften edges and blend it into the image either as a
        bright or dark line.

    Args:
        x (torch.Tensor): 
            Single-channel image [1, H, W] with values in [0,1].
        num_fissures (int): 
            How many separate cracks to generate.
        length_range (Tuple[int,int]): 
            (min_length, max_length) for each fissure path in pixels.
        thickness_range (Tuple[int,int]): 
            (min_thickness, max_thickness) of fissure lines in pixels.
        color_shift_range (Tuple[float,float]): 
            Shift in brightness. Negative => dark, positive => bright.
            e.g. (-0.3,0.3).
        continuity (float): 
            In [0..1], fraction of path points to keep. 
            e.g. 0.9 => 90% of segments drawn, 10% random breaks => crack effect.
        wiggle_strength (float): 
            Maximum angle deviation at each step for random walk.
        blend_alpha (float): 
            How strongly the fissure overrides original pixel. Typically ~0.8.
        blur_ksize (int): 
            Kernel size for Gaussian blur on the line mask (should be odd).
        blur_sigma (float): 
            Sigma for Gaussian blur on the line mask.
        seed (int): 
            Optional random seed for reproducibility.

    Returns:
        corrupted (np.ndarray [H, W]): 
            Image with fissure(s) drawn in.
        mask (np.ndarray [H, W]): 
            Binary mask of fissure region (unblurred).
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    # Convert tensor to numpy [H, W]
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    global_mask = np.zeros_like(img, dtype=np.uint8)

    for _ in range(num_fissures):
        # 1) Random path length & thickness
        path_length = random.randint(*length_range)
        thickness = random.randint(*thickness_range)

        # 2) Decide if fissure is bright or dark
        color_shift = random.uniform(*color_shift_range)
        # Negative => dark crack, positive => bright crack

        # 3) Generate random path using a random walk
        start_x = random.randint(0, W - 1)
        start_y = random.randint(0, H - 1)
        angle = random.uniform(0, 2 * np.pi)
        path_points = [(start_x, start_y)]

        for __ in range(path_length):
            # Randomly wiggle the angle
            angle += random.uniform(-wiggle_strength, wiggle_strength)
            # Move 1 pixel in the current angle
            new_x = np.clip(path_points[-1][0] + np.cos(angle), 0, W - 1)
            new_y = np.clip(path_points[-1][1] + np.sin(angle), 0, H - 1)
            path_points.append((int(round(new_x)), int(round(new_y))))

        # 4) Draw path on a temporary mask, skipping some segments to create cracks
        line_mask = np.zeros_like(img, dtype=np.uint8)
        for i in range(1, len(path_points)):
            if random.random() <= continuity:
                p1 = path_points[i - 1]
                p2 = path_points[i]
                cv2.line(line_mask, p1, p2, color=1, thickness=thickness)

        # Merge with the global mask for all fissures
        global_mask = np.maximum(global_mask, line_mask)

        # 5) Create a blurred version of the line mask for soft edges
        #    We'll do final blending once, after all fissures are combined.
        #    But we can accumulate them in the global_mask first.

    # At this point, global_mask has all fissures drawn (binary 0/1).
    blurred_mask = cv2.GaussianBlur(
        global_mask.astype(np.float32),
        (blur_ksize, blur_ksize),
        blur_sigma
    )
    max_val = blurred_mask.max()
    if max_val > 1e-8:
        blurred_mask /= max_val

    # 6) For the final color shift, we can pick a single shift or vary by fissure?
    #    The simplest approach is to re-pick a color shift for *each pixel*, 
    #    but that might look unnatural. 
    #    Instead, we can pick a single color shift for the entire set of fissures 
    #    or pick one for each fissure and store them. 
    #
    #    For demonstration, let's pick a single color shift for the entire combined mask 
    #    to keep it straightforward:
    #      - If you want each fissure to have a different color, 
    #        you'd do the color shift inside the loop. 
    #        Then you'd blend each line separately. 
    #
    #    We'll replicate the final shift approach from the last iteration above:
    #    Actually we want each fissure to have the same final effect, so let's 
    #    just randomize color_shift once if num_fissures=1. 
    #    If you want multiple cracks with multiple brightness changes, 
    #    do it inside the loop. 
    #
    #  => We'll do a single shift for the entire set. 
    #     Feel free to adapt the approach as needed.
    final_color_shift = random.uniform(*color_shift_range)

    # 7) Blend the fissures with the image
    # If final_color_shift < 0 => dark crack, else bright.
    # new_pixel = old_pixel + (final_color_shift)*(blurred_mask*blend_alpha)
    # then clamp to [0,1]

    # SHIFT
    shift_map = (final_color_shift * blurred_mask * blend_alpha)
    # We add this shift to the original image
    corrupted = corrupted + shift_map
    corrupted = np.clip(corrupted, 0.0, 1.0)

    return corrupted.astype(np.float32), global_mask.astype(np.float32)

def apply_collapsed_region_anomaly(
    x: torch.Tensor,
    coverage_fraction_range: Tuple[float, float] = (0.1, 0.4),
    brightness_shift_range: Tuple[float, float] = (-0.3, 0.3),
    blend_alpha: float = 1.0,
    blur_ksize: int = 21,
    blur_sigma: float = 8.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Simulates a brightness shift (fade or increase) in either the top or bottom
    region of the image. A random strip is selected and given a brightness shift
    (negative => dim, positive => brighten), with a soft, blurred boundary.

    Args:
        x (torch.Tensor):
            Single-channel input image [1, H, W] in [0, 1].
        coverage_fraction_range (Tuple[float, float]):
            The fraction of the image height to be shifted. e.g. (0.1, 0.4)
            => region is ~10–40% of total height.
        brightness_shift_range (Tuple[float, float]):
            Range of brightness shift. -0.3 => up to 30% dim; +0.3 => up to 30% brighten.
            0 => no shift.
        blend_alpha (float):
            How strongly the shift is applied in the selected region, after boundary blur.
            1.0 => fully apply, 0.5 => partially apply.
        blur_ksize (int):
            Kernel size for Gaussian blur on the region boundary (must be odd).
        blur_sigma (float):
            Sigma for the Gaussian blur to create a smooth boundary.

    Returns:
        corrupted (np.ndarray [H, W]):
            The image with a brightness shift region at top/bottom.
        mask (np.ndarray [H, W]):
            Binary mask (0/1) marking the chosen region (unblurred).
    """
    # Convert tensor to a numpy array [H, W]
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    # 1. Determine how tall the region is
    coverage_fraction = random.uniform(*coverage_fraction_range)
    region_height = max(1, int(round(H * coverage_fraction)))

    # 2. Randomly choose top or bottom for the shift
    collapse_top = bool(random.getrandbits(1))
    if collapse_top:
        region_start, region_end = 0, region_height
    else:
        region_start, region_end = H - region_height, H

    # 3. Create a binary mask for that region
    mask[region_start:region_end, :] = 1

    # 4. Blur the mask to get a soft boundary
    blurred_mask = cv2.GaussianBlur(
        mask.astype(np.float32),
        (blur_ksize, blur_ksize),
        blur_sigma
    )
    # Normalize to [0, 1]
    max_val = blurred_mask.max()
    if max_val > 1e-8:
        blurred_mask /= max_val

    # 5. Pick a brightness shift: negative => dim, positive => brighten
    shift = random.uniform(*brightness_shift_range)

    # 6. Compute the shifted region
    #    final_pixel = original * (1 + shift), clipped to [0, 1]
    shifted_region = np.clip(img * (1.0 + shift), 0.0, 1.0)

    # 7. Blend with original image using the blurred mask & blend_alpha
    alpha_mask = blurred_mask * blend_alpha
    corrupted = img * (1 - alpha_mask) + shifted_region * alpha_mask

    return corrupted.astype(np.float32), mask.astype(np.float32)


# def apply_collapsed_region_anomaly(
#     x: torch.Tensor,
#     coverage_fraction_range: Tuple[float, float] = (0.1, 0.4),
#     dim_factor_range: Tuple[float, float] = (0.0, 0.3),
#     blend_alpha: float = 1.0,
#     blur_ksize: int = 21,
#     blur_sigma: float = 8.0
# ) -> Tuple[np.ndarray, np.ndarray]:
#     """
#     Simulates a full brightness collapse (fade/dimming) of the top or bottom region
#     of the image. The region is chosen randomly (top/bottom) and covers a fraction
#     of the image height. A blurred transition ensures a soft fade boundary.

#     Args:
#         x (torch.Tensor): Single-channel input image [1, H, W] in [0, 1].
#         coverage_fraction_range (Tuple[float, float]): Range for fraction of image height
#             to collapse. Example: (0.1, 0.4) => 10–40% of total height.
#         dim_factor_range (Tuple[float, float]): How dark the collapsed region is, [0..1].
#             0.0 = black, 0.3 = light fade, etc.
#         blend_alpha (float): How strongly we apply the dimming. 1.0 = fully apply dim,
#             0.5 => half strength. Typically in [0.8, 1.0].
#         blur_ksize (int): Kernel size for Gaussian blur on the boundary mask (must be odd).
#         blur_sigma (float): Sigma for Gaussian blur on the boundary mask.

#     Returns:
#         Tuple[np.ndarray, np.ndarray]:
#             corrupted (np.ndarray [H, W]): The image with a collapsed brightness region.
#             mask (np.ndarray [H, W]): Binary mask (0/1) indicating the collapsed region
#                                       (unblurred).
#     """
#     # Convert tensor to numpy
#     img = x.squeeze().cpu().numpy()
#     H, W = img.shape

#     corrupted = img.copy()
#     mask = np.zeros_like(img, dtype=np.uint8)

#     # Determine how tall the collapsed region is
#     coverage_fraction = random.uniform(*coverage_fraction_range)
#     collapsed_height = max(1, int(round(H * coverage_fraction)))

#     # Randomly choose top or bottom
#     collapse_top = bool(random.getrandbits(1))

#     if collapse_top:
#         region_start, region_end = 0, collapsed_height
#     else:
#         region_start, region_end = H - collapsed_height, H

#     # 1. Create a binary mask for the region
#     mask[region_start:region_end, :] = 1

#     # 2. Generate blurred boundary for soft transition
#     #    We'll blur the entire mask, then alpha-blend
#     blurred_mask = cv2.GaussianBlur(
#         mask.astype(np.float32),
#         (blur_ksize, blur_ksize),
#         blur_sigma
#     )

#     # Normalize to [0, 1] if needed
#     max_val = blurred_mask.max()
#     if max_val > 1e-8:  # avoid div-by-zero
#         blurred_mask /= max_val

#     # 3. Decide how dark to make this collapsed region
#     dim_factor = random.uniform(*dim_factor_range)
#     # The region's final pixel intensity = original * (1 - dim_factor)
#     # If dim_factor=0.3 => region goes 70% of original brightness

#     # 4. Combine the effect with optional blend_alpha
#     # Full fade in region: new_pixel = original * (1 - dim_factor)
#     # Then we blend with alpha mask => new_pixel = old*(1 - alpha_mask) + collapsed*(alpha_mask)
#     # => collapsed = original*(1 - dim_factor)
#     collapsed_region = img * (1 - dim_factor)
#     alpha_mask = blurred_mask * blend_alpha

#     # Final combination
#     corrupted = (
#         img * (1 - alpha_mask) +
#         collapsed_region * alpha_mask
#     )

#     return corrupted.astype(np.float32), mask.astype(np.float32)


def apply_line_stretch_compress_anomaly(
    x: torch.Tensor,
    line_thickness_range: Tuple[int, int] = (2, 8),
    scale_factor_range: Tuple[float, float] = (0.5, 1.5),
    blend_alpha: float = 1.0,
    blur_ksize: int = 15,
    blur_sigma: float = 5.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Randomly selects a horizontal band (a few rows thick), shrinks or stretches it
    vertically, then reinserts it with a soft blend so transitions are not abrupt.

    This can make pattern "dots" appear collapsed or elongated in that band.

    Args:
        x (torch.Tensor): Single-channel input [1, H, W] with values in [0, 1].
        line_thickness_range (Tuple[int,int]): Min/max thickness (in rows) of the band.
        scale_factor_range (Tuple[float,float]): Range of possible vertical scaling factors.
            e.g. (0.5, 1.5) means can shrink to 50% height or stretch to 150% height.
        blend_alpha (float): Intensity of blending; 1.0 fully applies the scaled band
            in the region, 0.0 would keep the original. Typically ~0.8–1.0.
        blur_ksize (int): Kernel size for Gaussian blur on the band mask edges (should be odd).
        blur_sigma (float): Sigma for the Gaussian blur.

    Returns:
        (corrupted, mask): 
            corrupted: np.ndarray [H, W], float32
            mask: np.ndarray [H, W], float32 (binary 0/1 region of the band, unblurred)
    """
    # Convert to numpy array
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    # Copy original image, create blank mask
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    # 1. Choose random band thickness
    thickness = random.randint(*line_thickness_range)
    if thickness >= H:
        # If thickness is somehow too large, clamp to H-1 or skip
        thickness = H - 1 if H > 1 else 1

    # 2. Randomly pick where the band starts in vertical dimension
    y_start = random.randint(0, H - thickness)
    y_end = y_start + thickness

    # 3. Extract the subregion (band) from the image
    subregion = corrupted[y_start:y_end, :].copy()  # shape = [thickness, W]

    # 4. Decide a scale factor for vertical resizing
    scale_factor = random.uniform(*scale_factor_range)
    new_height = max(1, int(round(thickness * scale_factor)))

    # 5. Resize subregion to (new_height, W)
    resized_subregion = cv2.resize(
        subregion, (W, new_height), interpolation=cv2.INTER_LINEAR
    )  # shape = [new_height, W]

    # 6. Create a final region (same shape as original subregion) to place the scaled data
    final_subregion = np.zeros_like(subregion)

    if new_height < thickness:
        # We compress: put the resized content at the top, replicate last row
        final_subregion[:new_height, :] = resized_subregion
        if new_height < thickness:
            final_subregion[new_height:, :] = resized_subregion[-1:, :]
    elif new_height > thickness:
        # We stretch: place only the top 'thickness' rows of the resized content
        final_subregion[:, :] = resized_subregion[:thickness, :]
    else:
        # Exactly same size
        final_subregion = resized_subregion

    # 7. Create a binary mask for the band region [thickness x W]
    band_mask = np.ones((thickness, W), dtype=np.float32)

    # 8. Blur the band_mask edges vertically for a soft transition
    # We'll create a suitable blur by applying Gaussian blur in (thickness, W)
    blurred_local_mask = cv2.GaussianBlur(
        band_mask, (blur_ksize, blur_ksize), blur_sigma
    )

    # Normalize to [0, 1] if needed
    max_val = blurred_local_mask.max()
    if max_val > 0:
        blurred_local_mask /= max_val

    # 9. Compute final blended subregion
    # blend: out = orig * (1 - alpha * blurred_mask) + new * (alpha * blurred_mask)
    # but let's incorporate 'blend_alpha' as well
    alpha_mask = blurred_local_mask * blend_alpha

    blended_subregion = (
        subregion * (1 - alpha_mask) + final_subregion * alpha_mask
    )

    # 10. Write blended_subregion back into corrupted image
    corrupted[y_start:y_end, :] = blended_subregion

    # 11. Update the global mask (binary 0 or 1)
    #    We only store 1 for the band region, ignoring blur for the final mask
    mask[y_start:y_end, :] = 1

    return corrupted.astype(np.float32), mask.astype(np.float32)

def apply_soft_brightness_patch(
    x: torch.Tensor,
    coverage_fraction_range: Tuple[float, float] = (0.1, 0.3),
    brightness_shift_range: Tuple[float, float] = (-0.2, 0.2),
    orientation: str = "vertical",
    blend_alpha: float = 1.0,
    blur_ksize: int = 21,
    blur_sigma: float = 10.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates a large band with a slight brightness shift across the image.
    The band can be oriented either vertically or horizontally, with soft edges.

    Args:
        x (torch.Tensor): Single-channel input image [1, H, W] in [0, 1].
        coverage_fraction_range (Tuple[float, float]): 
            Range of fractional coverage of the image dimension (width if vertical, height if horizontal).
        brightness_shift_range (Tuple[float, float]): 
            Range from which we sample the brightness offset (negative = darker, positive = brighter).
        orientation (str): 'vertical' or 'horizontal' (no diagonal).
            - vertical: the band spans the entire height, partial width.
            - horizontal: the band spans the entire width, partial height.
        blend_alpha (float): How strongly the brightness shift overrides the original pixels.
            - 1.0 means full brightness shift in the band region.
            - <1.0 blends with the original image.
        blur_ksize (int): Kernel size for Gaussian blur on the band mask (should be odd).
        blur_sigma (float): Sigma for the Gaussian blur.

    Returns:
        (corrupted_img, anomaly_mask):
            corrupted_img (np.ndarray): Image with the brightness-shift band anomaly, shape [H, W].
            anomaly_mask (np.ndarray): Binary mask of the band region, shape [H, W].
    """
    # Convert tensor to a numpy array
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    # 1. Determine coverage fraction and brightness shift
    coverage_fraction = random.uniform(*coverage_fraction_range)
    brightness_shift = random.uniform(*brightness_shift_range)

    # 2. Generate the binary band mask
    if orientation == "vertical":
        # Band extends top to bottom, random x-start
        band_width = int(round(coverage_fraction * W))
        if band_width < 1:
            return corrupted.astype(np.float32), mask.astype(np.float32)
        x_start = random.randint(0, max(0, W - band_width))
        mask[:, x_start:x_start + band_width] = 1

    elif orientation == "horizontal":
        # Band extends left to right, random y-start
        band_height = int(round(coverage_fraction * H))
        if band_height < 1:
            return corrupted.astype(np.float32), mask.astype(np.float32)
        y_start = random.randint(0, max(0, H - band_height))
        mask[y_start:y_start + band_height, :] = 1

    else:
        # Fallback if incorrect orientation is provided
        return corrupted.astype(np.float32), mask.astype(np.float32)

    # 3. Blur the mask edges for a soft transition
    blurred_mask = cv2.GaussianBlur(
        mask.astype(np.float32),
        (blur_ksize, blur_ksize),
        blur_sigma
    )
    max_val = blurred_mask.max()
    if max_val > 0:
        blurred_mask /= max_val  # normalize to [0, 1]

    # 4. Apply brightness shift
    #    - 'brightness_shift' is added to the pixel
    #    - 'blend_alpha' controls how strongly we override the original
    #    - final shift = brightness_shift * blurred_mask * blend_alpha
    shift_region = brightness_shift * blurred_mask * blend_alpha
    corrupted = np.clip(corrupted + shift_region, 0.0, 1.0)

    # The final mask is simply the original band region (0/1). 
    # Use 'mask' to mark the anomaly area in ground truth.
    return corrupted.astype(np.float32), mask.astype(np.float32)


def apply_collapsed_dot_anomaly(
    x: torch.Tensor,
    radius_range: Tuple[int, int] = (3, 10),
    warp_strength: float = 2.0,
    darkness_range: Tuple[float, float] = (0.0, 0.2),
    blend_alpha: float = 0.8,
    blur_ksize: int = 5,
    blur_sigma: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates a small, irregular dark spot anomaly in the image.
    
    This function:
        1. Draws a small elliptical shape in a random location.
        2. Applies a slight elastic warp for irregular edges.
        3. Fills that region with a dark intensity blend.
        4. Blurs the mask edges for a natural blend.

    Args:
        x (torch.Tensor): Single-channel input image [1, H, W] in [0, 1].
        radius_range (Tuple[int, int]): Range of ellipse radius (axes) for the spot (min, max).
        warp_strength (float): Elastic warp intensity for irregular shape.
        darkness_range (Tuple[float, float]): Range of darkness (0.0 = pure black).
        blend_alpha (float): Controls how dark the spot is blended into the image.
        blur_ksize (int): Kernel size for Gaussian blur on the mask.
        blur_sigma (float): Standard deviation for Gaussian blur on the mask.

    Returns:
        Tuple[np.ndarray, np.ndarray]: 
            corrupted_image (np.ndarray): The image with the dark spot anomaly.
            anomaly_mask (np.ndarray): Binary mask of the anomaly region (0 or 1).
    """
    # Convert input tensor to numpy array
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    # 1. Random ellipse placement
    center_x = random.randint(0, W - 1)
    center_y = random.randint(0, H - 1)
    rx = random.randint(*radius_range)  # horizontal axis
    ry = random.randint(*radius_range)  # vertical axis
    angle = random.uniform(0, 360)

    # Create a base binary ellipse
    ellipse_mask = np.zeros((H, W), dtype=np.uint8)
    cv2.ellipse(
        ellipse_mask,
        center=(center_x, center_y),
        axes=(rx, ry),
        angle=angle,
        startAngle=0,
        endAngle=360,
        color=1,
        thickness=-1
    )

    # 2. Elastic warp for irregular shape
    if warp_strength > 0:
        # Slight random displacement fields
        dx = cv2.GaussianBlur(
            (np.random.rand(H, W) * 2 - 1).astype(np.float32),
            (5, 5),
            0
        ) * warp_strength
        dy = cv2.GaussianBlur(
            (np.random.rand(H, W) * 2 - 1).astype(np.float32),
            (5, 5),
            0
        ) * warp_strength

        x_grid, y_grid = np.meshgrid(
            np.arange(W, dtype=np.float32), 
            np.arange(H, dtype=np.float32)
        )
        map_x = x_grid + dx
        map_y = y_grid + dy

        warped_ellipse = cv2.remap(
            ellipse_mask.astype(np.float32),
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )
        warped_ellipse = (warped_ellipse > 0.5).astype(np.uint8)
    else:
        warped_ellipse = ellipse_mask

    # Merge into final anomaly mask
    mask = np.clip(mask + warped_ellipse, 0, 1).astype(np.uint8)

    # 3. Blur the mask edges
    blurred_mask = cv2.GaussianBlur(
        mask.astype(np.float32), 
        (blur_ksize, blur_ksize), 
        blur_sigma
    )

    # Normalize the blurred mask to [0, 1]
    if blurred_mask.max() > 0:
        blurred_mask /= blurred_mask.max()

    # 4. Determine the darkness level and blend
    #    We choose a random darkness in [darkness_range[0], darkness_range[1]]
    darkness = random.uniform(*darkness_range)

    # The final intensity we apply: darkness * blend_alpha at the most opaque center
    dark_spot = darkness * blurred_mask * blend_alpha

    # Blend: 
    # We lighten or darken the underlying pixel depending on darkness 
    # (since darkness likely near 0, it effectively darkens).
    #  - The region covered by the mask is replaced with dark_spot plus the remainder of original pixel.
    #  - This is a mild blending approach. Adjust as needed for a deeper effect.
    corrupted = corrupted * (1 - blurred_mask * blend_alpha) + dark_spot

    return corrupted.astype(np.float32), mask.astype(np.float32)


def apply_short_wiggle_dark_stroke(
    x: torch.Tensor,
    length_range: Tuple[int, int] = (15, 30),
    thickness_range: Tuple[int, int] = (1, 3),
    wiggle_strength: float = 0.2,
    darkness_range: Tuple[float, float] = (0.0, 0.3),
    blend_alpha: float = 0.9,
    blur_ksize: int = 5,
    blur_sigma: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates a short, wiggly, dark stroke anomaly in the image, with soft edges.

    This function draws a line using a random walk and then applies a Gaussian blur
    on the line mask to achieve smoother blending with the surrounding pixels.

    Args:
        x (torch.Tensor): Single-channel input image [1, H, W] with values in [0, 1].
        length_range (Tuple[int, int]): Range of lengths for the anomaly stroke.
        thickness_range (Tuple[int, int]): Thickness range of the stroke.
        wiggle_strength (float): Degree of curvature/wiggle in the stroke.
        darkness_range (Tuple[float, float]): Brightness range of the stroke (0.0 is black).
        blend_alpha (float): How strongly the anomaly blends into the original image (max stroke intensity).
        blur_ksize (int): Kernel size for Gaussian blur on the line mask (should be odd).
        blur_sigma (float): Sigma for Gaussian blur on the line mask.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Corrupted image and anomaly mask, both with shape [H, W].
    """

    # Convert tensor to numpy [H, W]
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    # Copy original image and create a blank mask
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    # Random starting point
    x_start = random.randint(0, W - 1)
    y_start = random.randint(0, H - 1)

    # Random properties
    length = random.randint(*length_range)
    thickness = random.randint(*thickness_range)
    darkness = random.uniform(*darkness_range)

    # Initialize points (the line path)
    points = [(x_start, y_start)]
    angle = random.uniform(0, 2 * np.pi)  # random initial direction

    for _ in range(length):
        # Randomly adjust direction to create wiggle
        angle += random.uniform(-wiggle_strength, wiggle_strength)
        x_next = np.clip(points[-1][0] + np.cos(angle), 0, W - 1)
        y_next = np.clip(points[-1][1] + np.sin(angle), 0, H - 1)
        points.append((int(round(x_next)), int(round(y_next))))

    # Draw the wiggly line on a binary mask
    line_mask = np.zeros_like(mask, dtype=np.uint8)
    for i in range(1, len(points)):
        cv2.line(line_mask, points[i - 1], points[i], color=1, thickness=thickness)

    # Apply Gaussian blur to soften the mask edges
    blurred_line_mask = cv2.GaussianBlur(
        line_mask.astype(np.float32),
        (blur_ksize, blur_ksize),
        blur_sigma
    )

    # Normalize blurred mask to [0, 1]
    max_val = blurred_line_mask.max()
    if max_val > 0:
        blurred_line_mask /= max_val

    # Compute stroke intensity and apply it
    # stroke_intensity = darkness * blend_alpha at the fully opaque center
    stroke_intensity = darkness * blurred_line_mask * blend_alpha

    # Blend stroke into the corrupted image
    # (1 - blurred_line_mask*blend_alpha) keeps some portion of the original pixel
    corrupted = corrupted * (1 - blurred_line_mask * blend_alpha) + stroke_intensity

    # Final anomaly mask remains the binary line
    mask[line_mask == 1] = 1

    return corrupted.astype(np.float32), mask.astype(np.float32)


def apply_small_blob_anomaly(x: torch.Tensor,
                             radius_range: Tuple[int, int] = (3, 8),
                             warp_strength: float = 2.0,
                             noise_type: str = 'gaussian',
                             noise_strength: float = 0.1,
                             blend_alpha: float = 0.8) -> Tuple[np.ndarray, np.ndarray]:
    """
    Creates a small elliptical blob anomaly with optional warp distortion,
    then fills it with subtle noise and blends it into the image.
    
    Args:
        x (torch.Tensor): Single-channel input image [1, H, W] in [0, 1].
        radius_range (Tuple[int, int]): Min/max ellipse radius (axes) for the blob.
        warp_strength (float): Elastic warp intensity (2.0 is moderate).
        noise_type (str): 'gaussian' or 'uniform'.
        noise_strength (float): Controls contrast/variance of the blob's noise.
        blend_alpha (float): Blending factor; higher → more noticeable anomaly.
        
    Returns:
        (corrupted_img, anomaly_mask): both np.ndarray [H, W].
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    # 1. Random ellipse placement
    center_x = np.random.randint(0, W)
    center_y = np.random.randint(0, H)
    rx = np.random.randint(radius_range[0], radius_range[1])  # horizontal axis
    ry = np.random.randint(radius_range[0], radius_range[1])  # vertical axis
    angle = np.random.uniform(0, 360)

    single_blob = np.zeros((H, W), dtype=np.uint8)
    cv2.ellipse(single_blob,
                center=(center_x, center_y),
                axes=(rx, ry),
                angle=angle,
                startAngle=0,
                endAngle=360,
                color=1,
                thickness=-1)

    # 2. Warp the blob slightly for irregular shape
    #   (elastic distortion using random displacement fields)
    if warp_strength > 0.0:
        sub_mask = single_blob.copy().astype(np.float32)
        dx = gaussian_filter((np.random.rand(H, W) * 2 - 1), sigma=5) * warp_strength
        dy = gaussian_filter((np.random.rand(H, W) * 2 - 1), sigma=5) * warp_strength
        
        x_grid, y_grid = np.meshgrid(np.arange(W), np.arange(H))
        map_x = x_grid + dx
        map_y = y_grid + dy

        # warp the sub_mask
        warped_mask = map_coordinates(sub_mask, [map_y, map_x], order=1, mode='reflect')
        warped_mask = (warped_mask > 0.5).astype(np.uint8)
    else:
        warped_mask = single_blob

    # Merge into final anomaly mask
    mask = np.clip(mask + warped_mask, 0, 1).astype(np.uint8)

    # 3. Generate anomaly fill (noise patch)
    if noise_type == 'uniform':
        anomaly_fill = np.random.uniform(0, 1, size=(H, W)).astype(np.float32)
    else:  # gaussian
        anomaly_fill = np.clip(
            np.random.normal(loc=0.5, scale=noise_strength, size=(H, W)),
            0, 1
        ).astype(np.float32)
    
    # Blur the noise a bit to reduce harsh edges
    anomaly_fill = cv2.GaussianBlur(anomaly_fill, (3, 3), 0)

    # 4. Blend the anomaly into the image where mask=1
    corrupted[mask == 1] = (
        blend_alpha * anomaly_fill[mask == 1] +
        (1 - blend_alpha) * corrupted[mask == 1]
    )

    return corrupted.astype(np.float32), mask.astype(np.float32)

def apply_short_thread_anomaly(x: torch.Tensor,
                               num_lines: int = 1,
                               line_thickness: int = 1,
                               length_range: Tuple[int, int] = (10, 30),
                               bendiness: float = 0.03,
                               blend_alpha: float = 0.95,
                               noise_type: str = 'gaussian',
                               seed: int = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Adds a short, very slightly curvy thread-like anomaly to the image.
    
    Args:
        x (torch.Tensor): Single-channel input image [1, H, W] with values in [0, 1].
        num_lines (int): Number of short thread anomalies to draw (default is 1).
        line_thickness (int): Thickness of the thread (recommended to be 1 for tiny anomalies).
        length_range (Tuple[int, int]): Range of lengths (in pixels) for the thread anomaly.
        bendiness (float): Maximum angle perturbation (in radians) per step. Lower values produce almost straight lines.
        blend_alpha (float): Blending factor; values near 1.0 replace the original region mostly with noise.
        noise_type (str): 'gaussian' or 'uniform' noise to fill the anomaly region.
        seed (int, optional): Random seed for reproducibility.
    
    Returns:
        Tuple[np.ndarray, np.ndarray]: A tuple (corrupted_image, anomaly_mask) where both are numpy arrays with shape [H, W].
    """
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)
    
    # Convert tensor to numpy array (assume [1, H, W])
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    # Initialize the corrupted image as a copy of the original and a blank binary mask.
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)
    
    for _ in range(num_lines):
        # Randomly choose the thread length from the given range.
        thread_length = random.randint(*length_range)
        # Choose a random starting point in the image.
        x_start = random.randint(0, W - 1)
        y_start = random.randint(0, H - 1)
        
        # Choose an initial angle (in radians). For subtle curves, all angles are allowed.
        angle = random.uniform(0, 2 * np.pi)
        
        points = []
        curr_x, curr_y = x_start, y_start
        points.append((int(round(curr_x)), int(round(curr_y))))
        for i in range(thread_length):
            # Update angle slightly with a random perturbation in the range [-bendiness, bendiness].
            angle += random.uniform(-bendiness, bendiness)
            # Take a unit step (you can adjust the step size if needed).
            step_x = np.cos(angle)
            step_y = np.sin(angle)
            curr_x = np.clip(curr_x + step_x, 0, W - 1)
            curr_y = np.clip(curr_y + step_y, 0, H - 1)
            points.append((int(round(curr_x)), int(round(curr_y))))
        
        # Draw the generated line on the binary mask.
        pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=line_thickness)
    
    # Create a noise patch covering the entire image.
    if noise_type == 'uniform':
        noise = np.random.uniform(0, 1, size=(H, W)).astype(np.float32)
    else:  # Use Gaussian noise with mean 0.5 and a small standard deviation.
        noise = np.clip(np.random.normal(loc=0.5, scale=0.3, size=(H, W)), 0, 1).astype(np.float32)
    
    # Apply a slight Gaussian blur to smooth the noise.
    noise = cv2.GaussianBlur(noise, (3, 3), 0)
    
    # Blend the anomaly into the original image at the mask locations.
    corrupted[mask == 1] = blend_alpha * noise[mask == 1] + (1 - blend_alpha) * corrupted[mask == 1]
    
    return corrupted.astype(np.float32), mask.astype(np.float32)


def apply_burned_bar_anomaly(x: torch.Tensor,
                             orientation: str = 'vertical',
                             bar_size_range: Tuple[float, float] = (0.25, 0.33),
                             bend_amplitude: float = 0.05,
                             burned_intensity_range: Tuple[float, float] = (0.0, 0.2),
                             speckle_noise_scale: float = 0.05,
                             transition_sigma: int = 15,
                             ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies a burned-out bar anomaly to an image.
    
    The function creates a large rectangular bar anomaly (either vertical or horizontal)
    that spans one dimension of the image and covers roughly 25%–33% of the other dimension.
    One edge of the bar is perturbed with a gentle sinusoidal bend so that the bar is not perfectly
    straight. The anomaly “burns out” the textile by replacing that area with a dark, noisy texture.
    A soft transition is applied at the anomaly’s borders to avoid an abrupt loss of the underlying textile pattern.
    
    Args:
        x (torch.Tensor): Single-channel input image [1, H, W] with values in [0, 1].
        orientation (str): 'vertical' or 'horizontal'. 
                           For vertical, the bar spans the full image height; for horizontal, the bar spans full width.
        bar_size_range (Tuple[float, float]): Fractional range (of image width or height) that the anomaly will cover.
        bend_amplitude (float): Maximum sinusoidal offset as a fraction of the bar dimension.
        burned_intensity_range (Tuple[float, float]): Range of the base brightness for the burned area (typically dark).
        speckle_noise_scale (float): Standard deviation of additive noise in the burned area for speckled gray effect.
        transition_sigma (int): Kernel size (odd number) for Gaussian blur on the binary anomaly mask to create a soft transition.
        blend_alpha (float): Overall blending factor (1.0 replaces the image completely in the anomaly area).
    
    Returns:
        Tuple[np.ndarray, np.ndarray]: (corrupted image, binary anomaly mask) with shape [H, W].
    """
    # Get original image shape
    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    # Initialize binary mask for the anomaly
    mask = np.zeros((H, W), dtype=np.uint8)

    if orientation == 'vertical':
        # Determine bar width as a fraction of image width
        bar_width = int(random.uniform(*bar_size_range) * W)
        # Random horizontal start, allowing part of the bar to be off-screen
        x_start = random.randint(-bar_width // 2, W - bar_width + bar_width // 2)
        # Generate a sinusoidally perturbed left edge for each row
        phase = random.uniform(0, 2 * np.pi)
        left_edge = np.zeros(H, dtype=np.int32)
        for y in range(H):
            offset = int(bend_amplitude * bar_width * np.sin(2 * np.pi * y / H + phase))
            left_edge[y] = x_start + offset
        # For each row, define the anomaly as extending from the perturbed left edge to left_edge + bar_width
        for y in range(H):
            x1 = left_edge[y]
            x2 = x1 + bar_width
            # Clip boundaries to image dimensions; this allows the bar to be partially off-screen
            x1_clip = max(x1, 0)
            x2_clip = min(x2, W)
            if x1_clip < x2_clip:
                mask[y, x1_clip:x2_clip] = 1

    elif orientation == 'horizontal':
        # Determine bar height as a fraction of image height
        bar_height = int(random.uniform(*bar_size_range) * H)
        # Random vertical start, allowing partial off-screen appearance
        y_start = random.randint(-bar_height // 2, H - bar_height + bar_height // 2)
        # Generate a sinusoidally perturbed top edge for each column
        phase = random.uniform(0, 2 * np.pi)
        top_edge = np.zeros(W, dtype=np.int32)
        for x_coord in range(W):
            offset = int(bend_amplitude * bar_height * np.sin(2 * np.pi * x_coord / W + phase))
            top_edge[x_coord] = y_start + offset
        # For each column, define the anomaly as extending from the perturbed top edge to top_edge + bar_height
        for x_coord in range(W):
            y1 = top_edge[x_coord]
            y2 = y1 + bar_height
            y1_clip = max(y1, 0)
            y2_clip = min(y2, H)
            if y1_clip < y2_clip:
                mask[y1_clip:y2_clip, x_coord] = 1
        # Optionally, dilate horizontally to ensure the bar is continuous
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.dilate(mask, kernel, iterations=1)
    else:
        raise ValueError("Invalid orientation. Please choose 'vertical' or 'horizontal'.")

    # Create a soft transition mask by blurring the binary anomaly mask.
    # Ensure the kernel size is odd.
    if transition_sigma % 2 == 0:
        transition_sigma += 1
    soft_mask = cv2.GaussianBlur(mask.astype(np.float32), (transition_sigma, transition_sigma), 0)
    # Normalize soft_mask to [0, 1]
    if soft_mask.max() > 0:
        soft_mask = soft_mask / soft_mask.max()

    # Generate the burned anomaly patch: mostly black with soft specks of gray.
    base_intensity = random.uniform(*burned_intensity_range)
    anomaly_patch = np.random.normal(loc=base_intensity, scale=speckle_noise_scale, size=(H, W)).astype(np.float32)
    anomaly_patch = np.clip(anomaly_patch, 0, 1)

    # Blend the anomaly patch into the original image using the soft mask.
    corrupted = img.copy()
    # Blending: areas inside the anomaly (soft_mask ~1) take from anomaly_patch, outside from original image.
    corrupted = soft_mask * anomaly_patch + (1 - soft_mask) * corrupted

    return corrupted.astype(np.float32), mask.astype(np.float32)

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

def apply_long_curvy_line_anomaly(x: torch.Tensor,
                                   num_lines: int = 3,
                                   line_thickness: int = 2,
                                   bendiness: float = 0.1,
                                   blend_alpha: float = 0.7,
                                   noise_type: str = 'gaussian'
                                   ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Draws long curvy lines that span the full width or height of the image.

    Args:
        x (torch.Tensor): Single-channel input image [1, H, W], in [0, 1]
        num_lines (int): Number of curvy lines to draw
        line_thickness (int): Thickness of the lines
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
        is_horizontal = random.random() < 0.5

        if is_horizontal:
            # Horizontal line: goes left to right
            start_y = random.randint(0, H - 1)
            x_vals = np.linspace(0, W - 1, num=W)
            y_vals = [start_y]
            angle = random.uniform(-bendiness, bendiness)
            for i in range(1, W):
                delta_y = int(np.sin(i * angle) * bendiness * H * 0.1)
                y_vals.append(np.clip(start_y + delta_y, 0, H - 1))
            points = list(zip(x_vals.astype(int), y_vals))
        else:
            # Vertical line: goes top to bottom
            start_x = random.randint(0, W - 1)
            y_vals = np.linspace(0, H - 1, num=H)
            x_vals = [start_x]
            angle = random.uniform(-bendiness, bendiness)
            for i in range(1, H):
                delta_x = int(np.sin(i * angle) * bendiness * W * 0.1)
                x_vals.append(np.clip(start_x + delta_x, 0, W - 1))
            points = list(zip(x_vals, y_vals.astype(int)))

        # Create line mask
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
    """
    import cv2
    import numpy as np
    import random

    img = x.squeeze().cpu().numpy()
    H, W = img.shape

    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    if orientation is None:
        orientation = random.choice(['vertical', 'horizontal', 'diagonal'])

    if length_fraction is None:
        length_fraction = np.random.uniform(0.1, 0.5)

    if orientation == 'vertical':
        line_length = min(int(H * length_fraction), H - 1)
        if line_length <= 0 or W - jitter - line_thickness <= jitter:
            return corrupted, mask  # skip if invalid
        start_row = np.random.randint(0, H - line_length)
        col = np.random.randint(jitter, W - jitter - line_thickness)
        noise_patch = np.random.uniform(0, 1, size=(line_length, line_thickness))
        noise_patch = cv2.GaussianBlur(noise_patch, (3, 3), 0)
        corrupted[start_row:start_row + line_length, col:col + line_thickness] = (
            blend_alpha * noise_patch +
            (1 - blend_alpha) * corrupted[start_row:start_row + line_length, col:col + line_thickness]
        )
        mask[start_row:start_row + line_length, col:col + line_thickness] = 1

    elif orientation == 'horizontal':
        line_length = min(int(W * length_fraction), W - 1)
        if line_length <= 0 or H - jitter - line_thickness <= jitter:
            return corrupted, mask
        
        row = np.random.randint(jitter, H - jitter - line_thickness)
        start_col = np.random.randint(0, W - line_length)
        noise_patch = np.random.uniform(0, 1, size=(line_thickness, line_length))
        noise_patch = cv2.GaussianBlur(noise_patch, (3, 3), 0)
        corrupted[row:row + line_thickness, start_col:start_col + line_length] = (
            blend_alpha * noise_patch +
            (1 - blend_alpha) * corrupted[row:row + line_thickness, start_col:start_col + line_length]
        )
        mask[row:row + line_thickness, start_col:start_col + line_length] = 1

    elif orientation == 'diagonal':
        max_len = min(H, W) - jitter * 2 - line_thickness
        line_length = min(int(min(H, W) * length_fraction), max_len)
        if line_length <= 0:
            return corrupted, mask
        
        start_row = np.random.randint(jitter, H - line_length - jitter)
        start_col = np.random.randint(jitter, W - line_length - jitter)
        for i in range(line_length):
            r = start_row + i
            c = start_col + i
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
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    corrupted = img.copy()
    mask = np.zeros_like(img, dtype=np.uint8)

    if orientation == 'vertical':
        if W - 2 * line_thickness <= 1:
            return corrupted, mask  # invalid size
        src_x = np.random.randint(line_thickness, W - line_thickness)
        offset_x = src_x + np.random.randint(-jitter, jitter + 1)
        offset_x = np.clip(offset_x, 0, W - line_thickness)

        patch = img[:, src_x:src_x + line_thickness].copy()
        corrupted[:, offset_x:offset_x + line_thickness] = (
            blend_alpha * patch + (1 - blend_alpha) * corrupted[:, offset_x:offset_x + line_thickness]
        )
        mask[:, offset_x:offset_x + line_thickness] = 1

    elif orientation == 'horizontal':
        if H - 2 * line_thickness <= 1:
            return corrupted, mask  # invalid size
        src_y = np.random.randint(line_thickness, H - line_thickness)
        offset_y = src_y + np.random.randint(-jitter, jitter + 1)
        offset_y = np.clip(offset_y, 0, H - line_thickness)

        patch = img[src_y:src_y + line_thickness, :].copy()
        corrupted[offset_y:offset_y + line_thickness, :] = (
            blend_alpha * patch + (1 - blend_alpha) * corrupted[offset_y:offset_y + line_thickness, :]
        )
        mask[offset_y:offset_y + line_thickness, :] = 1

    elif orientation == 'diagonal':
        diag_len = min(H, W)
        if diag_len - line_thickness <= 0:
            return corrupted, mask
        offset = np.random.randint(-jitter, jitter + 1)

        for i in range(diag_len - line_thickness):
            src_y, src_x = i, i
            dst_y = np.clip(i + offset, 0, H - line_thickness)
            dst_x = np.clip(i + offset, 0, W - line_thickness)

            if src_y + line_thickness > H or src_x + line_thickness > W:
                continue
            if dst_y + line_thickness > H or dst_x + line_thickness > W:
                continue

            patch = img[src_y:src_y + line_thickness, src_x:src_x + line_thickness].copy()
            corrupted[dst_y:dst_y + line_thickness, dst_x:dst_x + line_thickness] = (
                blend_alpha * patch + (1 - blend_alpha) * corrupted[dst_y:dst_y + line_thickness, dst_x:dst_x + line_thickness]
            )
            mask[dst_y:dst_y + line_thickness, dst_x:dst_x + line_thickness] = 1

    return corrupted.astype(np.float32), mask

def apply_thread_anomaly(x: torch.Tensor,
                            line_thickness_range: Tuple[int, int] = (1, 3),
                            wiggle_strength: float = 0.05,
                            gap_prob: float = 0.05,
                            blend_alpha_range: Tuple[float, float] = (0.8, 1.0),
                            noise_type: str = 'gaussian',
                            orientation: str = 'vertical'  # NEW!
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """
    Applies a thin, thread-like anomaly in a specified orientation (vertical, horizontal, or diagonal).

    Args:
        x (torch.Tensor): Single-channel input image [1, H, W], in [0, 1].
        line_thickness_range: Tuple[int, int], thickness range for the line.
        wiggle_strength: Float, horizontal/vertical displacement factor (relative to image size).
        gap_prob: Float, chance to skip a step (create a gap).
        blend_alpha_range: Tuple[float, float], blending range for anomaly noise.
        noise_type: 'gaussian' or 'uniform'.
        orientation: 'vertical', 'horizontal', or 'diagonal'.

    Returns:
        Tuple[np.ndarray, np.ndarray]: (corrupted image, binary anomaly mask)
    """
    img = x.squeeze().cpu().numpy()
    H, W = img.shape
    mask = np.zeros((H, W), dtype=np.uint8)
    corrupted = img.copy()

    thickness = random.randint(*line_thickness_range)
    blend_alpha = random.uniform(*blend_alpha_range)

    segments = []
    current_segment = []

    # Initialization
    if orientation == 'horizontal':
        y_curr = random.randint(H // 4, 3 * H // 4)
        max_disp = int(wiggle_strength * H)
        for x in range(W):
            if current_segment and random.random() < gap_prob:
                segments.append(current_segment)
                current_segment = []
            dy = random.randint(-max_disp, max_disp)
            y_curr = np.clip(y_curr + dy, 0, H - 1)
            current_segment.append((x, y_curr))
        if current_segment:
            segments.append(current_segment)

    elif orientation == 'diagonal':
        y_curr = 0
        x_curr = random.randint(W // 4, 3 * W // 4)
        max_disp_x = int(wiggle_strength * W)
        max_disp_y = int(wiggle_strength * H)
        for step in range(min(H, W)):
            if current_segment and random.random() < gap_prob:
                segments.append(current_segment)
                current_segment = []
            x_curr = np.clip(x_curr + random.randint(-max_disp_x, max_disp_x), 0, W - 1)
            y_curr = np.clip(y_curr + 1 + random.randint(-max_disp_y, max_disp_y), 0, H - 1)
            current_segment.append((x_curr, y_curr))
        if current_segment:
            segments.append(current_segment)

    else:  # default: vertical
        x_curr = random.randint(W // 4, 3 * W // 4)
        max_disp = int(wiggle_strength * W)
        for y in range(H):
            if current_segment and random.random() < gap_prob:
                segments.append(current_segment)
                current_segment = []
            dx = random.randint(-max_disp, max_disp)
            x_curr = np.clip(x_curr + dx, 0, W - 1)
            current_segment.append((x_curr, y))
        if current_segment:
            segments.append(current_segment)

    # Draw segments
    for seg in segments:
        if len(seg) < 2:
            continue
        pts = np.array(seg, np.int32).reshape((-1, 1, 2))
        cv2.polylines(mask, [pts], isClosed=False, color=1, thickness=thickness)

    # Generate noise
    if noise_type == 'uniform':
        noise_patch = np.random.uniform(0, 1, size=(H, W)).astype(np.float32)
    else:
        noise_patch = np.clip(np.random.normal(loc=0.5, scale=0.3, size=(H, W)), 0, 1).astype(np.float32)

    noise_patch = cv2.GaussianBlur(noise_patch, (3, 3), 0)

    corrupted[mask == 1] = blend_alpha * noise_patch[mask == 1] + (1 - blend_alpha) * corrupted[mask == 1]

    return corrupted.astype(np.float32), mask.astype(np.float32)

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
                                             num_blobs=1,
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

    successful_blobs = 0
    max_attempts = 10 * num_blobs

    for _ in range(max_attempts):
        if successful_blobs >= num_blobs:
            break

        r = random.randint(*radius_range)
        cy = random.randint(r, h - r - 1)
        cx = random.randint(r, w - r - 1)

        rr, cc = disk((cy, cx), radius=r, shape=image.shape)
        if len(rr) == 0 or len(cc) == 0:
            continue

        blob_mask = np.zeros_like(image, dtype=np.uint8)
        blob_mask[rr, cc] = 1

        patch = corrupted[cy - r:cy + r, cx - r:cx + r]
        if patch.shape != (2 * r, 2 * r):
            continue  # Safety check

        # Elastic deformation
        dx = gaussian_filter((np.random.rand(*patch.shape) * 2 - 1), sigma=4) * warp_strength
        dy = gaussian_filter((np.random.rand(*patch.shape) * 2 - 1), sigma=4) * warp_strength
        x_grid, y_grid = np.meshgrid(np.arange(patch.shape[1]), np.arange(patch.shape[0]))
        indices = (y_grid + dy, x_grid + dx)
        warped = map_coordinates(patch, indices, order=1, mode='reflect')

        if random.random() < blur_prob:
            warped = cv2.GaussianBlur(warped, (3, 3), 0)

        warped += np.random.uniform(-noise_strength, noise_strength, size=warped.shape)
        warped = np.clip(warped, 0.0, 1.0)

        mask_region = blob_mask[cy - r:cy + r, cx - r:cx + r]
        corrupted_region = corrupted[cy - r:cy + r, cx - r:cx + r]
        corrupted_region[mask_region == 1] = warped[mask_region == 1]
        corrupted[cy - r:cy + r, cx - r:cx + r] = corrupted_region

        mask[rr, cc] = 1
        successful_blobs += 1

    if successful_blobs == 0:
        print(f"[Warning] No blobs were placed after {max_attempts} attempts.")

    return corrupted.astype(np.float32), mask.astype(np.float32)