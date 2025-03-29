import torch
import torch.nn.functional as F
from pytorch_msssim import ssim  # Ensure this package is installed

# Losses and optimizer
def vae_loss(recon_x, x, mu, logvar, kl_weight=0.0001):
    mse_loss = F.mse_loss(recon_x, x, reduction='mean')
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_loss / x.size(0)
    return mse_loss + kl_weight * kl_loss, mse_loss, kl_loss

def frequency_vae_loss(recon_x, x, mu, logvar, kl_weight=1.0):
    """
    Frequency-domain loss for a VAE.
    
    1) Compute FFT of the input x and the reconstruction recon_x.
    2) Compare their magnitudes (abs values).
    3) Add KL divergence with weight kl_weight.
    """
    # Compute 2D FFT along the spatial dimensions (H, W)
    freq_x = torch.fft.fftn(x, dim=(2, 3))
    freq_recon = torch.fft.fftn(recon_x, dim=(2, 3))

    # Magnitudes
    mag_x = freq_x.abs()
    mag_recon = freq_recon.abs()

    # Frequency MSE
    freq_loss = F.mse_loss(mag_recon, mag_x, reduction='mean')

    # KL Divergence
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    # Normalize by batch size
    kl_loss = kl_loss / x.size(0)

    total_loss = freq_loss + kl_weight * kl_loss
    return total_loss, freq_loss, kl_loss

def log_scaled_frequency_vae_loss(recon_x, x, mu, logvar, kl_weight=0.1):
    """
    Frequency-domain loss with log-magnitude scaling for a VAE.
    """
    freq_x = torch.fft.fftn(x, dim=(2, 3))
    freq_recon = torch.fft.fftn(recon_x, dim=(2, 3))

    # Log-scaled magnitudes
    log_mag_x = torch.log1p(freq_x.abs())
    log_mag_recon = torch.log1p(freq_recon.abs())

    # Frequency loss in log-magnitude domain
    freq_loss = F.mse_loss(log_mag_recon, log_mag_x, reduction='mean')

    # KL Divergence (same as before)
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_loss = kl_loss / x.size(0)

    total_loss = freq_loss + kl_weight * kl_loss
    return total_loss, freq_loss, kl_loss

def log_scaled_hybrid_vae_loss(recon_x, x, mu, logvar, kl_weight=1.0, alpha=0.5):
    # Frequency domain
    freq_x = torch.fft.fftn(x, dim=(2, 3))
    freq_recon = torch.fft.fftn(recon_x, dim=(2, 3))
    mag_x = torch.log1p(freq_x.abs())
    mag_recon = torch.log1p(freq_recon.abs())
    freq_loss = F.mse_loss(mag_recon, mag_x, reduction='mean')

    # Spatial domain
    mse_loss = F.mse_loss(recon_x, x, reduction='mean')

    # KL
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

    total = alpha * freq_loss + (1 - alpha) * mse_loss + kl_weight * kl_loss
    return total, freq_loss, mse_loss, kl_loss

def hybrid_vae_loss(recon_x, x, mu, logvar, kl_weight=1.0, alpha=0.5):
    # Frequency domain (simple FFT magnitude without log-scaling)
    freq_x = torch.fft.fftn(x, dim=(2, 3))
    freq_recon = torch.fft.fftn(recon_x, dim=(2, 3))
    mag_x = freq_x.abs()
    mag_recon = freq_recon.abs()
    freq_loss = F.mse_loss(mag_recon, mag_x, reduction='mean')

    # Spatial domain (pixel-wise loss)
    mse_loss = F.mse_loss(recon_x, x, reduction='mean')

    # KL divergence loss
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

    # Combined hybrid loss
    total = alpha * freq_loss + (1 - alpha) * mse_loss + kl_weight * kl_loss
    return total, freq_loss, mse_loss, kl_loss


def hybrid_spatial_vae_loss(recon_x, x, mu, logvar, kl_weight=1.0, alpha=0.5, beta=0.5):
    """
    Hybrid VAE loss combining:
      - Frequency domain loss (MSE on FFT magnitudes)
      - Spatial domain loss (weighted combination of MSE and SSIM)
      - KL divergence loss

    Args:
        recon_x (Tensor): Reconstructed image
        x (Tensor): Original image
        mu (Tensor): Mean from the encoder
        logvar (Tensor): Log variance from the encoder
        kl_weight (float): Weight for the KL divergence term
        alpha (float): Weight for the frequency loss vs spatial loss (0 to 1)
        beta (float): Weight for MSE vs SSIM in the spatial loss (0 to 1)

    Returns:
        total (Tensor): Combined loss
        freq_loss (Tensor): Frequency domain loss
        spatial_loss (Tensor): Spatial loss (combined MSE and SSIM)
        kl_loss (Tensor): KL divergence loss
    """
    # Frequency domain (FFT-based) loss:
    freq_x = torch.fft.fftn(x, dim=(2, 3))
    freq_recon = torch.fft.fftn(recon_x, dim=(2, 3))
    mag_x = freq_x.abs()
    mag_recon = freq_recon.abs()
    freq_loss = F.mse_loss(mag_recon, mag_x, reduction='mean')

    # Spatial domain losses:
    mse_loss = F.mse_loss(recon_x, x, reduction='mean')
    # SSIM returns a value between 0 and 1, where 1 means perfect similarity.
    # We convert it into a loss term.
    ssim_loss = 1 - ssim(recon_x, x, data_range=x.max() - x.min(), size_average=True)
    # Combine MSE and SSIM using beta. Adjust beta to favor one over the other.
    spatial_loss = beta * mse_loss + (1 - beta) * ssim_loss

    # KL divergence loss:
    kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)

    # Combined hybrid loss:
    total = alpha * freq_loss + (1 - alpha) * spatial_loss + kl_weight * kl_loss
    return total, freq_loss, spatial_loss, kl_loss

