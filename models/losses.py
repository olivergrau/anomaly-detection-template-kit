import torch
import torch.nn.functional as F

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

import torch
import torch.nn.functional as F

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
