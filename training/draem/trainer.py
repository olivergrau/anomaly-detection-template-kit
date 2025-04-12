import os
import torch
from tqdm.notebook import tqdm
from pathlib import Path
import matplotlib.pyplot as plt
import os
import numpy as np
from torch.utils.tensorboard import SummaryWriter
import torch.nn.functional as F
from datetime import datetime
from utils.early_stopping import EarlyStopping

def visualize_training_step(x_corr, x_orig, x_recon, mask_pred, mask_gt, epoch, batch_idx):
    idx = 0  # Show first image in the batch
    _, axs = plt.subplots(1, 6, figsize=(20, 4))  # 🔼 Now 6 plots
    to_np = lambda x: x.detach().cpu().squeeze().numpy()

    axs[0].imshow(to_np(x_orig[idx]), cmap='gray')
    axs[0].set_title("Original")

    axs[1].imshow(to_np(x_corr[idx]), cmap='gray')
    axs[1].set_title("Corrupted")

    axs[2].imshow(to_np(x_recon[idx]), cmap='gray')
    axs[2].set_title("Reconstruction")

    axs[3].imshow(to_np(mask_pred[idx]), cmap='Reds')
    axs[3].set_title("Predicted Mask")

    axs[4].imshow(to_np(mask_gt[idx]), cmap='Reds')
    axs[4].set_title("GT Mask")

    diff_map = torch.abs(x_corr[idx] - x_recon[idx])
    axs[5].imshow(to_np(diff_map), cmap='hot')
    axs[5].set_title("Diff |corr - recon|")

    for ax in axs:
        ax.axis('off')

    plt.suptitle(f"Epoch {epoch} — Batch {batch_idx}")
    plt.tight_layout()
    plt.show()

def train_one_epoch(model, dataloader, optimizer,
                    loss_reconstruction, loss_segmentation,
                    device, epoch=0, log_every=50, visualise_batch_every=50,
                    label_smoothing: float = 0.0,
                    clean_sample_ratio: float = 0.2,
                    writer=None):

    model.train()
    total_recon_loss = 0.0
    total_seg_loss = 0.0

    loop = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch}")
    for batch_idx, batch in loop:
        x_orig = batch[0].to(device)   # original normal image
        x_corr = batch[1].to(device)   # corrupted image
        mask_gt = batch[2].to(device)  # synthetic anomaly mask

        # 🔁 Occasionally replace with clean (unmodified) sample
        if np.random.rand() < clean_sample_ratio:
            x_corr = x_orig.clone()                         # no corruption
            mask_gt = torch.zeros_like(mask_gt)             # no anomaly

        # Optional label smoothing
        if label_smoothing > 0.0:
            mask_gt = mask_gt * (1 - label_smoothing) + 0.5 * label_smoothing

        optimizer.zero_grad()
        x_recon, mask_pred = model(x_corr)

        recon_loss, mse_part, ssim_part, freq_loss = loss_reconstruction(x_recon, x_orig)        
        seg_loss, seg_bce, seg_focal = loss_segmentation(mask_pred, mask_gt)

        if writer is not None and batch_idx % log_every == 0:            
            step = epoch * len(dataloader) + batch_idx
            
            writer.add_scalar("train/recon_combined_loss", recon_loss.item(), step)
            writer.add_scalar("train/recon_mse_loss", mse_part.item(), step)
            writer.add_scalar("train/recon_ssim_loss", ssim_part.item(), step)
            writer.add_scalar("train/recon_freq_loss", freq_loss.item(), step)
            
            writer.add_scalar("train/seg_combined_loss", seg_loss.item(), step)
            writer.add_scalar("train/seg_bce_loss", seg_bce.item(), step)
            writer.add_scalar("train/seg_focal_loss", seg_focal.item(), step)            

        total_loss = recon_loss + seg_loss

        total_loss.backward()
        optimizer.step()

        total_recon_loss += recon_loss.item()
        total_seg_loss += seg_loss.item()

        loop.set_postfix({
            "recon_loss": f"{recon_loss.item():.4f}",
            "seg_loss": f"{seg_loss.item():.4f}"
        })

        if visualise_batch_every is not None and batch_idx % visualise_batch_every == 0:
            with torch.no_grad():
                visualize_training_step(x_corr, x_orig, x_recon, mask_pred, mask_gt, epoch, batch_idx)

    avg_recon = total_recon_loss / len(dataloader)
    avg_seg = total_seg_loss / len(dataloader)

    return avg_recon, avg_seg


def validate_one_epoch(model, dataloader, loss_reconstruction, loss_segmentation, device, epoch=None, writer=None):
    model.eval()
    total_recon_loss = 0.0
    total_seg_loss = 0.0

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            x_orig = batch[0].to(device)
            x_corr = batch[1].to(device)
            mask_gt = batch[2].to(device)

            x_recon, mask_pred = model(x_corr)

            recon_loss, _, _, _ = loss_reconstruction(x_recon, x_orig)
            seg_loss, _, _ = loss_segmentation(mask_pred, mask_gt)

            total_recon_loss += recon_loss.item()
            total_seg_loss += seg_loss.item()

            # 🖼️ Save sample predictions from the first batch only
            if batch_idx == 0 and epoch is not None:
                save_validation_visuals(x_orig, x_corr, x_recon, mask_pred, mask_gt, epoch)

    avg_recon = total_recon_loss / len(dataloader)
    avg_seg = total_seg_loss / len(dataloader)

    if writer is not None and epoch is not None:
        writer.add_scalar("val/reconstruction_loss", avg_recon, epoch)
        writer.add_scalar("val/segmentation_loss", avg_seg, epoch)

    return avg_recon, avg_seg

def save_validation_visuals(x_orig, x_corr, x_recon, mask_pred, mask_gt, epoch, out_dir="val_preds", max_samples=5):
    os.makedirs(out_dir, exist_ok=True)
    to_np = lambda x: x.detach().cpu().squeeze().numpy()

    for idx in range(min(max_samples, x_orig.size(0))):
        fig, axs = plt.subplots(1, 6, figsize=(20, 4))
        axs[0].imshow(to_np(x_orig[idx]), cmap='gray'); axs[0].set_title("Original")
        axs[1].imshow(to_np(x_corr[idx]), cmap='gray'); axs[1].set_title("Corrupted")
        axs[2].imshow(to_np(x_recon[idx]), cmap='gray'); axs[2].set_title("Reconstruction")
        axs[3].imshow(to_np(mask_pred[idx]), cmap='Reds'); axs[3].set_title("Predicted Mask")
        axs[4].imshow(to_np(mask_gt[idx]), cmap='Reds'); axs[4].set_title("GT Mask")
        diff_map = torch.abs(x_corr[idx] - x_recon[idx])
        axs[5].imshow(to_np(diff_map), cmap='hot'); axs[5].set_title("Diff |corr - recon|")

        for ax in axs:
            ax.axis('off')

        fig.suptitle(f"Validation Sample {idx} — Epoch {epoch}")
        plt.tight_layout()
        fig.savefig(f"{out_dir}/val_epoch{epoch:02d}_sample{idx}.png")
        plt.close(fig)

def save_checkpoint(model, optimizer, epoch, recon_loss, seg_loss, path):
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'recon_loss': recon_loss,
        'seg_loss': seg_loss
    }, path)

def load_model_checkpoint(model, optimizer, path, device='cpu'):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"✅ Loaded model from {path}, epoch {checkpoint['epoch']}")
    
    return checkpoint['epoch'], checkpoint['recon_loss'], checkpoint['seg_loss']


def train_model(model, train_loader, val_loader,
                loss_reconstruction, loss_segmentation,
                optimizer, device,
                num_epochs=20,
                log_every=100,
                visualise_batch_every=50,
                writer=None,
                checkpoint_path=None):

    best_val_loss = float('inf')
    early_stopper = EarlyStopping(
        patience=10,
        min_delta=0.001,
        monitor="val_seg + val_recon",
        mode="min",
        verbose=True
    )
    
    for epoch in range(1, num_epochs + 1):
        print(f"🌱 Starting Epoch {epoch}")
        train_recon, train_seg = train_one_epoch(
            model, train_loader, optimizer,
            loss_reconstruction, loss_segmentation,
            device, epoch, log_every, 
            visualise_batch_every=visualise_batch_every, 
            label_smoothing=0.1, 
            clean_sample_ratio=0.2, # the model can also learn how a clean image looks like
            writer=writer
        )

        val_recon, val_seg = validate_one_epoch(
            model, val_loader,
            loss_reconstruction, loss_segmentation,
            device,
            epoch=epoch,  # Pass this so visuals get saved
            writer=writer
        )

        print(f"✅ Epoch {epoch} done")
        print(f"Train  - Recon: {train_recon:.4f} | Seg: {train_seg:.4f}")
        print(f"Val    - Recon: {val_recon:.4f} | Seg: {val_seg:.4f}")

        # 🔐 Save last checkpoint
        save_checkpoint(model, optimizer, epoch, val_recon, val_seg,
                        checkpoint_path / f"draem_last.pth")

        combined_loss = val_recon + val_seg
        
        # 💎 Save best checkpoint
        if combined_loss < best_val_loss:
            best_val_loss = val_seg + val_recon
            save_checkpoint(model, optimizer, epoch, val_recon, val_seg,
                            checkpoint_path / f"draem_best.pth")
            print("💾 Best model updated!")

        # ⏹️ Check early stopping (you can change to `val_recon` or `val_seg`)
        early_stopper.check(combined_loss)

        if early_stopper.should_stop:
            print("🚪 Stopping training early.")
            break
