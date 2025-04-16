# loader.py
import torch
from inference.codebase.model import DRAEM 

def load_model(checkpoint_path: str, device: str = 'cuda') -> torch.nn.Module:
    """
    Loads the DRAEM model with trained weights from the checkpoint.
    """
    
    # 🧠 Instantiate model with the same feature settings used during training
    model = DRAEM(
        recon_channels=(1, 1), # grayscale: one input, one output channel
        segm_input_channels=131 , # channel 1: corrupted input, channel 2, reconstruction: channel 3: residual (absolute difference) + 128 (deep recon features)
        segm_features=[32, 64, 128]
    ).to(device)

    # 📥 Load weights
    def load_model_checkpoint(model, path, device='cpu'):
        checkpoint = torch.load(path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])        
        print(f"✅ Loaded model from {path}, epoch {checkpoint['epoch']}")
        
        return checkpoint['epoch'], checkpoint['recon_loss'], checkpoint['seg_loss']

    # 🚀 Load it
    load_model_checkpoint(model, checkpoint_path, device)

    model.eval()

    return model.to(device)
