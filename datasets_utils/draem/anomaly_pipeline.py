import random
import copy
import numpy as np
import torch
import traceback

# Register all anomaly functions here
from datasets_utils.draem.anomaly_creation import (
    apply_cutpaste,
    apply_texture_patch_with_edge_and_fft as fft_patch,
    apply_blob_noise_with_texture_distortion as blob_distort,
    apply_masked_noise,
    apply_texture_line,
    apply_texture_full_line,
    apply_texture_patch,
    apply_curvy_line_anomaly, 
)

ANOMALY_FUNCTIONS = {
    "cutpaste": apply_cutpaste,
    "fft_patch": fft_patch,
    "blob_distort": blob_distort,
    "masked_noise": apply_masked_noise,
    "texture_line": apply_texture_line,
    "texture_full_line": apply_texture_full_line,
    "texture_patch": apply_texture_patch,
    "curvy_line": apply_curvy_line_anomaly,
}

class AnomalyPipeline:
    def __init__(self, config_list, max_anomalies_per_sample: int = 3):
        self.configs = config_list
        self.max_anomalies = max_anomalies_per_sample

    def __call__(self, image_tensor):
        corrupted = image_tensor.clone()
        full_mask = np.zeros_like(image_tensor.squeeze().cpu().numpy(), dtype=np.float32)
    
        # Shuffle configs and limit how many anomalies we apply per sample
        configs = random.sample(self.configs, k=min(self.max_anomalies, len(self.configs)))
    
        for config in configs:
            if random.random() > config.get("prob", 1.0):
                continue
    
            fn = ANOMALY_FUNCTIONS[config["name"]]
            params = self._sample_params(config.get("params", {}))
    
            try:
                # Convert torch.Tensor to numpy [H, W] for the function
                corrupted_np, mask_np = fn(corrupted, **params)
    
                # Convert back to tensor for next round
                corrupted = torch.from_numpy(corrupted_np).unsqueeze(0).to(image_tensor.device)
                mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(image_tensor.device)
    
                # Combine masks (max: logical OR for 0/1)
                full_mask = torch.maximum(mask_tensor, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device))[0].cpu().numpy()
    
            except Exception as e:
                print(f"[Warning] Anomaly '{config['name']}' failed with error:\n{e}")
                traceback.print_exc()
                continue
    
        return corrupted, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)

    def _sample_params(self, param_dict):
        def sample(v):
            if isinstance(v, list) and all(isinstance(i, bool) for i in v):
                return random.choice(v)
            elif isinstance(v, list) and len(v) == 2 and all(isinstance(i, int) for i in v):
                return random.randint(v[0], v[1])
            elif isinstance(v, tuple) and len(v) == 2:
                return random.uniform(v[0], v[1])
            elif isinstance(v, list) and all(isinstance(sub, (list, tuple)) for sub in v):
                return [sample(sub) for sub in v]
            elif isinstance(v, list):
                return random.choice(v)
            return v

        return {k: sample(v) for k, v in param_dict.items()}

