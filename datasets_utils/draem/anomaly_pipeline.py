import random
import copy
import numpy as np
import torch
import traceback

DEBUG = False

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
    apply_perlin_blob_anomaly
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
    "perlin_blob": apply_perlin_blob_anomaly
}

class AnomalyPipeline:
    def __init__(self, config_list, max_anomalies_per_sample: int = 3, min_area_coverage = 0.12, max_area_coverage: float = 0.15):
        self.configs = config_list
        self.max_anomalies = max_anomalies_per_sample
        self.max_area_coverage = max_area_coverage
        self.min_area_coverage = min_area_coverage

    def __call__(self, image_tensor, retry_depth=0, max_retries=20):
        corrupted = image_tensor.clone()
        full_mask = np.zeros_like(image_tensor.squeeze().cpu().numpy(), dtype=np.float32)

        total_pixels = full_mask.size
        min_coverage = self.min_area_coverage
        max_coverage = self.max_area_coverage
        max_attempts = 20
        applied_anomalies = 0
        attempts = 0

        candidate_configs = list(self.configs)

        while full_mask.sum() / total_pixels < min_coverage and applied_anomalies < self.max_anomalies and attempts < max_attempts:
            config = random.choice(candidate_configs)
            attempts += 1

            if random.random() > config.get("prob", 1.0):
                continue

            fn = ANOMALY_FUNCTIONS[config["name"]]
            params = self._sample_params(config.get("params", {}))

            try:
                corrupted_np, mask_np = fn(corrupted, **params)

                # Convert to tensor for logic
                mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(image_tensor.device)
                proposed_bool = torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device).bool()
                new_mask_bool = mask_tensor.bool()

                added_pixels = (new_mask_bool & ~proposed_bool).sum().item()
                new_coverage = added_pixels / total_pixels

                if new_coverage < 0.005:
                    if DEBUG:
                        print(f"[Skip] '{config['name']}' too small: {new_coverage:.2%}")
                    
                    continue

                if (full_mask.sum() + added_pixels) > max_coverage * total_pixels:
                    if DEBUG:
                        print(f"[Skip] '{config['name']}' would exceed max coverage")
                    continue

                # Accept anomaly
                corrupted = torch.from_numpy(corrupted_np).unsqueeze(0).to(image_tensor.device)
                full_mask = torch.maximum(mask_tensor, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device))[0].cpu().numpy()
                applied_anomalies += 1

            except Exception as e:
                print(f"[Warning] Anomaly '{config['name']}' failed:\n{e}")
                traceback.print_exc()
                continue

        # Check final coverage
        final_coverage = full_mask.sum() / total_pixels
        if final_coverage < min_coverage:
            if DEBUG:
                print(f"[Warning] Final coverage {final_coverage:.2%} < min_coverage {min_coverage:.2%}.")
            
            if retry_depth < max_retries:
                return self.__call__(image_tensor, retry_depth=retry_depth + 1, max_retries=max_retries)
            else:
                if DEBUG:
                    print(f"[Abort] Could not meet min_coverage after {max_retries} retries.")
                
        return corrupted, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)


    # def __call__(self, image_tensor):
    #     corrupted = image_tensor.clone()
    #     full_mask = np.zeros_like(image_tensor.squeeze().cpu().numpy(), dtype=np.float32)
    
    #     total_pixels = full_mask.size
    #     min_coverage = self.min_area_coverage  
    #     max_coverage = self.max_area_coverage
    #     applied_anomalies = 0
    #     attempts = 0
    #     max_attempts = 20  # don't get stuck in infinite loop
    
    #     # Shuffle once, but allow retrying from full pool
    #     candidate_configs = list(self.configs)
    
    #     while full_mask.sum() / total_pixels < min_coverage and applied_anomalies < self.max_anomalies and attempts < max_attempts:
    #         config = random.choice(candidate_configs)
    #         attempts += 1
    
    #         if random.random() > config.get("prob", 1.0):
    #             continue
    
    #         fn = ANOMALY_FUNCTIONS[config["name"]]
    #         params = self._sample_params(config.get("params", {}))
    
    #         try:
    #             corrupted_np, mask_np = fn(corrupted, **params)
    
    #             mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(image_tensor.device)
    #             proposed_bool = torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device).bool()
    #             new_mask_bool = mask_tensor.bool()
    
    #             added_pixels = (new_mask_bool & ~proposed_bool).sum().item()
    #             new_coverage = added_pixels / total_pixels
    
    #             if new_coverage < 0.005:
    #                 if DEBUG:
    #                     print(f"[Skip] '{config['name']}' too small: {new_coverage:.2%}")
    #                 continue
    
    #             if (full_mask.sum() + added_pixels) > max_coverage * total_pixels:
    #                 if DEBUG:
    #                     print(f"[Skip] '{config['name']}' would exceed max coverage")
    #                 continue
    
    #             # Accept anomaly
    #             corrupted = torch.from_numpy(corrupted_np).unsqueeze(0).to(image_tensor.device)
    #             full_mask = torch.maximum(mask_tensor, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device))[0].cpu().numpy()
    #             applied_anomalies += 1
    
    #         except Exception as e:
    #             print(f"[Warning] Anomaly '{config['name']}' failed with error:\n{e}")
    #             traceback.print_exc()
    #             continue
    
    #     return corrupted, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)

    # def __call__(self, image_tensor):
    #     corrupted = image_tensor.clone()
    #     full_mask = np.zeros_like(image_tensor.squeeze().cpu().numpy(), dtype=np.float32)
    # 
    #     total_pixels = full_mask.size
    #     coverage_threshold = int(total_pixels * 0.15)  # Max 15% coverage
    #     applied_anomalies = 0
    # 
    #     # Shuffle and limit how many anomalies we try
    #     configs = random.sample(self.configs, k=min(self.max_anomalies, len(self.configs)))
    # 
    #     for config in configs:
    #         if random.random() > config.get("prob", 1.0):
    #             continue  # skip based on probability
    # 
    #         fn = ANOMALY_FUNCTIONS[config["name"]]
    #         params = self._sample_params(config.get("params", {}))
    # 
    #         try:
    #             corrupted_np, mask_np = fn(corrupted, **params)
    # 
    #             mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(image_tensor.device)
    #             proposed_bool = torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device).bool()
    #             new_mask_bool = mask_tensor.bool()
    # 
    #             added_pixels = (new_mask_bool & ~proposed_bool).sum().item()
    # 
    #             if (full_mask.sum() + added_pixels) > coverage_threshold:
    #                 if DEBUG:
    #                     print(f"[Anomaly skipped] '{config['name']}' would exceed coverage limit")
    #                 continue
    # 
    #             # Apply anomaly
    #             corrupted = torch.from_numpy(corrupted_np).unsqueeze(0).to(image_tensor.device)
    #             full_mask = torch.maximum(mask_tensor, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device))[0].cpu().numpy()
    #             applied_anomalies += 1
    # 
    #         except Exception as e:
    #             print(f"[Warning] Anomaly '{config['name']}' failed with error:\n{e}")
    #             traceback.print_exc()
    #             continue
    # 
    #     # 🔁 If nothing applied, force one
    #     if applied_anomalies == 0:
    #         if DEBUG:
    #             print("[Fallback] No anomalies applied — forcing one anomaly.")
    #         for config in self.configs:
    #             fn = ANOMALY_FUNCTIONS[config["name"]]
    #             params = self._sample_params(config.get("params", {}))
    #             try:
    #                 corrupted_np, mask_np = fn(corrupted, **params)
    #                 corrupted = torch.from_numpy(corrupted_np).unsqueeze(0).to(image_tensor.device)
    #                 full_mask = torch.from_numpy(mask_np).unsqueeze(0).to(image_tensor.device)[0].cpu().numpy()
    #                 break
    #             except Exception as e:
    #                 print(f"[Force-fail] Anomaly '{config['name']}' failed:\n{e}")
    #                 continue
    # 
    #     return corrupted, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)

    # def __call__(self, image_tensor):
    #     corrupted = image_tensor.clone()
    #     full_mask = np.zeros_like(image_tensor.squeeze().cpu().numpy(), dtype=np.float32)
    # 
    #     total_pixels = full_mask.size
    #     coverage_threshold = int(total_pixels * self.max_area_coverage)  # Allow up to 15% anomaly coverage
    # 
    #     # Shuffle configs and limit how many anomalies we apply per sample
    #     configs = random.sample(self.configs, k=min(self.max_anomalies, len(self.configs)))
    # 
    #     for config in configs:
    #         if random.random() > config.get("prob", 1.0):
    #             continue
    # 
    #         fn = ANOMALY_FUNCTIONS[config["name"]]
    #         params = self._sample_params(config.get("params", {}))
    # 
    #         try:
    #             # Convert torch.Tensor to numpy [H, W] for the function
    #             corrupted_np, mask_np = fn(corrupted, **params)
    # 
    #             # Convert new mask to tensor
    #             mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(image_tensor.device)
    # 
    #             # Prepare boolean versions for coverage check
    #             proposed_mask_bool = torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device).bool()
    #             new_mask_bool = mask_tensor.bool()
    # 
    #             # Only count newly added pixels
    #             added_pixels = (new_mask_bool & ~proposed_mask_bool).sum().item()
    # 
    #             if (full_mask.sum() + added_pixels) > coverage_threshold:
    #                 print(f"[Anomaly skipped] '{config['name']}' would exceed coverage threshold")
    #                 continue  # Skip this anomaly
    # 
    #             # Update corrupted image and full mask
    #             corrupted = torch.from_numpy(corrupted_np).unsqueeze(0).to(image_tensor.device)
    #             full_mask = torch.maximum(mask_tensor, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device))[0].cpu().numpy()
    # 
    #         except Exception as e:
    #             print(f"[Warning] Anomaly '{config['name']}' failed with error:\n{e}")
    #             traceback.print_exc()
    #             continue
    # 
    #     return corrupted, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)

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

