import random
import numpy as np
import torch
import traceback

DEBUG = False

# Register anomaly functions
from codebase.data.draem.anomaly_creation import (
    apply_cutpaste,
    apply_blob_noise_with_texture_distortion as blob_distort,
    apply_masked_noise,
    apply_texture_line,
    apply_texture_full_line,
    apply_texture_patch,
    apply_curvy_line_anomaly, 
    apply_perlin_blob_anomaly,
    apply_long_curvy_line_anomaly,
    apply_thread_anomaly,
    apply_burned_bar_anomaly,
    apply_short_thread_anomaly,
    apply_small_blob_anomaly,
    apply_short_wiggle_dark_stroke,
    apply_collapsed_dot_anomaly,
    apply_soft_brightness_patch,
    apply_line_stretch_compress_anomaly,
    apply_collapsed_region_anomaly,
    apply_fissure_anomaly
)

ANOMALY_FUNCTIONS = {
    "cutpaste": apply_cutpaste,
    "blob_distort": blob_distort,
    "masked_noise": apply_masked_noise,
    "texture_line": apply_texture_line,
    "texture_full_line": apply_texture_full_line,
    "texture_patch": apply_texture_patch,
    "curvy_line": apply_curvy_line_anomaly,
    "perlin_blob": apply_perlin_blob_anomaly,
    "curvy_full_line": apply_long_curvy_line_anomaly,
    "thread": apply_thread_anomaly,
    "burned_region": apply_burned_bar_anomaly,
    "short_thread": apply_short_thread_anomaly,
    "small_blob": apply_small_blob_anomaly,    
    "short_wiggle_dark_stroke": apply_short_wiggle_dark_stroke,
    "collapsed_dot": apply_collapsed_dot_anomaly,
    "soft_brightness_patch": apply_soft_brightness_patch,
    "pattern_dot_collapse": apply_line_stretch_compress_anomaly,
    "collapsed_region": apply_collapsed_region_anomaly,
    "fissure": apply_fissure_anomaly,
}

class AnomalyPipeline:
    def __init__(self, config_list, max_anomalies_per_sample: int = 3, sample_uniform: bool = False):

        self.configs = config_list
        self.max_anomalies = max_anomalies_per_sample
        self.coverage_buckets = {
            "tiny": [cfg for cfg in config_list if cfg.get("coverage_type") == "tiny"],
            "small": [cfg for cfg in config_list if cfg.get("coverage_type") == "small"],
            "medium": [cfg for cfg in config_list if cfg.get("coverage_type") == "medium"],
            "large": [cfg for cfg in config_list if cfg.get("coverage_type") == "large"],
        }
        self.total_anomaly_configs = sum(len(cfgs) for cfgs in self.coverage_buckets.values())
        self.sample_uniform = sample_uniform

    
    def _sample_target_coverage_uniform(self):
        """
        Test version: samples coverage uniformly between 0.005 and 0.28.
        No skew toward small or large values.
        """
        return random.uniform(0.005, 0.28)


    def _sample_target_coverage_beta(self):
        """
        More closely aligned with real test set coverage:
        - 90% of anomalies: sharp right-skewed (mostly < 5%)
        - 10% of anomalies: rare larger anomalies (5–20%)
        """
        if random.random() < 0.90:
            coverage = np.random.beta(a=2.0, b=8.0) * 0.10  # ~0–5%
        else:
            coverage = np.random.beta(a=2.0, b=3.0) * 0.28   # ~5–28%

        return max(0.005, min(coverage, 0.28))  # Clamp coverage

    def __call__(self, image_tensor, retry_depth=0, max_retries=100):
        corrupted = image_tensor.clone()
        full_mask = np.zeros_like(image_tensor.squeeze().cpu().numpy(), dtype=np.float32)

        total_pixels = full_mask.size

        if self.sample_uniform:
            target_coverage = self._sample_target_coverage_uniform()
        else:
            target_coverage = self._sample_target_coverage_beta()
        
        if target_coverage < 0.01:
            bucket = self.coverage_buckets["tiny"]
        elif target_coverage < 0.04:
            bucket = self.coverage_buckets["small"]
        elif target_coverage < 0.15:
            bucket = self.coverage_buckets["medium"]
        else:
            bucket = self.coverage_buckets["large"]

        applied_anomalies = 0
        attempts = 0
        max_attempts = 20

        if self.total_anomaly_configs <= 2:
            # Flatten all configs from the coverage buckets
            all_configs = sum(self.coverage_buckets.values(), [])
            candidate_configs = all_configs
        else:
            candidate_configs = list(bucket)

        if len(candidate_configs) == 0:
            print(f"[Warning] No anomaly configs available for coverage {target_coverage:.2%}.")
            return image_tensor, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)

        while full_mask.sum() / total_pixels < target_coverage and applied_anomalies < self.max_anomalies and attempts < max_attempts:
            config = random.choice(candidate_configs)
            attempts += 1

            if random.random() > config.get("prob", 1.0):
                continue

            fn = ANOMALY_FUNCTIONS[config["name"]]
            params = self._sample_params(config.get("params", {}))

            try:
                corrupted_np, mask_np = fn(corrupted, **params)

                # Convert to tensor
                mask_tensor = torch.from_numpy(mask_np).unsqueeze(0).to(image_tensor.device)
                current_mask = torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device).bool()
                new_mask = mask_tensor.bool()

                added_pixels = (new_mask & ~current_mask).sum().item()                

                # Skip if this new anomaly would overshoot our target
                if (full_mask.sum() + added_pixels) > target_coverage * total_pixels:
                    continue

                # Accept this anomaly
                corrupted = torch.from_numpy(corrupted_np).unsqueeze(0).to(image_tensor.device)
                full_mask = torch.maximum(
                    mask_tensor,
                    torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)
                )[0].cpu().numpy()

                applied_anomalies += 1

            except Exception as e:
                print(f"[Warning] Anomaly '{config['name']}' failed:\n{e}")
                traceback.print_exc()
                continue

        # Final coverage check
        final_coverage = full_mask.sum() / total_pixels
        if final_coverage == 0.0:
            if DEBUG:
                print(f"[Warning] Final coverage {final_coverage:.2%} < min coverage.")
            if retry_depth < max_retries:
                return self.__call__(image_tensor, retry_depth=retry_depth + 1, max_retries=max_retries)
            else:
                print(f"[Error] Max retries reached for image. Returning original image.")

        return corrupted, torch.from_numpy(full_mask).unsqueeze(0).to(image_tensor.device)

    def _sample_params(self, param_dict):
        def sample(v):
            if isinstance(v, list) and all(isinstance(i, bool) for i in v):
                return random.choice(v)
            elif isinstance(v, list) and len(v) == 2 and all(isinstance(i, int) for i in v):
                result = random.randint(v[0], v[1])
                if DEBUG:
                    print(f"Sampling int from {v} → {result}")                
                return result
            elif isinstance(v, tuple) and len(v) == 2:
                # Distinguish between float and int ranges
                if all(isinstance(i, float) for i in v):
                    result = random.uniform(v[0], v[1])
                    if DEBUG:
                        print(f"Sampling float from {v} → {result}")
                    return result
                elif all(isinstance(i, int) for i in v):
                    result = random.randint(v[0], v[1])
                    if DEBUG:
                        print(f"Sampling int from tuple {v} → {result}")
                    return result
            elif isinstance(v, list) and all(isinstance(sub, (list, tuple)) for sub in v):
                result = [sample(sub) for sub in v]
                if DEBUG:
                    print(f"Sampling list of ranges {v} → {result}")                
                return result
            elif isinstance(v, list):
                result = random.choice(v)
                if DEBUG:
                    print(f"Sampling choice from {v} → {result}")
                return result
            return v

        return {k: sample(v) for k, v in param_dict.items()}

    # def _sample_params(self, param_dict):
    #     def sample(v):
    #         if isinstance(v, list) and all(isinstance(i, bool) for i in v):
    #             return random.choice(v)
    #         elif isinstance(v, list) and len(v) == 2 and all(isinstance(i, int) for i in v):
    #             result = random.randint(v[0], v[1])
    #             if DEBUG:
    #                 print(f"Sampling int from {v} → {result}")                
    #             return result
    #         elif isinstance(v, tuple) and len(v) == 2:                
    #             result = random.uniform(v[0], v[1])
    #             if DEBUG:
    #                 print(f"Sampling float from {v} → {result}")
    #             return result
    #         elif isinstance(v, list) and all(isinstance(sub, (list, tuple)) for sub in v):
    #             result = [sample(sub) for sub in v]
    #             if DEBUG:
    #                 print(f"Sampling list of ranges {v} → {result}")                
    #             return result
    #         elif isinstance(v, list):
    #             result = random.choice(v)
    #             if DEBUG:
    #                 print(f"Sampling choice from {v} → {result}")
    #             return result
    #         return v

    #     return {k: sample(v) for k, v in param_dict.items()}

    # def _sample_params(self, param_dict):
    #     def sample(v):
    #         if isinstance(v, list) and all(isinstance(i, bool) for i in v):
    #             return random.choice(v)
    #         elif isinstance(v, list) and len(v) == 2 and all(isinstance(i, int) for i in v):
    #             return random.randint(v[0], v[1])
    #         elif isinstance(v, tuple) and len(v) == 2:
    #             return random.uniform(v[0], v[1])
    #         elif isinstance(v, list) and all(isinstance(sub, (list, tuple)) for sub in v):
    #             return [sample(sub) for sub in v]
    #         elif isinstance(v, list):
    #             return random.choice(v)
    #         return v

    #     return {k: sample(v) for k, v in param_dict.items()}
