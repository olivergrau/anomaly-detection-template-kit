# run_inference.py
import matplotlib
matplotlib.use("Agg")  # Use a non-GUI backend for rendering

from pathlib import Path
import matplotlib.pyplot as plt
import os
import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf
import mlflow
import wandb
from PIL import Image

from codebase.infer import generate_inference_report_batch
from codebase.save_helpers import save_summary_csv, save_stitched_outputs

@hydra.main(config_path="conf", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    
    # Print config for debug
    print("Running inference with config:")
    print(OmegaConf.to_yaml(cfg))

    p = cfg.params

    def logging_mlflow():
        """
        Function to log the results to MLflow.
        Includes parameters, summary metrics, artifacts, and visual preview images.
        """
        # Log config as params
        mlflow.log_params({
            "model_path": p.model_path,
            "threshold": p.threshold,
            "norm_strategy": p.norm_strategy,
            "normalize_input": p.normalize_input,
            "num_images": len(p.image_paths)
        })

        # Aggregate summary metrics across all images
        summaries = report["summary"]

        total_images = len(summaries)
        total_patches = sum(s["num_patches"] for s in summaries)
        total_anomalies = sum(s["anomalous_patches"] for s in summaries)
        total_suppressed = sum(s["suppressed_patches"] for s in summaries)
        avg_area = np.mean([s["avg_anomaly_area"] for s in summaries])
        max_dom = np.max([s["max_dominance_ratio"] for s in summaries])

        mlflow.log_metric("total_images", total_images)
        mlflow.log_metric("total_patches", total_patches)
        mlflow.log_metric("total_anomalies", total_anomalies)
        mlflow.log_metric("suppressed_patches", total_suppressed)
        mlflow.log_metric("mean_anomaly_area", float(avg_area))
        mlflow.log_metric("max_dominance_ratio", float(max_dom))

        # Save and log summary CSV
        summary_path = save_summary_csv(summaries, output_dir="outputs")
        mlflow.log_artifact(summary_path)

        # Save and log stitched outputs (softmaps + binary masks)
        #softmap_paths, binary_paths = save_stitched_outputs(
        #    report, output_dir="outputs")

        #for path in softmap_paths + binary_paths:
        #    mlflow.log_artifact(path)

        # Log inline visualization images
        vis_dir = Path("outputs/full_images")
        vis_dir.mkdir(parents=True, exist_ok=True)

        for kind, images in [("softmap", report["softmaps"]),
                            ("binary", report["binary_masks"])]:
            for i, arr in enumerate(images):
                # Convert float [0,1] to uint8 [0,255]
                arr_uint8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                cmap = "hot" if kind == "softmap" else "gray"

                vis_path = vis_dir / f"{kind}_{i}.png"
                plt.imsave(vis_path, arr_uint8, cmap=cmap)

                mlflow.log_artifact(str(vis_path), artifact_path="inference_images")

    # === Step 1: Run inference ===
    report = generate_inference_report_batch(
        image_paths=p.image_paths,
        model_path=p.model_path,
        device=p.device,
        normalize_input=p.normalize_input,
        threshold=p.threshold,
        norm_strategy=p.norm_strategy,
    )

    # === Step 2: MLflow logging ===
    if p.use_mlflow:
        if mlflow.active_run() is None:
            with mlflow.start_run(run_name="inference_run") as run:
                logging_mlflow()
        else:
            logging_mlflow()

    
    # === Step 3: Weights & Biases logging ===
    if p.use_wandb:
        wandb.init(project=p.experiment_name, config=OmegaConf.to_container(cfg))

        for i, (soft, binary, original_path) in enumerate(zip(
            report["softmaps"], report["binary_masks"], p.image_paths)):

            # Convert to displayable format (uint8)
            soft_uint8 = (np.clip(soft, 0, 1) * 255).astype(np.uint8)
            binary_uint8 = (binary > 0.5).astype(np.uint8) * 255

            original_img = Image.open(original_path).convert("L")

            wandb.log({
                f"original_{i}": wandb.Image(original_img, caption=f"Original Image {i}"),
                f"softmap_{i}": wandb.Image(soft_uint8, caption=f"Softmap {i}"),
                f"binary_{i}": wandb.Image(binary_uint8, caption=f"Binary {i}")
            })

        # Log metrics (same as MLflow)
        summaries = report["summary"]
        wandb.log({
            "total_images": len(summaries),
            "total_patches": sum(s["num_patches"] for s in summaries),
            "total_anomalies": sum(s["anomalous_patches"] for s in summaries),
            "suppressed_patches": sum(s["suppressed_patches"] for s in summaries),
            "mean_anomaly_area": float(np.mean([s["avg_anomaly_area"] for s in summaries])),
            "max_dominance_ratio": float(np.max([s["max_dominance_ratio"] for s in summaries]))
        })

        # Save summary CSV as W&B artifact
        summary_path = save_summary_csv(summaries, output_dir="outputs")
        artifact = wandb.Artifact(name="inference_summary", type="result")
        artifact.add_file(summary_path)
        wandb.log_artifact(artifact)

        wandb.finish()

if __name__ == "__main__":
    main()