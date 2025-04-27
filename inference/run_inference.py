import argparse
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")

import cv2
import numpy as np
import matplotlib.pyplot as plt
import mlflow
import wandb
from PIL import Image

from inference.codebase.loader import load_model
from inference.codebase.infer import generate_inference_report_batch
from inference.codebase.save_helpers import save_summary_csv

def str2bool(v):
    return v.lower() in ("true", "1", "yes", "y")

def parse_args():
    parser = argparse.ArgumentParser(description="Run DRAEM inference pipeline")
    parser.add_argument("--model_path",      type=str,           required=True)
    parser.add_argument("--image_paths",     type=str,           required=True,
                        help="Comma-separated list of image paths")
    parser.add_argument("--device",          type=str,           default="cuda")
    parser.add_argument("--threshold",       type=str,           default="otsu")
    parser.add_argument("--norm_strategy",   type=str,           default="percentile")
    parser.add_argument("--normalize_input", type=str2bool,      default=False)
    parser.add_argument("--use_mlflow",      type=str2bool,      default=False)
    parser.add_argument("--use_wandb",       type=str2bool,      default=False)
    parser.add_argument("--show_visuals",    type=str2bool,      default=False)
    parser.add_argument("--experiment_name", type=str,           default="draem_inference_eval")
    
    return parser.parse_args()

def main():
    args = parse_args()

    # Print all parameters
    print("✅ Inference configuration:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    image_paths = [p.strip() for p in args.image_paths.split(",")]
    images = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in image_paths]

    model = load_model(args.model_path, args.device)

    # === Step 1: Run inference ===
    report = generate_inference_report_batch(
        images=images,
        model=model,
        device=args.device,
        normalize_input=args.normalize_input,
        threshold=args.threshold,
        norm_strategy_mask=args.norm_strategy,
    )

    # === Step 2: MLflow logging ===
    if args.use_mlflow:
        def logging_mlflow():
            mlflow.log_params({
                "model_path": args.model_path,
                "threshold": args.threshold,
                "norm_strategy": args.norm_strategy,
                "normalize_input": str(args.normalize_input).lower(),
                "num_images": len(image_paths)
            })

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

            summary_path = save_summary_csv(summaries, output_dir="outputs")
            mlflow.log_artifact(summary_path)

            vis_dir = Path("outputs/full_images")
            vis_dir.mkdir(parents=True, exist_ok=True)

            for kind, images_list in [("softmap", report["softmaps"]),
                                        ("binary", report["binary_masks"])]:
                for i, arr in enumerate(images_list):
                    arr_uint8 = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
                    cmap = "hot" if kind == "softmap" else "gray"
                    vis_path = vis_dir / f"{kind}_{i}.png"
                    plt.imsave(vis_path, arr_uint8, cmap=cmap)
                    mlflow.log_artifact(str(vis_path), artifact_path="inference_images")

        if mlflow.active_run() is None:
            with mlflow.start_run(run_name="inference_run") as run:
                logging_mlflow()
        else:
            logging_mlflow()

    # === Step 3: Weights & Biases logging ===
    if args.use_wandb:
        wandb.init(project=args.experiment_name, config=vars(args))

        for i, (soft, binary, original_path) in enumerate(zip(
            report["softmaps"], report["binary_masks"], image_paths)):

            soft_uint8 = (np.clip(soft, 0, 1) * 255).astype(np.uint8)
            binary_uint8 = (binary > 0.5).astype(np.uint8) * 255
            original_img = Image.open(original_path).convert("L")

            wandb.log({
                f"original_{i}": wandb.Image(original_img, caption=f"Original Image {i}"),
                f"softmap_{i}": wandb.Image(soft_uint8, caption=f"Softmap {i}"),
                f"binary_{i}": wandb.Image(binary_uint8, caption=f"Binary {i}")
            })

        summaries = report["summary"]
        wandb.log({
            "total_images": len(summaries),
            "total_patches": sum(s["num_patches"] for s in summaries),
            "total_anomalies": sum(s["anomalous_patches"] for s in summaries),
            "suppressed_patches": sum(s["suppressed_patches"] for s in summaries),
            "mean_anomaly_area": float(np.mean([s["avg_anomaly_area"] for s in summaries])),
            "max_dominance_ratio": float(np.max([s["max_dominance_ratio"] for s in summaries]))
        })

        summary_path = save_summary_csv(summaries, output_dir="outputs")
        artifact = wandb.Artifact(name="inference_summary", type="result")
        artifact.add_file(summary_path)
        wandb.log_artifact(artifact)

        wandb.finish()

    if args.show_visuals:
        print("🖼️ Visual preview is saved in outputs/full_images")

    print("✅ Inference complete.")

if __name__ == "__main__":
    main()
