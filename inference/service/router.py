import traceback
from typing import List
from fastapi import APIRouter, HTTPException
from inference.service.models import BatchedInferenceResponse, InferenceRequest, InferenceResponse, PatchResult
from inference.service.utils import decode_base64_image, encode_np_image_to_base64
from inference.service.app_state import state
from inference.codebase.infer import generate_inference_report_batch

router = APIRouter()

@router.post("/", response_model=InferenceResponse)
def predict(request: InferenceRequest):
    try:
        if state.model is None:
            raise RuntimeError("Model not loaded yet!")
        
        image_np = decode_base64_image(request.image_base64)

        report = generate_inference_report_batch(
            images=[image_np],
            model=state.model,         
            device="cpu",
            normalize_input=False,
            threshold=request.threshold,
            norm_strategy_mask=request.norm_strategy,
        )

        summary = report["summary"][0]
        softmap = report["softmaps"][0]
        binary = report["binary_masks"][0]

        anomaly_detected = summary["anomalous_patches"] > 0

        patch_results = []
        if request.include_patch_results:
            for idx, reason in enumerate(report["suppression_logs"][0]):
                patch = report["softmaps"][0][:, idx * 256:(idx + 1) * 256]
                patch_results.append(PatchResult(
                    index=idx,
                    anomaly_detected="none" in reason,
                    anomaly_score=float(patch.max()),
                    anomaly_area=float((patch > 0.5).sum()),
                    dominance_ratio=0.0,
                    was_suppressed="none" not in reason,
                    suppression_reason=reason
                ))

        return InferenceResponse(
            anomaly_detected=anomaly_detected,
            summary=summary,
            stitched_outputs={
                "softmap_base64": encode_np_image_to_base64(softmap, cmap="hot"),
                "binary_mask_base64": encode_np_image_to_base64(binary, cmap="gray")
            },
            patch_results=patch_results if request.include_patch_results else None
        )
    except Exception as e:
        tb = traceback.format_exc()
        print("💥 Exception in /predict:\n", tb)  # logs in terminal
        raise HTTPException(status_code=500, detail=tb)  # returned to client

@router.post("/batch", response_model=BatchedInferenceResponse)
def batched_predict(requests: List[InferenceRequest]):
    try:
        if state.model is None:
            raise RuntimeError("Model not loaded yet!")

        images = []
        thresholds = []
        norm_strategies = []
        include_patch_flags = []

        # Decode and collect all images + options
        for req in requests:
            images.append(decode_base64_image(req.image_base64))
            thresholds.append(req.threshold)
            norm_strategies.append(req.norm_strategy)
            include_patch_flags.append(req.include_patch_results)

        # You’ll need to enforce that threshold and strategy are consistent,
        # or adapt generate_inference_report_batch to allow per-image options
        # For now, assume they’re all the same:
        threshold = thresholds[0]
        norm_strategy = norm_strategies[0]

        report = generate_inference_report_batch(
            images=images,
            model=state.model,
            device="cpu",
            normalize_input=False,
            threshold=threshold,
            norm_strategy_mask=norm_strategy,
        )

        responses = []
        for i in range(len(images)):
            summary = report["summary"][i]
            softmap = report["softmaps"][i]
            binary = report["binary_masks"][i]

            anomaly_detected = summary["anomalous_patches"] > 0
            patch_results = []

            if include_patch_flags[i]:
                for idx, reason in enumerate(report["suppression_logs"][i]):
                    patch = softmap[:, idx * 256:(idx + 1) * 256]
                    patch_results.append(PatchResult(
                        index=idx,
                        anomaly_detected="none" in reason,
                        anomaly_score=float(patch.max()),
                        anomaly_area=float((patch > 0.5).sum()),
                        dominance_ratio=0.0,
                        was_suppressed="none" not in reason,
                        suppression_reason=reason
                    ))

            responses.append(InferenceResponse(
                anomaly_detected=anomaly_detected,
                summary=summary,
                stitched_outputs={
                    "softmap_base64": encode_np_image_to_base64(softmap, cmap="hot"),
                    "binary_mask_base64": encode_np_image_to_base64(binary, cmap="gray")
                },
                patch_results=patch_results if include_patch_flags[i] else None
            ))

        return BatchedInferenceResponse(
            total_images=len(responses),
            batch=responses
        )

    except Exception as e:
        tb = traceback.format_exc()
        print("💥 Exception in /batch:\n", tb)
        raise HTTPException(status_code=500, detail=tb)