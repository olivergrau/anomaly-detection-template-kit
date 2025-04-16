from pydantic import BaseModel
from typing import Optional, List

class InferenceRequest(BaseModel):
    image_base64: str
    threshold: Optional[str] = "otsu"
    norm_strategy: Optional[str] = "percentile"
    include_patch_results: Optional[bool] = False

class PatchResult(BaseModel):
    index: int
    anomaly_detected: bool
    anomaly_score: float
    anomaly_area: float
    dominance_ratio: float
    was_suppressed: bool
    suppression_reason: str

class InferenceResponse(BaseModel):
    anomaly_detected: bool
    summary: dict
    stitched_outputs: dict
    patch_results: Optional[List[PatchResult]] = None

class BatchedInferenceResponse(BaseModel):
    total_images: int
    batch: List[InferenceResponse]

