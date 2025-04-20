import base64
import requests

# Read and encode image
with open("../data/Defect_images/0001_002_00.png", "rb") as f:
    image_bytes = f.read()

image_base64 = base64.b64encode(image_bytes).decode("utf-8")

print(f"Image size: {len(image_base64)} bytes")

payload = {
    "image_base64": image_base64,
    "threshold": "otsu",
    "norm_strategy": "minmax",
    "include_patch_results": True
}

# http://127.0.0.1:8000/predict
# https://anomaly-detection-aitex.onrender.com
res = requests.post("https://anomaly-detection-aitex.onrender.com/predict", json=payload)
print(res.status_code)
print(res.json())
