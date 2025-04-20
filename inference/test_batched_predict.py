import base64
import requests
import json

# List of image paths to test with
image_paths = [
    "../data/Defect_images/0004_002_01.png",
    "../data/Defect_images/0080_036_01.png",
]

# Convert each image to base64 and build request objects
requests_batch = []

for path in image_paths:
    try:
        with open(path, "rb") as f:
            image_bytes = f.read()
        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    except Exception as e:
        print(f"❌ Could not read image at {path}: {e}")
        continue

    print(f"📷 Loaded {path} ({len(image_base64)} base64 bytes)")

    requests_batch.append({
        "image_base64": image_base64,
        "threshold": "otsu",
        "norm_strategy": "minmax",
        "include_patch_results": True
    })

# Send batch request
res = requests.post("https://anomaly-detection-aitex.onrender.com/predict/batch", json=requests_batch)

# Print result
print(f"✅ Response Status: {res.status_code}")
try:
    print(json.dumps(res.json(), indent=2))
except Exception as e:
    print(f"❌ Failed to parse JSON: {e}")
    print(res.text)
