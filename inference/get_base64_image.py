import base64

# Path to your test image
image_path = "../data/Defect_images/0001_002_00.png"

# Read and encode
with open(image_path, "rb") as f:
    image_bytes = f.read()

image_base64 = base64.b64encode(image_bytes).decode("utf-8")

# Print or save it
print("✅ Base64 string ready. Copy this into Swagger UI:")
print(image_base64)

# Optional: Save to file
with open("base64_input_image.txt", "w") as f:
    f.write(image_base64)

print("💾 Saved base64 string to base64_input_image.txt")
