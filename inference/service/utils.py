import base64
import numpy as np
from io import BytesIO
from PIL import Image

def decode_base64_image(base64_str: str) -> np.ndarray:
    image_data = base64.b64decode(base64_str)
    img = Image.open(BytesIO(image_data)).convert("L")
    return np.array(img)

def encode_np_image_to_base64(np_image: np.ndarray, cmap="gray") -> str:
    from matplotlib import pyplot as plt
    import matplotlib
    matplotlib.use("Agg")

    buf = BytesIO()
    plt.imsave(buf, np.clip(np_image, 0, 1), cmap=cmap, format="png")
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")
