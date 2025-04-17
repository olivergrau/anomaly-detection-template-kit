from inference.codebase.loader import load_model

class GlobalAppState:
    model = None

state = GlobalAppState()

def load_model_at_startup():
    model_path = "inference/weights/draem_best_auroc_90.pth"
    state.model = load_model(model_path, device="cpu")
    print("✅ Model loaded and ready.")
