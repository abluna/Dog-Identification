"""Local web tool: upload a dog photo, get a breed prediction plus a Grad-CAM
heatmap showing which part of the image the network used to decide.

Loads the best checkpoint from whichever run `logs/latest_run.txt` points at
(the most recent training run), so it always reflects your latest model.

Usage:
    python app.py
Then open http://127.0.0.1:5050
"""
import base64
import io
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory
from PIL import Image
from torchvision import models, transforms

ROOT = Path(__file__).parent
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMG_SIZE = 224

app = Flask(__name__, static_folder=str(ROOT / "static"))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_checkpoint():
    run_name = (ROOT / "logs" / "latest_run.txt").read_text().strip()
    ckpt_path = ROOT / "models" / run_name / "best.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(
            f"No checkpoint at {ckpt_path}. Train a model first with train.py."
        )
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    return ckpt, run_name, ckpt_path


CHECKPOINT, RUN_NAME, CKPT_PATH = load_checkpoint()
CLASSES = CHECKPOINT["classes"]
print(
    f"Loaded {CKPT_PATH} (run={RUN_NAME}, epoch={CHECKPOINT.get('epoch')}, "
    f"val_acc={CHECKPOINT.get('val_acc', 0):.4f}, {len(CLASSES)} breeds), device={device}"
)

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(CHECKPOINT["model_state"])
model.to(device)
model.eval()

TARGET_LAYER = model.layer4[-1]


class GradCAM:
    """Grad-CAM (Selvaraju et al. 2017): weight the last conv block's feature
    maps by how much each one influenced the predicted class's score, so the
    resulting heatmap highlights the regions that pushed the prediction up."""

    def __init__(self, target_layer):
        self.activations = None
        self.gradients = None
        target_layer.register_forward_hook(self._forward_hook)
        target_layer.register_full_backward_hook(self._backward_hook)

    def _forward_hook(self, module, inp, out):
        self.activations = out.detach()

    def _backward_hook(self, module, grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, input_tensor):
        output = model(input_tensor)
        class_idx = int(output.argmax(dim=1).item())
        model.zero_grad(set_to_none=True)
        output[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = cam.squeeze().cpu().numpy()
        cam -= cam.min()
        cam /= cam.max() + 1e-8
        return cam, output.detach()


gradcam = GradCAM(TARGET_LAYER)

resize_tf = transforms.Compose([
    transforms.Resize(int(IMG_SIZE * 1.14)),
    transforms.CenterCrop(IMG_SIZE),
])
normalize_tf = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def to_base64_png(arr_uint8):
    buf = io.BytesIO()
    Image.fromarray(arr_uint8).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def make_overlay(display_rgb, cam):
    h, w = display_rgb.shape[:2]
    heat = cv2.resize(cam, (w, h))
    heat_color = cv2.applyColorMap(np.uint8(255 * heat), cv2.COLORMAP_JET)
    heat_color = cv2.cvtColor(heat_color, cv2.COLOR_BGR2RGB)
    return (0.45 * heat_color + 0.55 * display_rgb).astype(np.uint8)


def breed_label(name: str) -> str:
    return name.replace("-", " ").title()


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/info")
def info():
    return jsonify({
        "run_name": RUN_NAME,
        "val_acc": CHECKPOINT.get("val_acc", 0),
        "epoch": CHECKPOINT.get("epoch"),
        "num_breeds": len(CLASSES),
        "device": str(device),
    })


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "no image uploaded"}), 400
    try:
        img = Image.open(request.files["image"].stream).convert("RGB")
    except Exception:
        return jsonify({"error": "could not read that file as an image"}), 400

    cropped = resize_tf(img)
    display_rgb = np.array(cropped)
    input_tensor = normalize_tf(cropped).unsqueeze(0).to(device)

    cam, output = gradcam(input_tensor)
    probs = F.softmax(output, dim=1)[0]
    top5_probs, top5_idx = torch.topk(probs, min(5, len(CLASSES)))

    overlay_rgb = make_overlay(display_rgb, cam)

    return jsonify({
        "predictions": [
            {"breed": breed_label(CLASSES[i]), "confidence": float(p)}
            for p, i in zip(top5_probs.tolist(), top5_idx.tolist())
        ],
        "original_image": to_base64_png(display_rgb),
        "heatmap_overlay": to_base64_png(overlay_rgb),
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5050, debug=False)
