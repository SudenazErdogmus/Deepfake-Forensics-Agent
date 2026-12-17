import json
import time
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image, ImageOps, ImageDraw
from torchvision import transforms

from models import build_model


ROOT = Path(__file__).resolve().parent
CHECKPOINTS = ROOT / "checkpoints"

MODEL_NAMES = {
    "cnn": "Custom CNN",
    "efficientnet": "EfficientNet-B0",
    "hybrid": "EfficientNet + FFT",
}

INFERENCE_LOCK = Lock()

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])


def available_models():
    return [
        name for name in MODEL_NAMES
        if (CHECKPOINTS / f"{name}.pt").exists()
    ]


def default_model():
    available = available_models()

    metrics = CHECKPOINTS / "metrics.json"

    if metrics.exists():
        report = json.loads(
            metrics.read_text(encoding="utf-8")
        )

        selected = report.get("selected_model")

        if selected in available:
            return selected

    for name in [
        "efficientnet",
        "hybrid",
        "cnn",
    ]:
        if name in available:
            return name

    return None


@lru_cache(maxsize=6)
def load_model(name, modified_time):
    path = CHECKPOINTS / f"{name}.pt"

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint["model"] != name:
        raise RuntimeError(
            "Model dosyası ve mimari uyuşmuyor."
        )

    if checkpoint.get("class_mapping") != {
        "real": 0,
        "fake": 1,
    }:
        raise RuntimeError("Etiket eşlemesi hatalı.")

    model = build_model(
        name,
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    model.eval()

    return model


def extract_face(image, already_cropped=False):
    image = image.convert("RGB")
    width, height = image.size

    if already_cropped:
        return {
            "status": "ok",
            "face_crop": image,
            "annotated_image": image,
            "face_count": None,
            "manual_crop": True,
        }

    scale = min(
        1.0,
        1200 / max(width, height),
    )

    small = image.resize((
        max(1, int(width * scale)),
        max(1, int(height * scale)),
    ))

    gray = cv2.cvtColor(
        np.asarray(small),
        cv2.COLOR_RGB2GRAY,
    )

    gray = cv2.equalizeHist(gray)

    detector = cv2.CascadeClassifier(
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    if detector.empty():
        raise RuntimeError(
            "Yüz tespit dosyası yüklenemedi."
        )

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )

    if len(faces) == 0:
        return {
            "status": "no_face",
            "face_count": 0,
            "message": (
                "Analiz edilebilir insan yüzü "
                "tespit edilemedi."
            ),
        }

    # Birden fazla yüz varsa en büyüğünü seç.
    x, y, w, h = max(
        faces,
        key=lambda face: face[2] * face[3],
    )

    x, y, w, h = [
        int(value / scale)
        for value in (x, y, w, h)
    ]

    side = min(
        int(max(w, h) * 1.30),
        width,
        height,
    )

    center_x = x + w // 2
    center_y = y + h // 2

    left = max(
        0,
        min(center_x - side // 2, width - side),
    )

    top = max(
        0,
        min(center_y - side // 2, height - side),
    )

    box = (
        left,
        top,
        left + side,
        top + side,
    )

    cropped = image.crop(box)

    annotated = image.copy()

    draw = ImageDraw.Draw(annotated)

    draw.rectangle(
        box,
        outline="#2563EB",
        width=max(2, max(width, height) // 300),
    )

    return {
        "status": "ok",
        "face_crop": cropped,
        "annotated_image": annotated,
        "face_count": len(faces),
        "manual_crop": False,
        "bounding_box": box,
    }


def predict_scores(model, tensor):
    with torch.inference_mode():
        logits = model(tensor)

        return torch.softmax(
            logits,
            dim=1,
        )[0].tolist()


def generate_gradcam(model, tensor, name, crop):
    if name == "cnn":
        target_layer = model.features[3]
    else:
        target_layer = model.backbone.features[-1]

    activations = {}

    def capture(module, inputs, output):
        activations["value"] = output

    handle = target_layer.register_forward_hook(
        capture
    )

    try:
        with torch.enable_grad():
            logits = model(
                tensor.detach().requires_grad_(True)
            )

            predicted_class = int(
                logits.argmax(dim=1).item()
            )

            activation = activations["value"]

            gradient = torch.autograd.grad(
                logits[0, predicted_class],
                activation,
            )[0]

            weights = gradient.mean(
                dim=(2, 3),
                keepdim=True,
            )

            cam = (
                weights * activation
            ).sum(dim=1, keepdim=True)

            cam = F.relu(cam)

            cam = F.interpolate(
                cam,
                size=(224, 224),
                mode="bilinear",
                align_corners=False,
            )

            cam = cam.detach().squeeze().numpy()

            minimum = float(cam.min())
            maximum = float(cam.max())

            scores = torch.softmax(
                logits.detach(),
                dim=1,
            )[0].tolist()

            if maximum - minimum < 1e-8:
                return scores, None

            cam = (
                cam - minimum
            ) / (maximum - minimum)

    finally:
        handle.remove()

    heatmap = cv2.applyColorMap(
        np.uint8(cam * 255),
        cv2.COLORMAP_JET,
    )

    heatmap = cv2.cvtColor(
        heatmap,
        cv2.COLOR_BGR2RGB,
    )

    original = np.array(
        crop.resize((224, 224))
    )

    blended = cv2.addWeighted(
        original,
        0.60,
        heatmap,
        0.40,
        0,
    )

    return scores, Image.fromarray(blended)


def run_deepfake_inference(
    image_path,
    model_name=None,
    compare_models=False,
    already_cropped=False,
):
    start = time.perf_counter()

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(
            source
        ).convert("RGB")

    face = extract_face(
        image,
        already_cropped,
    )

    if face["status"] != "ok":
        return face

    available = available_models()

    selected = model_name or default_model()

    if selected not in available:
        face.update({
            "status": "model_unavailable",
            "message": (
                "Eğitilmiş model ağırlıkları "
                "henüz yüklenmemiş."
            ),
        })

        return face

    tensor = PREPROCESS(
        face["face_crop"]
    ).unsqueeze(0)

    names = [selected]

    if compare_models:
        names += [
            name for name in available
            if name != selected
        ]

    predictions = {}
    errors = {}
    gradcam = None

    with INFERENCE_LOCK:
        for name in names:
            try:
                path = CHECKPOINTS / f"{name}.pt"

                model = load_model(
                    name,
                    path.stat().st_mtime_ns,
                )

                if name == selected:
                    try:
                        scores, gradcam = generate_gradcam(
                            model,
                            tensor,
                            name,
                            face["face_crop"],
                        )
                    except Exception as error:
                        errors["gradcam"] = str(error)
                        scores = predict_scores(
                            model,
                            tensor,
                        )
                else:
                    scores = predict_scores(
                        model,
                        tensor,
                    )

                predictions[name] = {
                    "model_name": MODEL_NAMES[name],
                    "real_score": float(scores[0]),
                    "fake_score": float(scores[1]),
                    "prediction": (
                        "fake"
                        if scores[1] >= 0.5
                        else "real"
                    ),
                }

            except Exception as error:
                errors[name] = str(error)

    face.update({
        "status": (
            "ok" if selected in predictions
            else "error"
        ),
        "selected_model": selected,
        "predictions": predictions,
        "gradcam": gradcam,
        "errors": errors,
        "duration_seconds": round(
            time.perf_counter() - start,
            3,
        ),
    })

    return face