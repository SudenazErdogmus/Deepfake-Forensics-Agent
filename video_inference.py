import argparse
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from PIL import Image
from models_v2 import build_v2_model


ROOT = Path(__file__).resolve().parent

CHECKPOINTS_V2 = ROOT / "checkpoints_v2"
CHECKPOINTS_V3 = ROOT / "v3_runs"

YUNET_PATH = (
    ROOT / "assets"
    / "face_detection_yunet_2023mar.onnx"
)

FRAME_COUNT = 16
IMAGE_SIZE = 224

CLASS_MAPPING = {
    "real": 0,
    "fake": 1,
}

MODEL_REGISTRY = {
    "v2_rgb_clean": {
        "label": "V2 RGB Clean",
        "architecture": "rgb_v2",
        "path": CHECKPOINTS_V2 / "v2_rgb_clean.pt",
    },
    "v2_rgb_robust": {
        "label": "V2 RGB Robust",
        "architecture": "rgb_v2",
        "path": CHECKPOINTS_V2 / "v2_rgb_robust.pt",
    },
    "v2_srm_concat": {
        "label": "V2 SRM Concat",
        "architecture": "srm_concat",
        "path": CHECKPOINTS_V2 / "v2_srm_concat.pt",
    },
    "v2_srm_gated": {
        "label": "V2 SRM Gated",
        "architecture": "srm_gated",
        "path": CHECKPOINTS_V2 / "v2_srm_gated.pt",
    },
    "v3_modern": {
        "label": "V3 Modern",
        "architecture": "rgb_v2",
        "path": CHECKPOINTS_V3 / "modern" / "best.pt",
    },
    "v3_replay": {
        "label": "V3 Experience Replay",
        "architecture": "rgb_v2",
        "path": CHECKPOINTS_V3 / "replay" / "best.pt",
    },
}


def available_video_models():

    return [
        name
        for name, config in MODEL_REGISTRY.items()
        if config["path"].is_file()
    ]


# ==================================================
# MODEL YÜKLEME
# ==================================================

@lru_cache(maxsize=6)
def load_video_model(name, modified_time):

    config = MODEL_REGISTRY[name]

    checkpoint = torch.load(
        config["path"],
        map_location="cpu",
        weights_only=True,
    )

    if checkpoint.get("class_mapping") != CLASS_MAPPING:
        raise RuntimeError("Etiket eşlemesi hatalı.")

    if name.startswith("v2_"):

        if checkpoint.get("model") != config["architecture"]:

            raise RuntimeError(
                "Checkpoint ve model mimarisi uyuşmuyor."
            )

    model = build_v2_model(
        config["architecture"],
        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    model.eval()

    return model


# ==================================================
# YUNET YÜZ TESPİTİ
# ==================================================

def create_detector():

    if not YUNET_PATH.is_file():

        raise FileNotFoundError(
            f"YuNet modeli bulunamadı: {YUNET_PATH}"
        )

    return cv2.FaceDetectorYN.create(
        str(YUNET_PATH),
        "",
        (320, 320),
        0.8,
        0.3,
        5000,
    )


def preprocess_face(frame, detector):

    height, width = frame.shape[:2]

    scale = min(
        1.0,
        720 / max(width, height),
    )

    resized = cv2.resize(
        frame,
        (
            max(1, round(width * scale)),
            max(1, round(height * scale)),
        ),
    )

    detector.setInputSize(
        (resized.shape[1], resized.shape[0])
    )

    _, faces = detector.detect(resized)

    if faces is None or len(faces) == 0:
        return None

    face = max(
        faces,
        key=lambda item: item[2] * item[3],
    )

    scale_x = resized.shape[1] / width
    scale_y = resized.shape[0] / height

    x = face[0] / scale_x
    y = face[1] / scale_y
    w = face[2] / scale_x
    h = face[3] / scale_y

    side = min(
        max(1, int(max(w, h) * 1.30)),
        width,
        height,
    )

    left = max(
        0,
        min(
            int(x + w / 2 - side / 2),
            width - side,
        ),
    )

    top = max(
        0,
        min(
            int(y + h / 2 - side / 2),
            height - side,
        ),
    )

    crop = frame[
        top:top + side,
        left:left + side,
    ]

    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB,
    )

    image = Image.fromarray(rgb).resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR,
    )

    return {
        "image": image,
        "face_count": len(faces),
        "bounding_box": [
            left,
            top,
            left + side,
            top + side,
        ],
        "detector_score": float(face[-1]),
    }


# ==================================================
# VİDEODAN 16 KARE ÖRNEKLEME
# ==================================================

def extract_video_frames(video_path):

    detector = create_detector()

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        capture.release()
        raise RuntimeError("Video açılamadı.")

    records = []

    try:

        total_frames = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = float(
            capture.get(cv2.CAP_PROP_FPS)
        )

        if total_frames < FRAME_COUNT:

            raise RuntimeError(
                "Video en az 16 kare içermelidir."
            )

        if not np.isfinite(fps) or fps <= 0:

            raise RuntimeError(
                "Videonun FPS bilgisi okunamadı."
            )

        indices = np.linspace(
            0,
            total_frames - 1,
            FRAME_COUNT,
        ).astype(int)

        for index in indices:

            capture.set(
                cv2.CAP_PROP_POS_FRAMES,
                int(index),
            )

            success, frame = capture.read()

            record = {
                "frame_index": int(index),
                "time_seconds": float(index / fps),
                "status": "read_error",
            }

            if success:

                face = preprocess_face(
                    frame,
                    detector,
                )

                if face is None:

                    record["status"] = "no_face"

                else:

                    record.update(face)
                    record["status"] = "ok"

            records.append(record)

        return {
            "fps": fps,
            "total_frames": total_frames,
            "duration": total_frames / fps,
            "records": records,
        }

    finally:

        capture.release()


# ==================================================
# VİDEO ANALİZİ
# ==================================================

def run_video_inference(
    video_path,
    model_names=None,
):

    start = time.perf_counter()

    available = available_video_models()

    if not available:

        raise RuntimeError(
            "Eğitilmiş video analiz modeli bulunamadı."
        )

    if model_names is None:

        model_names = (
            ["v2_rgb_clean"]
            if "v2_rgb_clean" in available
            else [available[0]]
        )

    model_names = list(dict.fromkeys(model_names))

    if not model_names:
        raise ValueError("En az bir model seçilmelidir.")

    for name in model_names:

        if name not in available:

            raise RuntimeError(
                f"Model ağırlığı bulunamadı: {name}"
            )

    result = extract_video_frames(video_path)

    valid = [
        item
        for item in result["records"]
        if item["status"] == "ok"
    ]

    result["planned_frames"] = FRAME_COUNT
    result["valid_frames"] = len(valid)
    result["coverage"] = len(valid) / FRAME_COUNT
    result["predictions"] = {}
    result["errors"] = {}

    result["multiple_faces"] = any(
        item["face_count"] > 1
        for item in valid
    )

    # Deney protokolü: 16 geçerli yüz karesi

    if len(valid) != FRAME_COUNT:

        result["status"] = "insufficient_frames"

        result["message"] = (
            f"Yalnızca {len(valid)}/{FRAME_COUNT} "
            "geçerli yüz karesi bulundu. "
            "Video düzeyinde sınıflandırma yapılmadı."
        )

        result["analysis_seconds"] = round(
            time.perf_counter() - start,
            3,
        )

        return result

    array = np.stack([
        np.asarray(item["image"])
        for item in valid
    ])

    tensor = (
        torch.from_numpy(array)
        .permute(0, 3, 1, 2)
        .float()
        / 255.0
    )

    for name in model_names:

        try:

            config = MODEL_REGISTRY[name]

            model = load_video_model(
                name,
                config["path"].stat().st_mtime_ns,
            )

            with torch.inference_mode():

                batches = []

                for batch in tensor.split(4):

                    logits = model(batch)

                    probabilities = torch.softmax(
                        logits,
                        dim=1,
                    )[:, 1]

                    batches.append(probabilities)

                scores = torch.cat(
                    batches
                ).cpu().numpy()

            if not np.isfinite(scores).all():

                raise RuntimeError(
                    "Geçersiz model skoru üretildi."
                )

            mean_score = float(scores.mean())

            top3_score = float(
                np.sort(scores)[-3:].mean()
            )

            frame_scores = []

            for record, score in zip(valid, scores):

                frame_scores.append({
                    "frame_index": record["frame_index"],
                    "time_seconds": record["time_seconds"],
                    "fake_score": float(score),
                })

            suspicious_indices = np.argsort(
                scores
            )[::-1][:3]

            result["predictions"][name] = {
                "model_name": config["label"],
                "fake_score": mean_score,
                "real_score": 1.0 - mean_score,
                "top3_score": top3_score,
                "score_std": float(scores.std()),
                "threshold": 0.5,
                "aggregation": "frame_mean",
                "prediction": (
                    "fake"
                    if mean_score >= 0.5
                    else "real"
                ),
                "frame_scores": frame_scores,
                "suspicious_frames": [
                    {
                        "image": valid[int(i)]["image"],
                        "time_seconds": (
                            valid[int(i)]["time_seconds"]
                        ),
                        "fake_score": float(scores[i]),
                    }
                    for i in suspicious_indices
                ],
            }

        except Exception as error:

            result["errors"][name] = str(error)

    if not result["predictions"]:
        result["status"] = "error"
    elif result["errors"]:
        result["status"] = "partial"
    else:
        result["status"] = "ok"

    result["analysis_seconds"] = round(
        time.perf_counter() - start,
        3,
    )

    return result


# ==================================================
# KONTROL
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--video",
        default=None,
    )

    args = parser.parse_args()

    print("=" * 55)
    print("VIDEO ANALIZ MODELLERI")
    print("=" * 55)

    for name, config in MODEL_REGISTRY.items():

        if config["path"].is_file():

            try:

                model = load_video_model(
                    name,
                    config["path"].stat().st_mtime_ns,
                )

                with torch.inference_mode():

                    output = model(
                        torch.rand(2, 3, 224, 224)
                    )

                assert output.shape == (2, 2)

                print(
                    f"HAZIR | {name} | "
                    f"{tuple(output.shape)}"
                )

            except Exception as error:

                print(f"HATA | {name} | {error}")

        else:

            print(f"BEKLENIYOR | {name}")

    print("=" * 55)

    try:

        create_detector()
        print("YuNet: HAZIR")

    except Exception as error:

        print("YuNet:", error)

    if args.video:

        result = run_video_inference(args.video)

        print("Durum:", result["status"])
        print("Geçerli kare:", result["valid_frames"])

        for name, prediction in result["predictions"].items():

            print(
                name,
                prediction["fake_score"],
            )

        if result["errors"]:
            print(result["errors"])


if __name__ == "__main__":
    main()