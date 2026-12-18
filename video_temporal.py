from functools import lru_cache

import numpy as np
import torch

from video_v2 import (
    MeanFeatureClassifier,
    TemporalDeepfakeDetector,
)

from video_inference import (
    CHECKPOINTS_V2,
    CLASS_MAPPING,
    MODEL_REGISTRY,
    FRAME_COUNT,
    available_video_models,
    load_video_model,
    run_video_inference,
)


RGB_SOURCE = "v2_rgb_clean"

TEMPORAL_MODELS = {
    "mean_feature": {
        "label": "V2 Mean Feature",
        "class": MeanFeatureClassifier,
        "path": CHECKPOINTS_V2 / "mean_feature.pt",
    },
    "bigru_attention": {
        "label": "V2 BiGRU Attention",
        "class": TemporalDeepfakeDetector,
        "path": CHECKPOINTS_V2 / "bigru_attention.pt",
    },
}

# FF++ validation verisinde belirlenen eşikler.
# DF26 verisi kullanılarak ayarlanmamıştır.

VALIDATION_THRESHOLDS = {
    "v2_rgb_clean": 0.3407696634531021,
    "v2_rgb_robust": 0.34022974967956543,
    "v2_srm_concat": 0.32915420830249786,
    "v2_srm_gated": 0.44048768281936646,
    "frame_top3": 0.9896088540554047,
    "mean_feature": 0.02834334783256054,
    "bigru_attention": 0.7942836284637451,
}


def available_video_methods():

    methods = available_video_models()

    if RGB_SOURCE in methods:

        methods.append("frame_top3")

        methods.extend([
            name
            for name, config in TEMPORAL_MODELS.items()
            if config["path"].is_file()
        ])

    return methods


def get_method_label(name):

    if name in MODEL_REGISTRY:
        return MODEL_REGISTRY[name]["label"]

    if name == "frame_top3":
        return "V2 Frame Top-3"

    return TEMPORAL_MODELS[name]["label"]


# ==================================================
# TEMPORAL CHECKPOINT
# ==================================================

@lru_cache(maxsize=2)
def load_temporal_model(name, modified_time):

    config = TEMPORAL_MODELS[name]

    checkpoint = torch.load(
        config["path"],
        map_location="cpu",
        weights_only=True,
    )

    expected = {
        "model_type": name,
        "feature_run": RGB_SOURCE,
        "feature_dim": 256,
        "sequence_length": FRAME_COUNT,
        "class_mapping": CLASS_MAPPING,
    }

    for key, value in expected.items():

        if checkpoint.get(key) != value:

            raise RuntimeError(
                f"Checkpoint uyumsuzluğu: {key}"
            )

    model = config["class"]()

    model.load_state_dict(
        checkpoint["model_state"],
        strict=True,
    )

    model.eval()

    return model


# ==================================================
# RGB FEATURE EXTRACTION
# ==================================================

def extract_rgb_features(records):

    valid = [
        item
        for item in records
        if item["status"] == "ok"
    ]

    if len(valid) != FRAME_COUNT:

        raise RuntimeError(
            "Temporal analiz için 16 geçerli kare gerekli."
        )

    images = np.stack([
        np.asarray(item["image"])
        for item in valid
    ])

    tensor = (
        torch.from_numpy(images)
        .permute(0, 3, 1, 2)
        .float()
        / 255.0
    )

    path = MODEL_REGISTRY[RGB_SOURCE]["path"]

    model = load_video_model(
        RGB_SOURCE,
        path.stat().st_mtime_ns,
    )

    features = []

    with torch.inference_mode():

        for batch in tensor.split(4):

            features.append(
                model.extract_features(batch)
            )

    return torch.cat(
        features,
        dim=0,
    ).unsqueeze(0)


# ==================================================
# TEMPORAL ANALYSIS
# ==================================================

def predict_temporal(name, features):

    config = TEMPORAL_MODELS[name]

    model = load_temporal_model(
        name,
        config["path"].stat().st_mtime_ns,
    )

    attention = None

    with torch.inference_mode():

        if name == "bigru_attention":

            logits, weights = model(
                features,
                return_attention=True,
            )

            attention = weights[0].tolist()

        else:

            logits = model(features)

        score = float(
            torch.softmax(logits, dim=1)[0, 1]
        )

    if not np.isfinite(score):

        raise RuntimeError(
            "Geçersiz temporal model skoru."
        )

    return score, attention


# ==================================================
# KARAR EŞİĞİ
# ==================================================

def apply_threshold(name, prediction, threshold_mode):

    if threshold_mode == "ffpp_validation":

        threshold = VALIDATION_THRESHOLDS.get(
            name,
            0.5,
        )

        threshold_source = (
            "FF++ validation"
            if name in VALIDATION_THRESHOLDS
            else "default"
        )

    else:

        threshold = 0.5
        threshold_source = "default"

    prediction["threshold"] = threshold

    prediction["threshold_source"] = (
        threshold_source
    )

    prediction["prediction"] = (
        "fake"
        if prediction["fake_score"] >= threshold
        else "real"
    )

    return prediction


# ==================================================
# BİRLEŞİK VİDEO ANALİZİ
# ==================================================

def run_video_analysis(
    video_path,
    methods=None,
    threshold_mode="default",
):

    available = available_video_methods()

    if methods is None:
        methods = available

    methods = list(dict.fromkeys(methods))

    if not methods:

        raise RuntimeError(
            "Analiz için model seçilmedi."
        )

    for name in methods:

        if name not in available:

            raise RuntimeError(
                f"Model mevcut değil: {name}"
            )

    frame_methods = [
        name
        for name in methods
        if name in MODEL_REGISTRY
    ]

    temporal_methods = [
        name
        for name in methods
        if name in TEMPORAL_MODELS
    ]

    needs_rgb = bool(
        temporal_methods
        or "frame_top3" in methods
    )

    # Temporal modeller RGB Clean özelliklerine bağlıdır.

    if needs_rgb and RGB_SOURCE not in frame_methods:

        frame_methods.append(RGB_SOURCE)

    result = run_video_inference(
        video_path,
        model_names=frame_methods,
    )

    if result["status"] == "insufficient_frames":

        return result

    rgb_prediction = result["predictions"].get(
        RGB_SOURCE
    )

    if "frame_top3" in methods:

        if rgb_prediction is not None:

            score = rgb_prediction["top3_score"]

            result["predictions"]["frame_top3"] = {
                **rgb_prediction,
                "model_name": "V2 Frame Top-3",
                "fake_score": score,
                "real_score": 1.0 - score,
                "aggregation": "frame_top3",
            }

        else:

            result["errors"]["frame_top3"] = (
                "RGB Clean skorları bulunamadı."
            )

    if temporal_methods:

        try:

            features = extract_rgb_features(
                result["records"]
            )

            for name in temporal_methods:

                try:

                    score, attention = predict_temporal(
                        name,
                        features,
                    )

                    result["predictions"][name] = {
                        "model_name": get_method_label(name),
                        "fake_score": score,
                        "real_score": 1.0 - score,
                        "aggregation": name,
                        "attention_weights": attention,

                        # Bunlar temporal modelin kare
                        # skorları değil, RGB referansıdır.

                        "rgb_reference_scores": (
                            rgb_prediction["frame_scores"]
                            if rgb_prediction
                            else []
                        ),
                    }

                except Exception as error:

                    result["errors"][name] = str(error)

        except Exception as error:

            for name in temporal_methods:

                result["errors"][name] = str(error)

    result["predictions"] = {
        name: apply_threshold(
            name,
            prediction,
            threshold_mode,
        )
        for name, prediction in result["predictions"].items()
        if name in methods
    }

    result["threshold_mode"] = threshold_mode

    if not result["predictions"]:
        result["status"] = "error"

    elif result["errors"]:
        result["status"] = "partial"

    else:
        result["status"] = "ok"

    return result


# ==================================================
# SMOKE TEST
# ==================================================

if __name__ == "__main__":

    torch.set_num_threads(4)

    dummy = torch.rand(
        1,
        FRAME_COUNT,
        256,
    )

    print("=" * 55)
    print("TEMPORAL MODEL KONTROLU")
    print("=" * 55)

    for name, config in TEMPORAL_MODELS.items():

        if not config["path"].is_file():

            print(f"BEKLENIYOR | {name}")
            continue

        try:

            model = load_temporal_model(
                name,
                config["path"].stat().st_mtime_ns,
            )

            with torch.inference_mode():

                output = model(dummy)

            assert output.shape == (1, 2)

            print(
                f"HAZIR | {name} | "
                f"{tuple(output.shape)}"
            )

        except Exception as error:

            print(f"HATA | {name} | {error}")

    print("=" * 55)

    print("Kullanilabilir yontemler:")

    for name in available_video_methods():

        print("-", get_method_label(name))