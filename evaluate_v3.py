import argparse
import math

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from tqdm.auto import tqdm

from models_v2 import build_v2_model

from train_v3 import (
    FRAME_COUNT,
    CLASS_MAPPING,
    ClipDataset,
    load_modern_dataset,
    load_legacy_dataset,
)


TARGET_FPR = 0.05

BOOTSTRAP_COUNT = 1000

SEED = 42


# ==================================================
# MODEL LOADING
# ==================================================

def load_model(path, device):

    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    assert (
        checkpoint["class_mapping"]
        == CLASS_MAPPING
    )

    model = build_v2_model(

        checkpoint["model"],

        pretrained=False,
    )

    model.load_state_dict(
        checkpoint["model_state"]
    )

    return model.to(device).eval()


# ==================================================
# MATCHED MODERN TEST
# ==================================================

def build_test_datasets(root):

    root = Path(root)

    manifest = pd.read_csv(
        root / "prepared_manifest.csv",
        dtype={"source_id": str},
    )

    test = manifest[
        (manifest["split"] == "test")
        & (manifest["status"] == "ok")
    ].copy()

    known = test[
        test["subset"] == "known"
    ].copy()

    unseen = test[
        test["subset"] == "unseen"
    ].copy()

    assert known["source_id"].is_unique

    assert unseen["source_id"].is_unique

    common_ids = (

        set(known["source_id"])

        & set(unseen["source_id"])
    )

    if not common_ids:

        raise RuntimeError(
            "Ortak test kaynagi bulunamadi."
        )

    coverage = {

        "planned_sources": 140,

        "valid_known": len(known),

        "valid_unseen": len(unseen),

        "common_sources": len(common_ids),

        "common_coverage": (
            len(common_ids) / 140
        ),
    }

    datasets = {}

    metadata = {}

    for name, subset in [
        ("modern_known", known),
        ("modern_unseen", unseen),
    ]:

        subset = subset[
            subset["source_id"].isin(
                common_ids
            )
        ].sort_values("source_id")

        clips = []

        records = []

        for _, row in subset.iterrows():

            for label, column in [
                (0, "real_path"),
                (1, "fake_path"),
            ]:

                path = (
                    root
                    / "prepared_sequences"
                    / row[column]
                )

                assert path.is_file()

                clips.append({

                    "kind": "npy",

                    "path": path,

                    "label": label,
                })

                records.append({

                    "source_id": (
                        row["source_id"]
                    ),

                    "generator": (
                        row["generator"]
                    ),

                    "mode": row["mode"],

                    "label": label,
                })

        datasets[name] = ClipDataset(

            clips=clips,

            sources=common_ids,

            training=False,
        )

        metadata[name] = pd.DataFrame(
            records
        )

    return datasets, metadata, coverage


# ==================================================
# VIDEO SCORES
# ==================================================

def predict_videos(
    model,
    dataset,
    device,
    batch_size,
    workers,
):

    loader = DataLoader(

        dataset,

        batch_size=batch_size,

        shuffle=False,

        num_workers=workers,

        pin_memory=(
            device.type == "cuda"
        ),
    )

    scores = []

    labels = []

    model.eval()

    with torch.inference_mode():

        for x, y in tqdm(
            loader,
            leave=False,
        ):

            x = x.to(
                device,
                non_blocking=True,
            )

            logits = model(x)

            probabilities = torch.softmax(

                logits.float(),

                dim=1,
            )[:, 1]

            scores.extend(
                probabilities.cpu().tolist()
            )

            labels.extend(
                y.tolist()
            )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    ).reshape(-1, FRAME_COUNT)

    labels = np.asarray(
        labels,
        dtype=np.int64,
    ).reshape(-1, FRAME_COUNT)

    assert np.all(
        labels == labels[:, :1]
    )

    return (
        labels[:, 0],
        scores.mean(axis=1),
    )


# ==================================================
# VALIDATION THRESHOLD
# ==================================================

def calibrate_threshold(labels, scores):

    real_scores = np.sort(
        scores[labels == 0]
    )[::-1]

    if len(real_scores) == 0:

        raise RuntimeError(
            "Gercek validation videosu yok."
        )

    allowed = math.floor(
        len(real_scores) * TARGET_FPR
    )

    boundary = real_scores[allowed]

    higher = real_scores[
        real_scores > boundary
    ]

    if len(higher):

        threshold = (
            boundary + higher.min()
        ) / 2.0

    else:

        threshold = np.nextafter(
            boundary,
            np.inf,
        )

    fpr = np.mean(
        real_scores >= threshold
    )

    assert fpr <= TARGET_FPR + 1e-12

    return float(threshold)


# ==================================================
# METRICS
# ==================================================

def evaluate(labels, scores, threshold):

    predictions = (
        scores >= threshold
    ).astype(int)

    fpr = predictions[
        labels == 0
    ].mean()

    return {

        "videos": int(len(labels)),

        "threshold": float(threshold),

        "accuracy": float(
            accuracy_score(
                labels,
                predictions,
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predictions,
            )
        ),

        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),

        "fpr": float(fpr),

        "auroc": float(
            roc_auc_score(
                labels,
                scores,
            )
        ),
    }


# ==================================================
# SOURCE-PAIRED BOOTSTRAP
# ==================================================

def paired_bootstrap(
    labels,
    scores,
    threshold,
):

    pairs = scores.reshape(-1, 2)

    pair_labels = labels.reshape(-1, 2)

    assert np.all(
        pair_labels == [0, 1]
    )

    rng = np.random.default_rng(SEED)

    auc_values = []

    balanced_values = []

    count = len(pairs)

    for _ in range(BOOTSTRAP_COUNT):

        indexes = rng.integers(
            0,
            count,
            size=count,
        )

        sampled_scores = pairs[
            indexes
        ].reshape(-1)

        sampled_labels = pair_labels[
            indexes
        ].reshape(-1)

        predictions = (
            sampled_scores >= threshold
        ).astype(int)

        auc_values.append(
            roc_auc_score(
                sampled_labels,
                sampled_scores,
            )
        )

        balanced_values.append(
            (
                predictions
                == sampled_labels
            ).mean()
        )

    auc_low, auc_high = np.percentile(
        auc_values,
        [2.5, 97.5],
    )

    bacc_low, bacc_high = np.percentile(
        balanced_values,
        [2.5, 97.5],
    )

    return {

        "auroc_ci_low": float(auc_low),

        "auroc_ci_high": float(auc_high),

        "bacc_ci_low": float(bacc_low),

        "bacc_ci_high": float(bacc_high),
    }


# ==================================================
# MAIN
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--modern-root",
        required=True,
    )

    parser.add_argument(
        "--legacy-root",
        required=True,
    )

    parser.add_argument(
        "--v2",
        required=True,
    )

    parser.add_argument(
        "--modern",
        required=True,
    )

    parser.add_argument(
        "--replay",
        required=True,
    )

    parser.add_argument(
        "--output",
        required=True,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
    )

    parser.add_argument(
        "--workers",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--device",
        default="cuda",
    )

    args = parser.parse_args()

    device = torch.device(
        args.device
    )

    output = Path(args.output)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    modern_validation = load_modern_dataset(

        args.modern_root,

        "validation",
    )

    datasets, metadata, coverage = (
        build_test_datasets(
            args.modern_root
        )
    )

    datasets["legacy_ffpp"] = (
        load_legacy_dataset(

            args.legacy_root,

            "test",
        )
    )

    print("\nMODERN TEST KAPSAMI")

    print(coverage)

    pd.DataFrame([
        coverage
    ]).to_csv(

        output / "test_coverage.csv",

        index=False,
    )

    model_paths = {

        "v2_rgb_clean": args.v2,

        "v3_modern": args.modern,

        "v3_replay": args.replay,
    }

    overall = []

    generator_results = []

    threshold_results = []

    private_predictions = []

    for model_name, path in model_paths.items():

        print("\n" + "=" * 50)

        print("MODEL:", model_name)

        model = load_model(
            path,
            device,
        )

        val_y, val_scores = predict_videos(

            model,

            modern_validation,

            device,

            args.batch_size,

            args.workers,
        )

        threshold = calibrate_threshold(

            val_y,

            val_scores,
        )

        val_metrics = evaluate(

            val_y,

            val_scores,

            threshold,
        )

        threshold_results.append({

            "model": model_name,

            **val_metrics,
        })

        print(
            "Validation threshold:",
            threshold,
        )

        for dataset_name, dataset in (
            datasets.items()
        ):

            print(
                "Test:",
                dataset_name,
            )

            y, scores = predict_videos(

                model,

                dataset,

                device,

                args.batch_size,

                args.workers,
            )

            for mode, current_threshold in [

                ("default", 0.5),

                (
                    "calibrated",
                    threshold,
                ),
            ]:

                metrics = evaluate(

                    y,

                    scores,

                    current_threshold,
                )

                row = {

                    "model": model_name,

                    "dataset": dataset_name,

                    "mode": mode,

                    **metrics,
                }

                if (
                    dataset_name
                    in metadata

                    and mode == "calibrated"
                ):

                    row.update(
                        paired_bootstrap(

                            y,

                            scores,

                            current_threshold,
                        )
                    )

                overall.append(row)

            predictions = pd.DataFrame({

                "label": y,

                "fake_score": scores,
            })

            if dataset_name in metadata:

                info = metadata[
                    dataset_name
                ].copy()

                assert np.array_equal(

                    info["label"].to_numpy(),

                    y,
                )

                predictions = info

                predictions["fake_score"] = (
                    scores
                )

                for generator, group in (
                    predictions.groupby(
                        "generator"
                    )
                ):

                    metrics = evaluate(

                        group["label"].to_numpy(),

                        group["fake_score"].to_numpy(),

                        threshold,
                    )

                    generator_results.append({

                        "model": model_name,

                        "dataset": dataset_name,

                        "generator": generator,

                        **metrics,
                    })

            predictions["model"] = (
                model_name
            )

            predictions["dataset"] = (
                dataset_name
            )

            private_predictions.append(
                predictions
            )

        del model

        if device.type == "cuda":

            torch.cuda.empty_cache()

    overall_df = pd.DataFrame(
        overall
    )

    thresholds_df = pd.DataFrame(
        threshold_results
    )

    generators_df = pd.DataFrame(
        generator_results
    )

    overall_df.to_csv(

        output / "overall_metrics.csv",

        index=False,
    )

    thresholds_df.to_csv(

        output / "validation_thresholds.csv",

        index=False,
    )

    generators_df.to_csv(

        output / "generator_metrics.csv",

        index=False,
    )

    pd.concat(
        private_predictions,
        ignore_index=True,
    ).to_csv(

        output / "private_predictions.csv",

        index=False,
    )

    print("\n" + "=" * 60)

    print("V3 TEST SONUCLARI")

    print("=" * 60)

    print(
        overall_df[
            overall_df["mode"] == "calibrated"
        ][[
            "model",
            "dataset",
            "balanced_accuracy",
            "recall",
            "fpr",
            "auroc",
        ]].round(4).to_string(
            index=False
        )
    )

    print("\nTEST TAMAMLANDI")

    print("Sonuc klasoru:", output)


if __name__ == "__main__":

    main()