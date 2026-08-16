from pathlib import Path
import json
import cv2
import numpy as np
from ultralytics import YOLO


# =========================================================
# PROJECT PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

DATASET_ROOT = Path(
    r"D:\submission\Gloves_BareHands_OBB_v2"
)

TEST_IMAGES = DATASET_ROOT / "test" / "images"
TEST_LABELS = DATASET_ROOT / "test" / "labels"

OUTPUT_DIR = PROJECT_ROOT / "results" / "threshold_analysis"

JSON_OUTPUT = OUTPUT_DIR / "threshold_results.json"


# =========================================================
# CONFIGURATION
# =========================================================

IMAGE_SIZE = 640

THRESHOLDS = [
    0.25,
    0.35,
    0.50,
    0.60,
    0.70,
]

IOU_THRESHOLD = 0.50

CLASS_NAMES = {
    0: "gloves",
    1: "no-gloves",
}


# =========================================================
# IMAGE EXTENSIONS
# =========================================================

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


# =========================================================
# POLYGON IoU
# =========================================================

def polygon_iou(poly1, poly2):
    """
    Calculate polygon IoU using OpenCV rasterization.
    """

    poly1 = np.asarray(poly1, dtype=np.float32)
    poly2 = np.asarray(poly2, dtype=np.float32)

    min_x = int(
        max(
            0,
            np.floor(
                min(
                    poly1[:, 0].min(),
                    poly2[:, 0].min(),
                )
            ),
        )
    )

    min_y = int(
        max(
            0,
            np.floor(
                min(
                    poly1[:, 1].min(),
                    poly2[:, 1].min(),
                )
            ),
        )
    )

    max_x = int(
        np.ceil(
            max(
                poly1[:, 0].max(),
                poly2[:, 0].max(),
            )
        )
    )

    max_y = int(
        np.ceil(
            max(
                poly1[:, 1].max(),
                poly2[:, 1].max(),
            )
        )
    )

    width = max_x - min_x + 1
    height = max_y - min_y + 1

    if width <= 0 or height <= 0:
        return 0.0

    mask1 = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    mask2 = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    p1 = np.round(
        poly1 - np.array([min_x, min_y])
    ).astype(np.int32)

    p2 = np.round(
        poly2 - np.array([min_x, min_y])
    ).astype(np.int32)

    cv2.fillPoly(
        mask1,
        [p1],
        1,
    )

    cv2.fillPoly(
        mask2,
        [p2],
        1,
    )

    intersection = np.logical_and(
        mask1,
        mask2,
    ).sum()

    union = np.logical_or(
        mask1,
        mask2,
    ).sum()

    if union == 0:
        return 0.0

    return float(intersection / union)


# =========================================================
# LOAD GROUND TRUTH
# =========================================================

def load_ground_truth(
    label_path,
    image_width,
    image_height,
):
    """
    YOLO OBB label format:

    class x1 y1 x2 y2 x3 y3 x4 y4

    Coordinates are normalized.
    """

    ground_truths = []

    if not label_path.exists():
        return ground_truths

    with open(
        label_path,
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            parts = line.split()

            if len(parts) != 9:
                continue

            class_id = int(parts[0])

            coordinates = np.array(
                [
                    float(value)
                    for value in parts[1:]
                ],
                dtype=np.float32,
            ).reshape(4, 2)

            coordinates[:, 0] *= image_width
            coordinates[:, 1] *= image_height

            ground_truths.append(
                {
                    "class_id": class_id,
                    "class_name": CLASS_NAMES[
                        class_id
                    ],
                    "polygon": coordinates.tolist(),
                }
            )

    return ground_truths


# =========================================================
# PREDICTIONS
# =========================================================

def get_predictions(result):

    predictions = []

    if result.obb is None:
        return predictions

    class_ids = (
        result.obb.cls
        .cpu()
        .tolist()
    )

    confidences = (
        result.obb.conf
        .cpu()
        .tolist()
    )

    polygons = (
        result.obb.xyxyxyxy
        .cpu()
        .tolist()
    )

    for class_id, confidence, polygon in zip(
        class_ids,
        confidences,
        polygons,
    ):

        class_id = int(class_id)

        predictions.append(
            {
                "class_id": class_id,
                "class_name": CLASS_NAMES[
                    class_id
                ],
                "confidence": float(
                    confidence
                ),
                "polygon": polygon,
            }
        )

    return predictions


# =========================================================
# MATCH PREDICTIONS
# =========================================================

def match_predictions(
    ground_truths,
    predictions,
):
    """
    Class-aware greedy matching.

    A prediction is considered TP when:

        same class
        AND
        polygon IoU >= 0.50
    """

    used_ground_truth = set()

    true_positives = []
    false_positives = []

    # Highest confidence first
    predictions = sorted(
        predictions,
        key=lambda x: x["confidence"],
        reverse=True,
    )

    for prediction in predictions:

        best_iou = 0.0
        best_index = None

        for index, ground_truth in enumerate(
            ground_truths
        ):

            if index in used_ground_truth:
                continue

            if (
                prediction["class_id"]
                != ground_truth["class_id"]
            ):
                continue

            iou = polygon_iou(
                prediction["polygon"],
                ground_truth["polygon"],
            )

            if iou > best_iou:
                best_iou = iou
                best_index = index

        if (
            best_index is not None
            and best_iou >= IOU_THRESHOLD
        ):

            used_ground_truth.add(
                best_index
            )

            true_positives.append(
                {
                    "prediction": prediction,
                    "iou": best_iou,
                }
            )

        else:

            false_positives.append(
                prediction
            )

    false_negatives = []

    for index, ground_truth in enumerate(
        ground_truths
    ):

        if index not in used_ground_truth:

            false_negatives.append(
                ground_truth
            )

    return (
        true_positives,
        false_positives,
        false_negatives,
    )


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(
    tp,
    fp,
    fn,
):

    precision = (
        tp / (tp + fp)
        if (tp + fp) > 0
        else 0.0
    )

    recall = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(
            precision,
            4,
        ),
        "recall": round(
            recall,
            4,
        ),
        "f1": round(
            f1,
            4,
        ),
    }


# =========================================================
# MAIN ANALYSIS
# =========================================================

def main():

    print("=" * 65)
    print("YOLOv8n-OBB CONFIDENCE THRESHOLD ANALYSIS")
    print("=" * 65)

    print(f"Model   : {MODEL_PATH}")
    print(f"Dataset : {DATASET_ROOT}")
    print(f"Images  : {TEST_IMAGES}")
    print(
        f"Thresholds: "
        f"{', '.join(map(str, THRESHOLDS))}"
    )

    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found:\n{MODEL_PATH}"
        )

    if not TEST_IMAGES.exists():
        raise FileNotFoundError(
            f"Test images not found:\n{TEST_IMAGES}"
        )

    if not TEST_LABELS.exists():
        raise FileNotFoundError(
            f"Test labels not found:\n{TEST_LABELS}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model = YOLO(
        str(MODEL_PATH)
    )

    image_files = sorted(
        [
            p
            for p in TEST_IMAGES.iterdir()
            if p.is_file()
            and p.suffix.lower()
            in IMAGE_EXTENSIONS
        ]
    )

    print(
        f"\nTest images found: "
        f"{len(image_files)}"
    )

    # -----------------------------------------------------
    # Run model ONCE at lowest threshold.
    #
    # Then reuse predictions for every threshold.
    # This makes the comparison fair and faster.
    # -----------------------------------------------------

    all_image_data = []

    print("\nRunning model inference...")

    for index, image_path in enumerate(
        image_files,
        start=1,
    ):

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            continue

        height, width = image.shape[:2]

        label_path = (
            TEST_LABELS
            / f"{image_path.stem}.txt"
        )

        ground_truths = load_ground_truth(
            label_path,
            width,
            height,
        )

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=min(THRESHOLDS),
            verbose=False,
        )[0]

        predictions = get_predictions(
            result
        )

        all_image_data.append(
            {
                "filename": image_path.name,
                "ground_truths": ground_truths,
                "predictions": predictions,
            }
        )

        print(
            f"\rProcessed "
            f"{index}/{len(image_files)}",
            end="",
        )

    print("\n")

    # -----------------------------------------------------
    # Evaluate every threshold
    # -----------------------------------------------------

    results = []

    for threshold in THRESHOLDS:

        print("-" * 65)
        print(
            f"Evaluating threshold: "
            f"{threshold:.2f}"
        )

        total_tp = 0
        total_fp = 0
        total_fn = 0

        class_metrics = {
            "gloves": {
                "TP": 0,
                "FP": 0,
                "FN": 0,
            },
            "no-gloves": {
                "TP": 0,
                "FP": 0,
                "FN": 0,
            },
        }

        total_predictions = 0

        for image_data in all_image_data:

            ground_truths = (
                image_data[
                    "ground_truths"
                ]
            )

            predictions = [
                p
                for p in image_data[
                    "predictions"
                ]
                if p["confidence"]
                >= threshold
            ]

            total_predictions += len(
                predictions
            )

            (
                true_positives,
                false_positives,
                false_negatives,
            ) = match_predictions(
                ground_truths,
                predictions,
            )

            total_tp += len(
                true_positives
            )

            total_fp += len(
                false_positives
            )

            total_fn += len(
                false_negatives
            )

            # Class-level TP
            for item in true_positives:

                cls = item[
                    "prediction"
                ][
                    "class_name"
                ]

                class_metrics[cls]["TP"] += 1

            # Class-level FP
            for prediction in false_positives:

                cls = prediction[
                    "class_name"
                ]

                class_metrics[cls]["FP"] += 1

            # Class-level FN
            for ground_truth in false_negatives:

                cls = ground_truth[
                    "class_name"
                ]

                class_metrics[cls]["FN"] += 1

        overall = calculate_metrics(
            total_tp,
            total_fp,
            total_fn,
        )

        gloves = calculate_metrics(
            class_metrics["gloves"]["TP"],
            class_metrics["gloves"]["FP"],
            class_metrics["gloves"]["FN"],
        )

        no_gloves = calculate_metrics(
            class_metrics["no-gloves"]["TP"],
            class_metrics["no-gloves"]["FP"],
            class_metrics["no-gloves"]["FN"],
        )

        result = {
            "confidence_threshold": threshold,
            "total_predictions": total_predictions,
            "overall": overall,
            "gloves": gloves,
            "no-gloves": no_gloves,
        }

        results.append(result)

        print(
            f"Predictions : "
            f"{total_predictions}"
        )

        print(
            f"TP          : "
            f"{overall['TP']}"
        )

        print(
            f"FP          : "
            f"{overall['FP']}"
        )

        print(
            f"FN          : "
            f"{overall['FN']}"
        )

        print(
            f"Precision   : "
            f"{overall['precision']:.4f}"
        )

        print(
            f"Recall      : "
            f"{overall['recall']:.4f}"
        )

        print(
            f"F1          : "
            f"{overall['f1']:.4f}"
        )

        print(
            f"Gloves F1   : "
            f"{gloves['f1']:.4f}"
        )

        print(
            f"No-gloves F1: "
            f"{no_gloves['f1']:.4f}"
        )

    # -----------------------------------------------------
    # Find best threshold by overall F1
    # -----------------------------------------------------

    best = max(
        results,
        key=lambda x: x["overall"]["f1"],
    )

    # -----------------------------------------------------
    # Save JSON
    # -----------------------------------------------------

    final_report = {
        "model": str(MODEL_PATH),
        "dataset": str(DATASET_ROOT),
        "test_images": len(
            all_image_data
        ),
        "image_size": IMAGE_SIZE,
        "iou_threshold": IOU_THRESHOLD,
        "thresholds_tested": THRESHOLDS,
        "results": results,
        "best_threshold_by_f1": best,
    }

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            final_report,
            file,
            indent=2,
        )

    # -----------------------------------------------------
    # Final summary
    # -----------------------------------------------------

    print("\n")
    print("=" * 65)
    print("THRESHOLD ANALYSIS COMPLETE")
    print("=" * 65)

    print(
        f"Best threshold by F1: "
        f"{best['confidence_threshold']:.2f}"
    )

    print(
        f"Precision            : "
        f"{best['overall']['precision']:.4f}"
    )

    print(
        f"Recall               : "
        f"{best['overall']['recall']:.4f}"
    )

    print(
        f"F1                   : "
        f"{best['overall']['f1']:.4f}"
    )

    print(
        f"TP                   : "
        f"{best['overall']['TP']}"
    )

    print(
        f"FP                   : "
        f"{best['overall']['FP']}"
    )

    print(
        f"FN                   : "
        f"{best['overall']['FN']}"
    )

    print()
    print(
        f"JSON report: "
        f"{JSON_OUTPUT}"
    )

    print("=" * 65)


if __name__ == "__main__":
    main()