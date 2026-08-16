from pathlib import Path
import json

import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO


# =========================================================
# PATHS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "best.pt"

DATASET_ROOT = Path(
    r"D:\submission\Gloves_BareHands_OBB_v2"
)

TEST_IMAGES = DATASET_ROOT / "test" / "images"
TEST_LABELS = DATASET_ROOT / "test" / "labels"

OUTPUT_DIR = PROJECT_ROOT / "results" / "confusion_matrix"

JSON_OUTPUT = OUTPUT_DIR / "confusion_matrix.json"
PNG_OUTPUT = OUTPUT_DIR / "confusion_matrix.png"


# =========================================================
# CONFIG
# =========================================================

IMAGE_SIZE = 640
CONFIDENCE = 0.35
IOU_THRESHOLD = 0.50

CLASS_NAMES = {
    0: "gloves",
    1: "no-gloves",
}

# Matrix classes:
# 0 = gloves
# 1 = no-gloves
# 2 = background
#
# Background is used for:
#   - false positives
#   - false negatives


# =========================================================
# POLYGON IoU
# =========================================================

def polygon_iou(poly1, poly2):

    poly1 = np.asarray(poly1, dtype=np.float32)
    poly2 = np.asarray(poly2, dtype=np.float32)

    min_x = int(
        max(
            0,
            np.floor(
                min(
                    poly1[:, 0].min(),
                    poly2[:, 0].min()
                )
            )
        )
    )

    min_y = int(
        max(
            0,
            np.floor(
                min(
                    poly1[:, 1].min(),
                    poly2[:, 1].min()
                )
            )
        )
    )

    max_x = int(
        np.ceil(
            max(
                poly1[:, 0].max(),
                poly2[:, 0].max()
            )
        )
    )

    max_y = int(
        np.ceil(
            max(
                poly1[:, 1].max(),
                poly2[:, 1].max()
            )
        )
    )

    width = max_x - min_x + 1
    height = max_y - min_y + 1

    if width <= 0 or height <= 0:
        return 0.0

    mask1 = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    mask2 = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    p1 = np.round(
        poly1 - np.array([min_x, min_y])
    ).astype(np.int32)

    p2 = np.round(
        poly2 - np.array([min_x, min_y])
    ).astype(np.int32)

    cv2.fillPoly(mask1, [p1], 1)
    cv2.fillPoly(mask2, [p2], 1)

    intersection = np.logical_and(
        mask1,
        mask2
    ).sum()

    union = np.logical_or(
        mask1,
        mask2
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
    image_height
):

    objects = []

    if not label_path.exists():
        return objects

    with open(
        label_path,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            parts = line.strip().split()

            if len(parts) != 9:
                continue

            class_id = int(parts[0])

            coords = np.array(
                [
                    float(x)
                    for x in parts[1:]
                ],
                dtype=np.float32
            ).reshape(4, 2)

            coords[:, 0] *= image_width
            coords[:, 1] *= image_height

            objects.append({
                "class_id": class_id,
                "class_name": CLASS_NAMES[class_id],
                "polygon": coords.tolist()
            })

    return objects


# =========================================================
# GET PREDICTIONS
# =========================================================

def get_predictions(result):

    predictions = []

    if result.obb is None:
        return predictions

    class_ids = result.obb.cls.cpu().tolist()
    confidences = result.obb.conf.cpu().tolist()
    polygons = result.obb.xyxyxyxy.cpu().tolist()

    for class_id, confidence, polygon in zip(
        class_ids,
        confidences,
        polygons
    ):

        class_id = int(class_id)

        predictions.append({
            "class_id": class_id,
            "class_name": CLASS_NAMES[class_id],
            "confidence": float(confidence),
            "polygon": polygon
        })

    return predictions


# =========================================================
# MATCH OBJECTS
# =========================================================

def match_objects(
    ground_truths,
    predictions
):

    used_gt = set()
    matches = []

    predictions = sorted(
        predictions,
        key=lambda x: x["confidence"],
        reverse=True
    )

    for prediction in predictions:

        best_iou = 0.0
        best_gt_index = None

        for index, gt in enumerate(ground_truths):

            if index in used_gt:
                continue

            # Only same-class matches can be TP.
            if (
                prediction["class_id"]
                != gt["class_id"]
            ):
                continue

            iou = polygon_iou(
                prediction["polygon"],
                gt["polygon"]
            )

            if iou > best_iou:
                best_iou = iou
                best_gt_index = index

        if (
            best_gt_index is not None
            and best_iou >= IOU_THRESHOLD
        ):

            used_gt.add(best_gt_index)

            matches.append({
                "type": "TP",
                "predicted_class":
                    prediction["class_id"],
                "actual_class":
                    ground_truths[
                        best_gt_index
                    ]["class_id"],
                "iou": best_iou
            })

        else:

            # Prediction does not match a GT object.
            matches.append({
                "type": "FP",
                "predicted_class":
                    prediction["class_id"],
                "actual_class": 2,
                "iou": best_iou
            })

    # Remaining ground truths = FN
    for index, gt in enumerate(ground_truths):

        if index not in used_gt:

            matches.append({
                "type": "FN",
                "predicted_class": 2,
                "actual_class":
                    gt["class_id"],
                "iou": 0.0
            })

    return matches


# =========================================================
# MAIN
# =========================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("=" * 65)
    print("YOLOv8n-OBB CONFUSION MATRIX")
    print("=" * 65)

    print(f"Model      : {MODEL_PATH}")
    print(f"Dataset    : {DATASET_ROOT}")
    print(f"Confidence : {CONFIDENCE}")
    print(f"IoU        : {IOU_THRESHOLD}")
    print(f"Images     : {TEST_IMAGES}")
    print("=" * 65)

    model = YOLO(
        str(MODEL_PATH)
    )

    image_files = sorted(
        [
            p
            for p in TEST_IMAGES.iterdir()
            if p.is_file()
            and p.suffix.lower()
            in {
                ".jpg",
                ".jpeg",
                ".png",
                ".bmp",
                ".tif",
                ".tiff"
            }
        ]
    )

    # -----------------------------------------------------
    # Confusion matrix
    #
    # Rows    = Actual
    # Columns = Predicted
    #
    # 0 = gloves
    # 1 = no-gloves
    # 2 = background
    # -----------------------------------------------------

    matrix = np.zeros(
        (3, 3),
        dtype=np.int32
    )

    total_tp = 0
    total_fp = 0
    total_fn = 0

    per_class = {
        "gloves": {
            "TP": 0,
            "FP": 0,
            "FN": 0
        },
        "no-gloves": {
            "TP": 0,
            "FP": 0,
            "FN": 0
        }
    }

    print(
        f"\nAnalyzing "
        f"{len(image_files)} images..."
    )

    for image_index, image_path in enumerate(
        image_files,
        start=1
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
            height
        )

        result = model.predict(
            source=str(image_path),
            imgsz=IMAGE_SIZE,
            conf=CONFIDENCE,
            verbose=False
        )[0]

        predictions = get_predictions(
            result
        )

        matches = match_objects(
            ground_truths,
            predictions
        )

        for match in matches:

            actual = match["actual_class"]
            predicted = match["predicted_class"]

            matrix[
                actual,
                predicted
            ] += 1

            if match["type"] == "TP":

                total_tp += 1

                class_name = CLASS_NAMES[
                    actual
                ]

                per_class[
                    class_name
                ]["TP"] += 1

            elif match["type"] == "FP":

                total_fp += 1

                class_name = CLASS_NAMES[
                    predicted
                ]

                per_class[
                    class_name
                ]["FP"] += 1

            elif match["type"] == "FN":

                total_fn += 1

                class_name = CLASS_NAMES[
                    actual
                ]

                per_class[
                    class_name
                ]["FN"] += 1

        print(
            f"\rProcessed "
            f"{image_index}/{len(image_files)}",
            end=""
        )

    print("\n")

    # -----------------------------------------------------
    # Metrics
    # -----------------------------------------------------

    for class_name in CLASS_NAMES.values():

        values = per_class[
            class_name
        ]

        tp = values["TP"]
        fp = values["FP"]
        fn = values["FN"]

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0
        )

        values["precision"] = round(
            precision,
            4
        )

        values["recall"] = round(
            recall,
            4
        )

        values["f1"] = round(
            f1,
            4
        )

    # -----------------------------------------------------
    # Save JSON
    # -----------------------------------------------------

    report = {
        "model": str(MODEL_PATH),
        "dataset": str(DATASET_ROOT),
        "images": len(image_files),
        "confidence_threshold": CONFIDENCE,
        "iou_threshold": IOU_THRESHOLD,

        "class_order": [
            "gloves",
            "no-gloves",
            "background"
        ],

        "confusion_matrix": matrix.tolist(),

        "overall": {
            "TP": total_tp,
            "FP": total_fp,
            "FN": total_fn
        },

        "per_class": per_class
    }

    with open(
        JSON_OUTPUT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2
        )

    # -----------------------------------------------------
    # Plot
    # -----------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(
        matrix,
        interpolation="nearest"
    )

    ax.figure.colorbar(
        image,
        ax=ax
    )

    labels = [
        "gloves",
        "no-gloves",
        "background"
    ]

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted Class",
        ylabel="Actual Class",
        title=(
            "YOLOv8n-OBB Confusion Matrix "
            f"(Confidence = {CONFIDENCE})"
        )
    )

    threshold = matrix.max() / 2.0

    for i in range(matrix.shape[0]):

        for j in range(matrix.shape[1]):

            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color=(
                    "white"
                    if matrix[i, j] > threshold
                    else "black"
                ),
                fontsize=14
            )

    fig.tight_layout()

    fig.savefig(
        PNG_OUTPUT,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    # -----------------------------------------------------
    # Console output
    # -----------------------------------------------------

    print("=" * 65)
    print("CONFUSION MATRIX RESULTS")
    print("=" * 65)

    print("\nRows = Actual")
    print("Columns = Predicted\n")

    print(
        "                  "
        "Gloves   No-gloves   Background"
    )

    for i, label in enumerate(labels):

        print(
            f"{label:<18}"
            f"{matrix[i, 0]:>7}"
            f"{matrix[i, 1]:>12}"
            f"{matrix[i, 2]:>13}"
        )

    print("\nOverall:")
    print(f"TP : {total_tp}")
    print(f"FP : {total_fp}")
    print(f"FN : {total_fn}")

    print("\nPer class:")

    for class_name in CLASS_NAMES.values():

        values = per_class[
            class_name
        ]

        print(f"\n{class_name}")
        print(
            f"  Precision : "
            f"{values['precision']:.4f}"
        )
        print(
            f"  Recall    : "
            f"{values['recall']:.4f}"
        )
        print(
            f"  F1        : "
            f"{values['f1']:.4f}"
        )

    print("\nSaved:")
    print(f"JSON : {JSON_OUTPUT}")
    print(f"PNG  : {PNG_OUTPUT}")

    print("=" * 65)


if __name__ == "__main__":
    main()