from pathlib import Path
import argparse
import json

import cv2
import numpy as np
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_DATASET = Path(
    r"D:\submission\Gloves_BareHands_OBB_v2"
)
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "error_analysis"

CLASS_NAMES = {
    0: "gloves",
    1: "no-gloves",
}

IOU_THRESHOLD = 0.50
LOW_CONF_THRESHOLD = 0.50


def polygon_iou(poly1, poly2):
    """Calculate IoU between two polygons using rasterization."""

    poly1 = np.asarray(poly1, dtype=np.float32)
    poly2 = np.asarray(poly2, dtype=np.float32)

    min_x = int(
        max(
            0,
            np.floor(
                min(poly1[:, 0].min(), poly2[:, 0].min())
            ),
        )
    )

    min_y = int(
        max(
            0,
            np.floor(
                min(poly1[:, 1].min(), poly2[:, 1].min())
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

    a = np.zeros((height, width), dtype=np.uint8)
    b = np.zeros((height, width), dtype=np.uint8)

    p1 = np.round(
        poly1 - np.array([min_x, min_y])
    ).astype(np.int32)

    p2 = np.round(
        poly2 - np.array([min_x, min_y])
    ).astype(np.int32)

    cv2.fillPoly(a, [p1], 1)
    cv2.fillPoly(b, [p2], 1)

    intersection = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()

    if union == 0:
        return 0.0

    return float(intersection / union)


def load_ground_truth(label_path, image_width, image_height):
    """
    Read YOLO OBB labels.

    Format:
    class x1 y1 x2 y2 x3 y3 x4 y4

    Coordinates are normalized.
    """

    objects = []

    if not label_path.exists():
        return objects

    with open(label_path, "r", encoding="utf-8") as f:

        for line in f:

            parts = line.strip().split()

            if len(parts) != 9:
                continue

            cls = int(parts[0])

            coords = np.array(
                [float(x) for x in parts[1:]],
                dtype=np.float32,
            ).reshape(4, 2)

            coords[:, 0] *= image_width
            coords[:, 1] *= image_height

            objects.append(
                {
                    "class_id": cls,
                    "class_name": CLASS_NAMES.get(
                        cls,
                        str(cls),
                    ),
                    "polygon": coords.tolist(),
                }
            )

    return objects


def get_predictions(result):
    predictions = []

    if result.obb is None:
        return predictions

    class_ids = result.obb.cls.cpu().tolist()
    confidences = result.obb.conf.cpu().tolist()
    polygons = result.obb.xyxyxyxy.cpu().tolist()

    for cls, conf, polygon in zip(
        class_ids,
        confidences,
        polygons,
    ):

        cls = int(cls)

        predictions.append(
            {
                "class_id": cls,
                "class_name": CLASS_NAMES.get(
                    cls,
                    str(cls),
                ),
                "confidence": float(conf),
                "polygon": polygon,
            }
        )

    return predictions


def match_predictions(ground_truths, predictions):
    """
    Greedy class-aware matching using IoU >= 0.50.
    """

    matches = []
    used_gt = set()

    # Highest-confidence predictions first
    predictions = sorted(
        predictions,
        key=lambda x: x["confidence"],
        reverse=True,
    )

    for pred in predictions:

        best_iou = 0.0
        best_gt = None

        for i, gt in enumerate(ground_truths):

            if i in used_gt:
                continue

            if pred["class_id"] != gt["class_id"]:
                continue

            iou = polygon_iou(
                pred["polygon"],
                gt["polygon"],
            )

            if iou > best_iou:
                best_iou = iou
                best_gt = i

        if best_gt is not None and best_iou >= IOU_THRESHOLD:

            used_gt.add(best_gt)

            matches.append(
                {
                    "type": "TP",
                    "prediction": pred,
                    "ground_truth": ground_truths[best_gt],
                    "iou": best_iou,
                }
            )

        else:

            matches.append(
                {
                    "type": "FP",
                    "prediction": pred,
                    "iou": best_iou,
                }
            )

    # Remaining ground truths are false negatives
    for i, gt in enumerate(ground_truths):

        if i not in used_gt:

            matches.append(
                {
                    "type": "FN",
                    "ground_truth": gt,
                }
            )

    return matches


def draw_polygon(image, polygon, color, thickness=2):
    points = np.round(
        np.asarray(polygon)
    ).astype(np.int32)

    cv2.polylines(
        image,
        [points],
        True,
        color,
        thickness,
        cv2.LINE_AA,
    )


def save_error_image(
    image,
    matches,
    path,
):
    result = image.copy()

    for item in matches:

        if item["type"] == "TP":

            pred = item["prediction"]

            draw_polygon(
                result,
                pred["polygon"],
                (0, 200, 0),
                2,
            )

            text = (
                f"TP {pred['class_name']} "
                f"{pred['confidence']:.2f} "
                f"IoU {item['iou']:.2f}"
            )

            p = np.asarray(
                pred["polygon"]
            ).astype(int)

            x = int(p[:, 0].min())
            y = max(20, int(p[:, 1].min()))

            cv2.putText(
                result,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 200, 0),
                2,
                cv2.LINE_AA,
            )

        elif item["type"] == "FP":

            pred = item["prediction"]

            draw_polygon(
                result,
                pred["polygon"],
                (0, 0, 255),
                2,
            )

            text = (
                f"FP {pred['class_name']} "
                f"{pred['confidence']:.2f}"
            )

            p = np.asarray(
                pred["polygon"]
            ).astype(int)

            x = int(p[:, 0].min())
            y = max(20, int(p[:, 1].min()))

            cv2.putText(
                result,
                text,
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
                cv2.LINE_AA,
            )

        elif item["type"] == "FN":

            gt = item["ground_truth"]

            draw_polygon(
                result,
                gt["polygon"],
                (255, 0, 0),
                2,
            )

            p = np.asarray(
                gt["polygon"]
            ).astype(int)

            x = int(p[:, 0].min())
            y = max(20, int(p[:, 1].min()))

            cv2.putText(
                result,
                f"FN {gt['class_name']}",
                (x, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 0),
                2,
                cv2.LINE_AA,
            )

    cv2.imwrite(
        str(path),
        result,
    )


def main():

    parser = argparse.ArgumentParser(
        description="YOLO OBB error analysis"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    args = parser.parse_args()

    model = YOLO(str(args.model))

    test_images = (
        args.dataset / "test" / "images"
    )

    test_labels = (
        args.dataset / "test" / "labels"
    )

    fp_dir = args.output / "false_positives"
    fn_dir = args.output / "false_negatives"
    low_conf_dir = args.output / "low_confidence"

    fp_dir.mkdir(parents=True, exist_ok=True)
    fn_dir.mkdir(parents=True, exist_ok=True)
    low_conf_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "images": 0,
        "ground_truth_instances": 0,
        "predictions": 0,
        "true_positives": 0,
        "false_positives": 0,
        "false_negatives": 0,
        "low_confidence_predictions": 0,
        "per_class": {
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
        },
        "images_with_errors": [],
    }

    images = sorted(
        p for p in test_images.iterdir()
        if p.suffix.lower()
        in {".jpg", ".jpeg", ".png", ".bmp"}
    )

    for image_path in images:

        image = cv2.imread(
            str(image_path)
        )

        if image is None:
            continue

        h, w = image.shape[:2]

        label_path = (
            test_labels /
            f"{image_path.stem}.txt"
        )

        ground_truths = load_ground_truth(
            label_path,
            w,
            h,
        )

        results = model.predict(
            source=str(image_path),
            imgsz=640,
            conf=0.25,
            verbose=False,
        )

        predictions = get_predictions(
            results[0]
        )

        matches = match_predictions(
            ground_truths,
            predictions,
        )

        summary["images"] += 1
        summary["ground_truth_instances"] += len(
            ground_truths
        )
        summary["predictions"] += len(
            predictions
        )

        image_has_error = False

        for item in matches:

            if item["type"] == "TP":

                summary["true_positives"] += 1

                cls = item["prediction"][
                    "class_name"
                ]

                summary["per_class"][cls]["TP"] += 1

            elif item["type"] == "FP":

                summary["false_positives"] += 1
                image_has_error = True

                cls = item["prediction"][
                    "class_name"
                ]

                summary["per_class"][cls]["FP"] += 1

            elif item["type"] == "FN":

                summary["false_negatives"] += 1
                image_has_error = True

                cls = item["ground_truth"][
                    "class_name"
                ]

                summary["per_class"][cls]["FN"] += 1

        low_conf = [
            p for p in predictions
            if p["confidence"] < LOW_CONF_THRESHOLD
        ]

        if low_conf:

            summary[
                "low_confidence_predictions"
            ] += len(low_conf)

            save_error_image(
                image,
                matches,
                low_conf_dir /
                image_path.name,
            )

        if image_has_error:

            summary[
                "images_with_errors"
            ].append(
                image_path.name
            )

            save_error_image(
                image,
                matches,
                fn_dir /
                image_path.name,
            )

    # -----------------------------------------------------
    # Derived metrics
    # -----------------------------------------------------

    for cls in CLASS_NAMES.values():

        tp = summary["per_class"][cls]["TP"]
        fp = summary["per_class"][cls]["FP"]
        fn = summary["per_class"][cls]["FN"]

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

        summary["per_class"][cls][
            "precision"
        ] = round(precision, 4)

        summary["per_class"][cls][
            "recall"
        ] = round(recall, 4)

    with open(
        args.output / "error_analysis.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            summary,
            f,
            indent=2,
        )

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS")
    print("=" * 60)

    print(
        f"Images analyzed       : "
        f"{summary['images']}"
    )

    print(
        f"Ground-truth objects  : "
        f"{summary['ground_truth_instances']}"
    )

    print(
        f"Predictions            : "
        f"{summary['predictions']}"
    )

    print(
        f"True positives         : "
        f"{summary['true_positives']}"
    )

    print(
        f"False positives        : "
        f"{summary['false_positives']}"
    )

    print(
        f"False negatives        : "
        f"{summary['false_negatives']}"
    )

    print(
        f"Low-confidence preds   : "
        f"{summary['low_confidence_predictions']}"
    )

    print("\nPER CLASS")

    for cls in CLASS_NAMES.values():

        x = summary["per_class"][cls]

        print(f"\n{cls}")
        print(f"  TP        : {x['TP']}")
        print(f"  FP        : {x['FP']}")
        print(f"  FN        : {x['FN']}")
        print(
            f"  Precision : "
            f"{x['precision']:.4f}"
        )
        print(
            f"  Recall    : "
            f"{x['recall']:.4f}"
        )

    print("\nReports saved to:")
    print(args.output)
    print("=" * 60)


if __name__ == "__main__":
    main()