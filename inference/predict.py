from pathlib import Path
import argparse
import json

from ultralytics import YOLO


# ---------------------------------------------------------
# Paths
# ---------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_INPUT = PROJECT_ROOT / "input"
DEFAULT_OUTPUT = PROJECT_ROOT / "output"
DEFAULT_RESULTS = PROJECT_ROOT / "results" / "predictions.json"


# ---------------------------------------------------------
# Supported image formats
# ---------------------------------------------------------
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


def get_image_files(source: Path):
    """Return image files from a single image or directory."""

    if source.is_file():
        if source.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image format: {source}")
        return [source]

    if source.is_dir():
        files = [
            p for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]

        if not files:
            raise FileNotFoundError(
                f"No supported images found in: {source}"
            )

        return sorted(files)

    raise FileNotFoundError(f"Input path does not exist: {source}")


def run_inference(
    model_path: Path,
    input_path: Path,
    output_dir: Path,
    json_path: Path,
    confidence: float = 0.25,
    imgsz: int = 640,
):
    """Run YOLO OBB inference and save annotated images + JSON."""

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found:\n{model_path}"
        )

    images = get_image_files(input_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GLOVE & BARE-HAND DETECTION")
    print("=" * 60)
    print(f"Model      : {model_path}")
    print(f"Input      : {input_path}")
    print(f"Images     : {len(images)}")
    print(f"Confidence : {confidence}")
    print(f"Image size : {imgsz}")
    print("=" * 60)

    # Load trained YOLOv8n-OBB model
    model = YOLO(str(model_path))

    all_results = []

    for image_path in images:

        results = model.predict(
            source=str(image_path),
            imgsz=imgsz,
            conf=confidence,
            verbose=False,
        )

        result = results[0]

        # Save annotated image
        output_image = output_dir / image_path.name
        result.save(str(output_image))

        detections = []

        if result.obb is not None:

            obb = result.obb

            class_ids = obb.cls.cpu().tolist()
            confidences = obb.conf.cpu().tolist()
            polygons = obb.xyxyxyxy.cpu().tolist()
            rotated_boxes = obb.xywhr.cpu().tolist()

            for class_id, conf, polygon, xywhr in zip(
                class_ids,
                confidences,
                polygons,
                rotated_boxes,
            ):

                class_id = int(class_id)

                class_name = result.names.get(
                    class_id,
                    str(class_id)
                )

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(float(conf), 6),
                        "obb": {
                            "center_x": round(float(xywhr[0]), 2),
                            "center_y": round(float(xywhr[1]), 2),
                            "width": round(float(xywhr[2]), 2),
                            "height": round(float(xywhr[3]), 2),
                            "angle_radians": round(float(xywhr[4]), 6),
                        },
                        "polygon": [
                            [
                                round(float(point[0]), 2),
                                round(float(point[1]), 2),
                            ]
                            for point in polygon
                        ],
                    }
                )

        image_result = {
            "filename": image_path.name,
            "detections": detections,
            "detection_count": len(detections),
            "speed_ms": {
                "preprocess": round(
                    float(result.speed.get("preprocess", 0)), 3
                ),
                "inference": round(
                    float(result.speed.get("inference", 0)), 3
                ),
                "postprocess": round(
                    float(result.speed.get("postprocess", 0)), 3
                ),
            },
        }

        all_results.append(image_result)

        print(f"\nProcessing: {image_path.name}")
        print(f"  Detections: {len(detections)}")

        for detection in detections:
            print(
                f"    {detection['class_name']}: "
                f"{detection['confidence']:.4f}"
            )

    # Save JSON
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            {
                "model": str(model_path),
                "confidence_threshold": confidence,
                "image_size": imgsz,
                "images_processed": len(images),
                "results": all_results,
            },
            file,
            indent=2,
        )

    print("\n" + "=" * 60)
    print("INFERENCE COMPLETED")
    print("=" * 60)
    print(f"Images processed : {len(images)}")
    print(f"Annotated output : {output_dir}")
    print(f"JSON results     : {json_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Glove & Bare-Hand OBB Detection"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL,
        help="Path to trained YOLO OBB model",
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Input image or directory",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Directory for annotated images",
    )

    parser.add_argument(
        "--json",
        type=Path,
        default=DEFAULT_RESULTS,
        help="JSON output path",
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35,
        help="Confidence threshold",
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size",
    )

    args = parser.parse_args()

    run_inference(
        model_path=args.model,
        input_path=args.input,
        output_dir=args.output,
        json_path=args.json,
        confidence=args.confidence,
        imgsz=args.imgsz,
    )


if __name__ == "__main__":
    main()