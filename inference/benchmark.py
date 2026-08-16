from pathlib import Path
import argparse
import time
import json
import statistics

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_MODEL = PROJECT_ROOT / "models" / "best.pt"
DEFAULT_INPUT = PROJECT_ROOT / "input"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "benchmark.json"


def get_images(source: Path):
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

    if source.is_file():
        return [source]

    if source.is_dir():
        images = [
            p for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in extensions
        ]

        if not images:
            raise FileNotFoundError(f"No images found in {source}")

        return sorted(images)

    raise FileNotFoundError(f"Input path not found: {source}")


def benchmark(model_path, input_path, output_path, imgsz=640, conf=0.35, warmup=3):
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    images = get_images(input_path)

    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("GLOVE & BARE-HAND DETECTION — BENCHMARK")
    print("=" * 60)
    print(f"Model      : {model_path}")
    print(f"Input      : {input_path}")
    print(f"Images     : {len(images)}")
    print(f"Image size : {imgsz}")
    print(f"Confidence : {conf}")
    print("=" * 60)

    model = YOLO(str(model_path))

    # -----------------------------------------------------
    # Warm-up
    # -----------------------------------------------------
    print(f"\nWarm-up: {warmup} runs...")

    warmup_image = str(images[0])

    for _ in range(warmup):
        model.predict(
            source=warmup_image,
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )

    # -----------------------------------------------------
    # Benchmark
    # -----------------------------------------------------
    total_times = []
    inference_times = []
    preprocess_times = []
    postprocess_times = []
    detection_counts = []

    print("\nBenchmarking...")

    for image in images:

        start = time.perf_counter()

        results = model.predict(
            source=str(image),
            imgsz=imgsz,
            conf=conf,
            verbose=False,
        )

        total_time = (time.perf_counter() - start) * 1000

        result = results[0]

        preprocess = float(
            result.speed.get("preprocess", 0)
        )

        inference = float(
            result.speed.get("inference", 0)
        )

        postprocess = float(
            result.speed.get("postprocess", 0)
        )

        detections = 0

        if result.obb is not None:
            detections = len(result.obb.conf)

        total_times.append(total_time)
        preprocess_times.append(preprocess)
        inference_times.append(inference)
        postprocess_times.append(postprocess)
        detection_counts.append(detections)

    # -----------------------------------------------------
    # Statistics
    # -----------------------------------------------------
    avg_total = statistics.mean(total_times)
    avg_preprocess = statistics.mean(preprocess_times)
    avg_inference = statistics.mean(inference_times)
    avg_postprocess = statistics.mean(postprocess_times)

    median_total = statistics.median(total_times)

    fps = 1000.0 / avg_total if avg_total > 0 else 0

    model_size_mb = model_path.stat().st_size / (1024 * 1024)

    # -----------------------------------------------------
    # Model information
    # -----------------------------------------------------
    try:
        parameters = sum(
            p.numel()
            for p in model.model.parameters()
        )
    except Exception:
        parameters = None

    # -----------------------------------------------------
    # Results
    # -----------------------------------------------------
    benchmark_result = {
        "model": str(model_path),
        "images_benchmarked": len(images),
        "image_size": imgsz,
        "confidence_threshold": conf,

        "model_size_mb": round(model_size_mb, 3),
        "parameters": parameters,

        "latency_ms": {
            "average_total": round(avg_total, 3),
            "median_total": round(median_total, 3),
            "preprocess": round(avg_preprocess, 3),
            "inference": round(avg_inference, 3),
            "postprocess": round(avg_postprocess, 3),
        },

        "performance": {
            "fps": round(fps, 3)
        },

        "detections": {
            "total": sum(detection_counts),
            "average_per_image": round(
                statistics.mean(detection_counts), 3
            )
        }
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            benchmark_result,
            f,
            indent=2
        )

    # -----------------------------------------------------
    # Console output
    # -----------------------------------------------------
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)

    print(f"Images tested       : {len(images)}")
    print(f"Model size          : {model_size_mb:.2f} MB")

    if parameters:
        print(f"Parameters          : {parameters:,}")

    print()
    print(f"Preprocess          : {avg_preprocess:.2f} ms")
    print(f"Inference           : {avg_inference:.2f} ms")
    print(f"Postprocess         : {avg_postprocess:.2f} ms")
    print(f"Total latency       : {avg_total:.2f} ms")
    print(f"Median latency      : {median_total:.2f} ms")
    print(f"FPS                 : {fps:.2f}")

    print()
    print(f"Total detections    : {sum(detection_counts)}")
    print(
        f"Avg detections/img  : "
        f"{statistics.mean(detection_counts):.2f}"
    )

    print()
    print(f"JSON report         : {output_path}")

    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark YOLOv8-OBB inference performance"
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT
    )

    parser.add_argument(
        "--imgsz",
        type=int,
        default=640
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.35
    )

    parser.add_argument(
        "--warmup",
        type=int,
        default=3
    )

    args = parser.parse_args()

    benchmark(
        model_path=args.model,
        input_path=args.input,
        output_path=args.output,
        imgsz=args.imgsz,
        conf=args.confidence,
        warmup=args.warmup
    )


if __name__ == "__main__":
    main()