from __future__ import annotations

import json
import os
import random
import shutil
from pathlib import Path

import pandas as pd
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent

CONFIG = {
    "root": ROOT,

    # ── Images ───────────────────────────────────────────────────────────────
    "val_images_candidates": [
        ROOT / "bdd100k_images_100k" / "100k" / "val",
        ROOT / "bdd100k_images_100k" / "val",
        ROOT / "bdd100k_images_100k" / "bdd100k" / "images" / "100k" / "val",
        ROOT / "bdd100k" / "images" / "100k" / "val",
    ],

    # ── Labels: per-image JSON directory ─────────────────────────────────────
    # Each .json file follows the BDD100K "frames" schema:
    #   { "name": "xxxx", "frames": [{ "objects": [{category, box2d, ...}] }],
    #     "attributes": { "weather": "...", ... } }
    "val_label_dir_candidates": [
        ROOT / "bdd100k_labels" / "100k" / "val",
        ROOT / "bdd100k_det_20_labels" / "val",
        ROOT / "bdd100k_labels" / "labels" / "100k" / "val",
        ROOT / "bdd100k_labels" / "bdd100k" / "labels" / "100k" / "val",
    ],

    "yolo_labels_dir": ROOT / "yolo_labels" / "val",
    "tmp_dir":         ROOT / "tmp",
    "results_csv":     ROOT / "baseline_results.csv",

    "img_width":  1280,
    "img_height":  720,

    "classes": [
        "pedestrian", "rider", "car", "truck", "bus", "train",
        "motorcycle", "bicycle", "traffic light", "traffic sign",
    ],

    "models": ["yolov8n.pt", "yolov8l.pt"],
    "imgsz": 640,

    "subset_fraction":        0.2,
    "min_images_per_weather": 200,
    "max_images_per_weather": 800,
    "random_seed":             42,
}

# ── Detection classes we care about (BDD100K "frames" schema category names) ─
# These map exactly to CONFIG["classes"] above.
BDD_DET_CLASSES = set(CONFIG["classes"])


# ── Path helpers ──────────────────────────────────────────────────────────────

def resolve_existing_path(candidates: list[Path], label: str) -> Path:
    for p in candidates:
        if p.exists():
            return p
    tried = "\n".join(f"  {p}" for p in candidates)
    raise FileNotFoundError(f"{label} not found. Tried:\n{tried}")


def safe_slug(text: str) -> str:
    slug = "".join(c.lower() if c.isalnum() else "_" for c in text.strip()).strip("_")
    return slug or "undefined"


# ── Label loading: BDD100K "frames" schema ────────────────────────────────────

def load_bdd_per_image_labels(label_dir: Path) -> list[dict]:
    """
    Read every *.json in label_dir.

    Supported schemas
    -----------------
    A) BDD100K "frames" schema (your files):
       {
         "name": "xxxx",                         # no extension
         "frames": [{"objects": [{category, box2d, ...}]}],
         "attributes": {"weather": "...", ...}
       }

    B) BDD100K "det_20" flat schema (consolidated det_val.json entries):
       {
         "name": "xxxx.jpg",
         "labels": [{category, box2d, ...}],
         "attributes": {"weather": "...", ...}
       }

    Both are normalised into the same output list so the rest of the
    pipeline is schema-agnostic.
    """
    json_files = sorted(label_dir.glob("*.json"))
    if not json_files:
        raise FileNotFoundError(f"No .json files found in:\n  {label_dir}")

    records: list[dict] = []
    errors = 0

    for jf in json_files:
        try:
            with jf.open("r", encoding="utf-8") as fh:
                raw = json.load(fh)

            # Handle list-wrapped single records
            if isinstance(raw, list):
                items = raw
            else:
                items = [raw]

            for item in items:
                if not isinstance(item, dict):
                    continue

                # ── Normalise name → always bare stem (no extension) ──────────
                raw_name = item.get("name") or jf.stem
                name_stem = Path(raw_name).stem   # strips .jpg if present

                # ── Normalise attributes ──────────────────────────────────────
                attributes = item.get("attributes") or {}

                # ── Extract bounding boxes ────────────────────────────────────
                #
                # Schema A: frames[0].objects  (your actual files)
                # Schema B: labels             (det_20 consolidated format)
                #
                if "frames" in item:
                    # Schema A — iterate over all frames (usually just one for val)
                    raw_labels = []
                    for frame in item.get("frames") or []:
                        for obj in frame.get("objects") or []:
                            raw_labels.append(obj)
                else:
                    # Schema B
                    raw_labels = item.get("labels") or []

                # ── Emit a normalised record ──────────────────────────────────
                records.append({
                    "name":       name_stem,        # stem only, no ext
                    "attributes": attributes,
                    "labels":     raw_labels,        # list of {category, box2d, ...}
                })

        except Exception:
            errors += 1

    if errors:
        print(f"[WARN] Skipped {errors} unreadable JSON files in {label_dir}")
    print(f"[INFO] Loaded {len(records):,} records from {len(json_files):,} JSON files")
    return records


# ── BDD → YOLO conversion ─────────────────────────────────────────────────────

def parse_bdd_val(
    records:     list[dict],
    class_to_id: dict[str, int],
    img_width:   int,
    img_height:  int,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """
    Returns
    -------
    weather_to_names     : {weather_str: [image_stem, …]}
    label_lines_by_image : {image_stem:  [yolo_line, …]}
    """
    weather_to_names:     dict[str, list[str]] = {}
    label_lines_by_image: dict[str, list[str]] = {}

    for item in records:
        name = item.get("name")           # already a bare stem
        if not name:
            continue

        attributes = item.get("attributes") or {}
        weather    = str(attributes.get("weather") or "undefined").strip() or "undefined"
        weather_to_names.setdefault(weather, []).append(name)

        yolo_lines: list[str] = []
        for lbl in item.get("labels") or []:
            category = lbl.get("category")
            if category not in class_to_id:
                continue                  # skip lane/area/other non-detection labels
            box = lbl.get("box2d")
            if not box:
                continue
            try:
                x1 = float(box["x1"]); y1 = float(box["y1"])
                x2 = float(box["x2"]); y2 = float(box["y2"])
            except (KeyError, TypeError, ValueError):
                continue

            x1 = max(0.0, min(x1, img_width));  x2 = max(0.0, min(x2, img_width))
            y1 = max(0.0, min(y1, img_height)); y2 = max(0.0, min(y2, img_height))
            bw = x2 - x1;  bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue

            cx = (x1 + bw / 2.0) / img_width
            cy = (y1 + bh / 2.0) / img_height
            cls_id = class_to_id[category]
            yolo_lines.append(
                f"{cls_id} {cx:.6f} {cy:.6f} {bw / img_width:.6f} {bh / img_height:.6f}"
            )

        label_lines_by_image[name] = yolo_lines

    return weather_to_names, label_lines_by_image


def write_yolo_labels(
    label_dir:            Path,
    label_lines_by_image: dict[str, list[str]],
) -> None:
    label_dir.mkdir(parents=True, exist_ok=True)
    for stem, lines in label_lines_by_image.items():
        label_path = label_dir / (stem + ".txt")
        content = "\n".join(lines)
        if content:
            content += "\n"
        label_path.write_text(content, encoding="utf-8")


# ── Dataset assembly ──────────────────────────────────────────────────────────

def link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def build_weather_image_paths(
    weather_to_names: dict[str, list[str]],
    images_dir:       Path,
) -> dict[str, list[Path]]:
    """
    Match label stems → actual image files on disk.
    Uses a stem→path index so extension mismatches don't matter.
    """
    print(f"[INFO] Scanning images directory: {images_dir}")
    stem_to_path: dict[str, Path] = {}
    for img in images_dir.iterdir():
        if img.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            stem_to_path[img.stem] = img
    print(f"[INFO] Found {len(stem_to_path):,} images on disk")

    result:  dict[str, list[Path]] = {}
    missing = 0
    for weather, names in weather_to_names.items():
        paths: list[Path] = []
        for name in names:
            stem = Path(name).stem
            if stem in stem_to_path:
                paths.append(stem_to_path[stem])
            else:
                missing += 1
        result[weather] = paths

    if missing:
        print(f"[WARN] {missing:,} label entries had no matching image on disk")
    return result


def subsample_weather_paths(
    weather_to_paths: dict[str, list[Path]],
    fraction:  float,
    min_count: int,
    max_count: int,
    seed:      int,
) -> dict[str, list[Path]]:
    rng     = random.Random(seed)
    sampled: dict[str, list[Path]] = {}
    for weather, paths in weather_to_paths.items():
        if not paths:
            sampled[weather] = []
            continue
        target = int(len(paths) * fraction) if fraction > 0 else len(paths)
        target = max(min_count, min(max_count, target, len(paths)))
        sampled[weather] = paths if target >= len(paths) else rng.sample(paths, target)
    return sampled


def prepare_weather_dataset(
    weather_dir:  Path,
    image_paths:  list[Path],
    labels_dir:   Path,
) -> list[Path]:
    img_dst_dir = weather_dir / "images" / "val"
    lbl_dst_dir = weather_dir / "labels" / "val"
    img_dst_dir.mkdir(parents=True, exist_ok=True)
    lbl_dst_dir.mkdir(parents=True, exist_ok=True)

    linked: list[Path] = []
    for img in image_paths:
        dst = img_dst_dir / img.name
        link_or_copy(img, dst)
        linked.append(dst)

        lbl_name = img.stem + ".txt"
        lbl_src  = labels_dir / lbl_name
        if lbl_src.exists():
            link_or_copy(lbl_src, lbl_dst_dir / lbl_name)
        else:
            (lbl_dst_dir / lbl_name).write_text("", encoding="utf-8")

    return linked


def build_dataset_yaml(
    yaml_path:   Path,
    images_dir:  Path,        # absolute path to the weather's images/val/ folder
    class_names: list[str],
) -> None:
    """
    Write a YOLO dataset YAML.

    Ultralytics ≥ 8.x requires both 'train' and 'val' keys.
    We point both at the same val-images folder so no training data is needed
    while satisfying the schema validator.
    """
    data = {
        "path":  str(yaml_path.parent),        # dataset root
        "train": str(images_dir),              # required by ultralytics; reuse val dir
        "val":   str(images_dir),              # actual evaluation split
        "nc":    len(class_names),
        "names": class_names,
    }
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False)


def _resolve_model(name: str) -> str:
    local = ROOT / name
    return str(local) if local.exists() else name


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    # 1. Locate images dir
    val_images_dir = resolve_existing_path(
        CONFIG["val_images_candidates"], "val images directory"
    )
    print(f"[INFO] Val images  : {val_images_dir}")

    # 2. Locate + load per-image JSON labels
    val_label_dir = resolve_existing_path(
        CONFIG["val_label_dir_candidates"], "val label JSON directory"
    )
    print(f"[INFO] Val labels  : {val_label_dir}")
    records = load_bdd_per_image_labels(val_label_dir)

# 3. Parse to YOLO format (Modified for Pretrained COCO mapping)
    
    # Map BDD100K labels to their exact Pretrained COCO dataset IDs
    class_to_id = {
        "pedestrian": 0,      # COCO: person
        "rider": 0,           # COCO: person (a rider is a person)
        "bicycle": 1,         # COCO: bicycle
        "car": 2,             # COCO: car
        "motorcycle": 3,      # COCO: motorcycle
        "bus": 5,             # COCO: bus
        "train": 6,           # COCO: train
        "truck": 7,           # COCO: truck
        "traffic light": 9,   # COCO: traffic light
        "traffic sign": 11,   # COCO: stop sign (closest match to generic traffic sign)
    }

    # Pretrained YOLO models expect all 80 COCO classes in the data.yaml file 
    # to align its evaluation metrics correctly.
    class_names = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
        "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
        "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
        "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
        "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",
        "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop",
        "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
        "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
    ]

    weather_to_names, label_lines_by_image = parse_bdd_val(
        records, class_to_id, CONFIG["img_width"], CONFIG["img_height"]
    )

    labels_dir = CONFIG["yolo_labels_dir"]
    write_yolo_labels(labels_dir, label_lines_by_image)
    print(f"[INFO] YOLO labels written : {labels_dir}  ({len(label_lines_by_image):,} files)")

    # 4. Build + sample weather buckets
    weather_to_paths = build_weather_image_paths(weather_to_names, val_images_dir)
    weather_to_paths = subsample_weather_paths(
        weather_to_paths,
        CONFIG["subset_fraction"],
        CONFIG["min_images_per_weather"],
        CONFIG["max_images_per_weather"],
        CONFIG["random_seed"],
    )

    print("\n[INFO] Weather bucket sizes after sampling:")
    for w in sorted(weather_to_paths):
        print(f"  {w:<22s} {len(weather_to_paths[w]):>5,} images")

    # 5. Load models
    models = {Path(n).stem: YOLO(_resolve_model(n)) for n in CONFIG["models"]}

    # 6. Evaluate per weather
    tmp_dir = CONFIG["tmp_dir"]
    tmp_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []

    for weather in sorted(weather_to_paths):
        image_paths  = weather_to_paths[weather]
        weather_slug = safe_slug(weather)
        weather_dir  = tmp_dir / f"weather_{weather_slug}"

        try:
            if not image_paths:
                raise ValueError("No images available for this weather condition")

            linked     = prepare_weather_dataset(weather_dir, image_paths, labels_dir)
            images_val = weather_dir / "images" / "val"   # absolute dir used in YAML

            yaml_path  = weather_dir / f"data_{weather_slug}.yaml"
            build_dataset_yaml(yaml_path, images_val, class_names)

            for model_name, model in models.items():
                print(f"\n[RUN] model={model_name}  weather={weather}  images={len(linked)}")
                try:
                    metrics = model.val(
                        data=str(yaml_path),
                        imgsz=CONFIG["imgsz"],
                        verbose=False,
                        plots=False,
                    )
                    results.append({
                        "Model":        model_name,
                        "Weather":      weather,
                        "mAP@0.5":      float(metrics.box.map50),
                        "mAP@0.5:0.95": float(metrics.box.map),
                        "Precision":    float(metrics.box.mp),
                        "Recall":       float(metrics.box.mr),
                    })
                except Exception as exc:
                    print(f"[WARN] Evaluation failed: {exc}")
                    results.append({
                        "Model":        model_name,
                        "Weather":      weather,
                        "mAP@0.5":      float("nan"),
                        "mAP@0.5:0.95": float("nan"),
                        "Precision":    float("nan"),
                        "Recall":       float("nan"),
                    })

        except Exception as exc:
            print(f"[WARN] Setup failed for weather='{weather}': {exc}")
            for model_name in models:
                results.append({
                    "Model":        model_name,
                    "Weather":      weather,
                    "mAP@0.5":      float("nan"),
                    "mAP@0.5:0.95": float("nan"),
                    "Precision":    float("nan"),
                    "Recall":       float("nan"),
                })
        finally:
            if weather_dir.exists():
                shutil.rmtree(weather_dir, ignore_errors=True)

    # 7. Save results
    df = pd.DataFrame(
        results,
        columns=["Model", "Weather", "mAP@0.5", "mAP@0.5:0.95", "Precision", "Recall"],
    )
    print("\n" + "=" * 70)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    df.to_csv(CONFIG["results_csv"], index=False)
    print(f"\n[INFO] Results saved to: {CONFIG['results_csv']}")

    try:
        if tmp_dir.exists() and not any(tmp_dir.iterdir()):
            tmp_dir.rmdir()
    except OSError:
        pass


if __name__ == "__main__":
    main()