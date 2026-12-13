import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from io import BytesIO
from collections import Counter
from pathlib import Path, PurePosixPath
from zipfile import ZipFile
from xml.etree import ElementTree


PROJECT = Path(__file__).resolve().parent
BASELINE = PROJECT / "weights" / "best.pt"
MANIFEST = PROJECT / "split_manifest_baseline.csv"
SPLIT_COUNTS = {"train": 1376, "val": 295, "test": 294}
METRIC_NAMES = ("precision", "recall", "mAP50", "mAP50-95")


def read_manifest():
    with MANIFEST.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    counts = Counter(row["split"] for row in rows)
    if counts != SPLIT_COUNTS or len({row["foto"] for row in rows}) != len(rows):
        raise ValueError(f"Manifest tidak sesuai dengan eksperimen awal: {counts}")
    split_by_hash = {}
    for row in rows:
        if row["split"] != split_by_hash.setdefault(row["sha256"], row["split"]):
            raise ValueError("Ada gambar identik di dua bagian berbeda.")
    return rows


def single_class_labels(source):
    boxes = []
    for line in source.decode("utf-8-sig").splitlines():
        if not line.strip():
            continue
        cls, x, y, w, h = line.split()
        if int(cls) not in {0, 1, 2}:
            raise ValueError(f"ID kelas tidak valid: {cls}")
        x, y, w, h = map(float, (x, y, w, h))
        if not all(map(math.isfinite, (x, y, w, h))) or w <= 0 or h <= 0:
            raise ValueError(f"Koordinat tidak valid: {line}")
        left, top, right, bottom = x - w / 2, y - h / 2, x + w / 2, y + h / 2
        if min(left, top) < -0.001 or max(right, bottom) > 1.001:
            raise ValueError(f"Kotak keluar dari gambar: {line}")
        left, top = max(0, left), max(0, top)
        right, bottom = min(1, right), min(1, bottom)
        if cls == "0":
            boxes.append(((left + right) / 2, (top + bottom) / 2, right - left, bottom - top))
    return list(dict.fromkeys(boxes))


def prepare_dataset(archive_path, work_dir):
    rows = read_manifest()
    dataset = work_dir / "dataset"
    for split in SPLIT_COUNTS:
        for kind in ("images", "labels"):
            (dataset / kind / split).mkdir(parents=True, exist_ok=True)

    box_counts = Counter()
    with ZipFile(archive_path) as archive:
        images, labels = {}, {}
        for name in archive.namelist():
            path = PurePosixPath(name)
            if "images" in path.parts and path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                if path.name in images:
                    raise ValueError(f"Nama gambar muncul dua kali dalam ZIP: {path.name}")
                images[path.name] = name
            if "labels-YOLO" in path.parts and path.suffix == ".txt":
                if path.stem in labels:
                    raise ValueError(f"Nama label muncul dua kali dalam ZIP: {path.stem}")
                labels[path.stem] = name
        for row in rows:
            name = row["foto"]
            stem = Path(name).stem
            split = row["split"]
            image = archive.read(images[name])
            if hashlib.sha256(image).hexdigest() != row["sha256"]:
                raise ValueError(f"Isi gambar berbeda dari manifest Colab: {name}")
            boxes = single_class_labels(archive.read(labels[stem]))
            if len(boxes) != int(row["objek_pothole"]):
                raise ValueError(f"Jumlah label berbeda dari manifest Colab: {name}")
            (dataset / "images" / split / name).write_bytes(image)
            content = "".join("0 " + " ".join(f"{v:.8f}" for v in box) + "\n" for box in boxes)
            (dataset / "labels" / split / (stem + ".txt")).write_text(content, encoding="utf-8")
            box_counts[split] += len(boxes)

    print(f"Gambar terverifikasi: {SPLIT_COUNTS}; kotak: {dict(box_counts)}", flush=True)
    return write_dataset_config(dataset)


def write_dataset_config(dataset):
    config = dataset / "data.yaml"
    config.write_text(
        f"path: {json.dumps(dataset.as_posix())}\n"
        "train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: pothole\n",
        encoding="utf-8",
    )
    return config


def fingerprint(content):
    from PIL import Image

    with Image.open(BytesIO(content)) as photo:
        pixels = photo.convert("L").resize((9, 8), Image.Resampling.BILINEAR).tobytes()
        width, height = photo.size
    dhash = 0
    for y in range(8):
        for x in range(8):
            offset = y * 9 + x
            dhash = (dhash << 1) | int(pixels[offset] > pixels[offset + 1])
    return dhash, width, height


def voc_boxes(xml, width, height):
    annotation = ElementTree.fromstring(xml)
    size = int(annotation.findtext("size/width")), int(annotation.findtext("size/height"))
    if size != (width, height):
        raise ValueError("Ukuran foto berbeda dari label XML.")
    boxes = []
    for item in annotation.findall("object"):
        if item.findtext("name", "").strip().lower() != "pothole":
            continue
        box = item.find("bndbox")
        left, upper, right, lower = (
            float(box.findtext(field)) for field in ("xmin", "ymin", "xmax", "ymax")
        )
        if not (0 <= left < right <= width and 0 <= upper < lower <= height):
            raise ValueError("Kotak XML di luar gambar atau kosong.")
        boxes.append(((left + right) / (2 * width), (upper + lower) / (2 * height),
                      (right - left) / width, (lower - upper) / height))
    return list(dict.fromkeys(boxes))


def augment_training(data, archive_path, work_dir):
    source_dataset = data.parent
    target = work_dir / "dataset_tambahan"
    if target.exists():
        raise FileExistsError(f"Gunakan direktori percobaan baru: {target}")
    shutil.copytree(source_dataset, target, ignore=shutil.ignore_patterns("*.cache*"))

    manifest = read_manifest()
    known_hashes = {row["sha256"] for row in manifest}
    known_visuals = {
        fingerprint((source_dataset / "images" / row["split"] / row["foto"]).read_bytes())[0]
        for row in manifest
    }
    reasons = Counter()
    report = []
    with ZipFile(archive_path) as archive:
        partitions = json.loads(archive.read("splits.json"))
        train = set(partitions["train"])
        if train.intersection(partitions["test"]):
            raise ValueError("Split sumber tambahan beririsan.")
        for xml_file in sorted(train):
            stem = PurePosixPath(xml_file).stem
            image = archive.read(f"annotated-images/{stem}.jpg")
            sha = hashlib.sha256(image).hexdigest()
            visual, width, height = fingerprint(image)
            if sha in known_hashes or any((visual ^ other).bit_count() <= 3 for other in known_visuals):
                reasons["duplikat_atau_mirip"] += 1
                continue
            try:
                boxes = voc_boxes(archive.read(f"annotated-images/{stem}.xml"), width, height)
            except (ValueError, TypeError, AttributeError):
                reasons["kotak_tidak_valid"] += 1
                continue
            if not boxes:
                reasons["tanpa_kotak"] += 1
                continue
            name = f"chitholian_{stem}"
            (target / "images" / "train" / f"{name}.jpg").write_bytes(image)
            content = "".join("0 " + " ".join(f"{v:.8f}" for v in box) + "\n" for box in boxes)
            (target / "labels" / "train" / f"{name}.txt").write_text(content, encoding="utf-8")
            known_hashes.add(sha)
            known_visuals.add(visual)
            report.append({"foto": name + ".jpg", "sha256": sha, "objek_pothole": len(boxes)})
    if not report:
        raise ValueError("Tidak ada gambar tambahan yang lolos audit.")
    audit = {
        "source": "https://www.kaggle.com/datasets/chitholian/annotated-potholes-dataset",
        "train_source": len(train), "train_ditambahkan": len(report),
        "kotak_ditambahkan": sum(row["objek_pothole"] for row in report),
        "dikeluarkan": dict(reasons), "gambar": report,
    }
    (work_dir / "audit_tambahan.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print({key: value for key, value in audit.items() if key != "gambar"}, flush=True)
    return write_dataset_config(target)


def add_small_pothole_crops(data, work_dir):
    from PIL import Image

    source = data.parent
    target = work_dir / "dataset_crop"
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("*.cache*"))
    rng = random.Random(42)
    used = set()
    crops = []
    for row in read_manifest():
        if row["split"] != "train" or not int(row["objek_pothole"]) or row["sha256"] in used:
            continue
        used.add(row["sha256"])
        photo = source / "images" / "train" / row["foto"]
        label = source / "labels" / "train" / f"{photo.stem}.txt"
        with Image.open(photo) as image:
            width, height = image.size
            boxes = []
            for _, x, y, w, h in (map(float, line.split()) for line in label.read_text().splitlines()):
                boxes.append(((x - w/2)*width, (y - h/2)*height,
                              (x + w/2)*width, (y + h/2)*height))
            small = [b for b in boxes if min(b[2] - b[0], b[3] - b[1]) < 16]
            if not small:
                continue
            x0, y0, x1, y1 = rng.choice(small)
            crop_w, crop_h = round(width * 0.64), round(height * 0.64)
            left = round((x0 + x1 - crop_w) / 2 + rng.uniform(-0.17, 0.17) * crop_w)
            top = round((y0 + y1 - crop_h) / 2 + rng.uniform(-0.17, 0.17) * crop_h)
            left = max(0, min(left, width - crop_w))
            top = max(0, min(top, height - crop_h))
            right, bottom = left + crop_w, top + crop_h
            if not (left <= x0 < x1 <= right and top <= y0 < y1 <= bottom):
                continue

            cropped_boxes = []
            for a, b, c, d in boxes:
                x_lo, x_hi = max(left, a), min(right, c)
                y_lo, y_hi = max(top, b), min(bottom, d)
                area = max(0, x_hi-x_lo) * max(0, y_hi-y_lo)
                if area == 0:
                    continue
                if area < (c-a) * (d-b) * 0.55:
                    break
                cropped_boxes.append(((x_lo+x_hi-2*left)/(2*crop_w),
                                      (y_lo+y_hi-2*top)/(2*crop_h),
                                      (x_hi-x_lo)/crop_w, (y_hi-y_lo)/crop_h))
            else:
                stem = "crop_" + photo.stem
                image.crop((left, top, right, bottom)).convert("RGB").save(
                    target / "images" / "train" / f"{stem}.jpg", quality=95
                )
                content = "".join("0 " + " ".join(f"{v:.8f}" for v in box) + "\n"
                                  for box in cropped_boxes)
                (target / "labels" / "train" / f"{stem}.txt").write_text(content, encoding="utf-8")
                crops.append({"foto_asal": photo.name, "foto_crop": stem + ".jpg",
                              "kotak_crop": len(cropped_boxes)})

    if not crops:
        raise ValueError("Tidak ada potongan lubang kecil yang dapat dibuat.")
    (work_dir / "audit_crop.json").write_text(json.dumps(crops, indent=2), encoding="utf-8")
    print(f"Foto tambahan dari potongan latih: {len(crops)}", flush=True)
    return write_dataset_config(target)


def evaluate(weights, data, device, imgsz, split, output, name, augment=False):
    from ultralytics import YOLO

    result = YOLO(str(weights)).val(
        data=str(data), split=split, imgsz=imgsz, batch=8, device=device,
        workers=0, plots=False, project=str(output), name=name, exist_ok=True,
        augment=augment,
    )
    metrics = dict(zip(METRIC_NAMES, map(float, result.box.mean_results())))
    reading = {"weights": str(weights), "imgsz": imgsz, "split": split,
               "augment": augment, **metrics}
    print(json.dumps(reading), flush=True)
    return reading


def save_results(output, rows):
    (output / "evaluasi.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


def run_experiment(data, work_dir, device, epochs, batch, train_size, finish, starting_weights,
                   lr, patience, candidates):
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(4)
    if device != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA belum tersedia di lingkungan PyTorch ini.")
    if device != "cpu":
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

    output = work_dir / "evaluasi"
    output.mkdir(parents=True, exist_ok=True)
    history = [evaluate(BASELINE, data, device, size, "val", output, f"baseline_val_{size}")
               for size in (640, 832)]
    history.append(evaluate(BASELINE, data, device, 832, "val", output,
                            "baseline_val_tta", augment=True))
    for i, candidate in enumerate(candidates):
        for augment in (False, True):
            history.append(evaluate(candidate, data, device, 832, "val", output,
                                    f"candidate_{i}_{int(augment)}", augment=augment))

    save_results(output, history)
    if epochs:
        model = YOLO(str(starting_weights))
        best_map50 = -1.0
        map50_checkpoint = work_dir / "finetune" / "weights" / "best_map50.pt"

        def save_best_map50(trainer):
            nonlocal best_map50
            map50 = trainer.metrics.get("metrics/mAP50(B)")
            if map50 is not None and map50 > best_map50:
                shutil.copyfile(trainer.last, map50_checkpoint)
                best_map50 = map50

        model.add_callback("on_model_save", save_best_map50)
        model.train(
            data=str(data), imgsz=train_size, device=device, epochs=epochs, batch=batch,
            workers=0, patience=patience, seed=42, deterministic=True,
            amp="bf16" if device != "cpu" and torch.cuda.is_bf16_supported() else device != "cpu",
            optimizer="AdamW", lr0=lr, lrf=0.15, cos_lr=True, warmup_epochs=1,
            hsv_h=0.01, hsv_s=0.20, hsv_v=0.22, translate=0.05, scale=0.20,
            fliplr=0.5, mosaic=0.20, close_mosaic=5,
            project=str(work_dir), name="finetune", exist_ok=False,
            save=True, save_period=5, plots=False,
        )
        candidate = map50_checkpoint
        for size in dict.fromkeys((train_size, 832)):
            for augment in (False, True):
                history.append(evaluate(candidate, data, device, size, "val", output,
                                        f"finetune_val_{size}_{int(augment)}", augment=augment))
        save_results(output, history)
    if finish:
        winner = max(history, key=lambda row: (row["mAP50"], row["mAP50-95"]))
        history.append(evaluate(
            winner["weights"], data, device, winner["imgsz"], "test", output,
            "selected_test", augment=winner["augment"]
        ))
        save_results(output, history)


def main():
    parser = argparse.ArgumentParser(description="Eksperimen perbaikan YOLOv8n pada pembagian Colab.")
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--extra-archive", type=Path)
    parser.add_argument("--crop-small", action="store_true")
    parser.add_argument("--starting-weights", type=Path, default=BASELINE)
    parser.add_argument("--lr", type=float, default=0.0008)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--candidate", type=Path, action="append", default=[])
    parser.add_argument("--device", default="0")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--imgsz", type=int, default=832)
    parser.add_argument("--final-test", action="store_true")
    args = parser.parse_args()
    work_dir = args.work_dir.resolve()
    if args.archive is None and args.data is None:
        parser.error("Sediakan --archive atau --data.")
    data = args.data.resolve() if args.data else prepare_dataset(args.archive, work_dir)
    if args.extra_archive:
        work_dir.mkdir(parents=True, exist_ok=True)
        data = augment_training(data, args.extra_archive, work_dir)
    if args.crop_small:
        work_dir.mkdir(parents=True, exist_ok=True)
        data = add_small_pothole_crops(data, work_dir)
    if not args.prepare_only:
        run_experiment(data, work_dir, args.device, args.epochs, args.batch, args.imgsz,
                       args.final_test, args.starting_weights, args.lr, args.patience, args.candidate)


if __name__ == "__main__":
    main()
