import argparse
import csv
import hashlib
import json
import math
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


ROOT = Path(r"C:\Users\LENOVO\OneDrive\Dokumen\Kuliah Willy\Semester 5\COMVIS\UAS\dataset")
MANIFEST = Path(__file__).with_name("split_manifest_baseline.csv")
PARTS = {"train": "training", "val": "validation", "test": "testing"}


@dataclass
class Photo:
    path: Path
    source: str
    old_split: str
    sha256: str
    pixels: str
    dhash: int
    phash: int
    flip_dhash: int
    flip_phash: int
    boxes: tuple
    width: int
    height: int
    clipped: int
    duplicate_boxes: int
    split: str = ""
    status: str = "dipakai"
    match: str = ""


def bits(values):
    return int.from_bytes(np.packbits(values).tobytes(), "big")


def hashes(image):
    gray = image.convert("L")
    gradient = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS))
    cosine = cv2.dct(np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32))[:8, :8]
    return bits(gradient[:, 1:] > gradient[:, :-1]), bits(cosine > np.median(cosine.flat[1:]))


def read_labels(path, allowed, tolerance):
    boxes, clipped, duplicates = [], 0, 0
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, cx, cy, w, h = line.split()
            cls = int(cls)
            cx, cy, w, h = map(float, (cx, cy, w, h))
            if cls not in allowed or not all(map(math.isfinite, (cx, cy, w, h))) or min(w, h) <= 0:
                raise ValueError("kelas, ukuran, atau angka tidak valid")
            l, t, r, b = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            if min(l, t) < -tolerance or max(r, b) > 1 + tolerance:
                raise ValueError("kotak keluar batas gambar")
            l0, t0, r0, b0 = max(0, l), max(0, t), min(1, r), min(1, b)
            if l0 >= r0 or t0 >= b0:
                raise ValueError("kotak kosong")
            if cls == 0:
                clipped += max(abs(l0-l), abs(t0-t), abs(r0-r), abs(b0-b)) > 1e-9
                box = ((l0+r0)/2, (t0+b0)/2, r0-l0, b0-t0)
                if box in boxes:
                    duplicates += 1
                else:
                    boxes.append(box)
        except ValueError as error:
            raise ValueError(f"baris {number}: {error}") from error
    return tuple(boxes), clipped, duplicates


def inspect_dataset(source, name, manifest, errors):
    is_road = name == "road_damage"
    folders = [(source, "", "labels-YOLO")] if is_road else (
        [(source / "train", "train", "labels"), (source / "valid", "valid", "labels")]
    )
    photos = []
    for folder, old_split, labels in folders:
        images = sorted((folder / "images").glob("*.jpg"))
        label_paths = {f.stem: f for f in (folder / labels).glob("*.txt")}
        if len(label_paths) != len(images) or set(label_paths) != {f.stem for f in images}:
            raise ValueError(f"Nama file gambar dan label tidak berpasangan: {folder}")
        for path in images:
            known = manifest.get(path.name) if is_road else None
            if is_road and known is None:
                errors.append((name, path.name, "", "dikeluarkan pada audit baseline"))
                continue
            split = known["split"] if known else old_split
            try:
                boxes, clipped, repeated = read_labels(
                    label_paths[path.stem], {0, 1, 2} if is_road else {0}, 0.001
                )
                if not is_road and not boxes:
                    raise ValueError("tidak ada kotak lubang yang valid di sumber kedua")
                data = path.read_bytes()
                digest = hashlib.sha256(data).hexdigest()
                if known and (digest != known["sha256"] or len(boxes) != int(known["objek_pothole"])):
                    raise RuntimeError(f"Foto atau jumlah kotak berbeda dari baseline: {path}")
                with Image.open(BytesIO(data)) as opened:
                    image = opened.convert("RGB")
                pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
                dh, ph = hashes(image)
                fd, fp = hashes(image.transpose(Image.Transpose.FLIP_LEFT_RIGHT))
                photos.append(Photo(path, name, split, digest, pixel_hash, dh, ph, fd, fp, boxes,
                                    *image.size, clipped, repeated))
            except (OSError, ValueError) as error:
                if known:
                    raise RuntimeError(f"Gagal membaca foto baseline {path}: {error}") from error
                errors.append((name, path.name, split, str(error)))
        print(f"{name}/{old_split or 'sumber'}: {len(images)} gambar diperiksa", flush=True)
    return photos


def similarity(a, b):
    if a.sha256 == b.sha256:
        return "sha256_identik"
    if a.pixels == b.pixels:
        return "piksel_identik"
    for d, p in ((a.dhash, a.phash), (a.flip_dhash, a.flip_phash)):
        distance_d, distance_p = (d ^ b.dhash).bit_count(), (p ^ b.phash).bit_count()
        if (distance_d <= 5 and distance_p <= 10) or (distance_d <= 10 and distance_p <= 5):
            return "mirip_visual"
    return ""


def find_matches(photos):
    hits = []
    for i, current in enumerate(photos):
        for j in range(i):
            kind = similarity(current, photos[j])
            if kind:
                hits.append((j, i, kind))
    return hits


def assign(photos, hits):
    parent = list(range(len(photos)))

    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, _ in hits:
        parent[find(j)] = find(i)
    groups = defaultdict(list)
    for i in range(len(photos)):
        groups[find(i)].append(i)

    edges = defaultdict(dict)
    for i, j, kind in hits:
        edges[i][j] = edges[j][i] = kind

    def drop(index, ref, reason):
        photos[index].status = reason
        photos[index].match = f"{photos[ref].source}/{photos[ref].path.name}"

    priority = {"test": 0, "val": 1, "train": 2}
    heldout = []
    for indices in groups.values():
        road = [i for i in indices if photos[i].source == "road_damage"]
        extra = [i for i in indices if photos[i].source == "potholes_yolov8"]
        if road:
            keep_road = []
            for i in sorted(road, key=lambda i: priority[photos[i].old_split]):
                current = photos[i]
                current.split = current.old_split
                conflicting = [
                    j for j in keep_road if photos[j].split != current.split
                    or edges[i].get(j, "") in {"sha256_identik", "piksel_identik"}
                ]
                if current.split != "test" and conflicting:
                    drop(i, conflicting[0], "duplikat_atau_grup_baseline")
                else:
                    keep_road.append(i)
            for i in extra:
                drop(i, keep_road[0], "duplikat_atau_grup_lintas_sumber")
            continue

        # Source train stays train. A matching holdout image takes priority.
        candidates = sorted(extra, key=lambda i: (
            photos[i].old_split != "valid", -(photos[i].width * photos[i].height), photos[i].path.name,
        ))
        selected = []
        for i in candidates:
            duplicate = next((j for j in selected if j in edges[i]), None)
            if duplicate is None:
                selected.append(i)
            else:
                drop(i, duplicate, "duplikat_atau_mirip_sumber_kedua")
        if photos[candidates[0]].old_split == "valid":
            # Groups that touch holdout use only its original holdout photos.
            keep = []
            for i in selected:
                if photos[i].old_split == "valid":
                    keep.append(i)
                else:
                    drop(i, candidates[0], "grup_latih_beririsan_dengan_holdout")
            heldout.append(keep)
        else:
            for i in selected:
                photos[i].split = "train"

    random.Random(42).shuffle(heldout)
    counts = Counter()
    for indices in sorted(heldout, key=len, reverse=True):
        split = "val" if counts["val"] <= counts["test"] else "test"
        for i in indices:
            photos[i].split = split
        counts[split] += len(indices)

    for i, j, _ in hits:
        a, b = photos[i], photos[j]
        if a.status == b.status == "dipakai" and a.split != b.split:
            raise RuntimeError(f"Grup gambar mirip tersebar pada dua bagian: {a.path}, {b.path}")
    return groups


def summarize(photos, errors, hits):
    report = {
        "pencocokan_visual": {
            "hash_normal_dan_cermin": True,
            "aturan_jarak_bit": "dHash <= 5 dan pHash <= 10, atau dHash <= 10 dan pHash <= 5",
        },
        "jumlah_pasangan_kandidat_duplikat": dict(Counter(kind for _, _, kind in hits)),
        "tidak_valid": dict(Counter(source for source, *_ in errors)),
        "dikeluarkan": dict(Counter(p.status for p in photos if p.status != "dipakai")),
        "bagian": {},
    }
    for split in PARTS:
        report["bagian"][split] = {}
        for source in ("road_damage", "potholes_yolov8"):
            items = [p for p in photos if p.status == "dipakai" and p.split == split and p.source == source]
            report["bagian"][split][source] = {
                "gambar": len(items), "positif": sum(bool(p.boxes) for p in items),
                "negatif": sum(not p.boxes for p in items), "kotak": sum(len(p.boxes) for p in items),
                "kotak_diklip": sum(p.clipped for p in items),
                "kotak_ganda_dihapus": sum(p.duplicate_boxes for p in items),
            }
    report["total_gambar"] = sum(stats["gambar"] for split in report["bagian"].values()
                               for stats in split.values())
    return report


def write_output(destination, photos, errors, report):
    if destination.exists():
        raise FileExistsError(f"Folder tujuan sudah ada: {destination}")
    stage = destination.with_name(destination.name + "_siapkan")
    stage.mkdir()
    for subdir in PARTS.values():
        for kind in ("images", "labels"):
            (stage / subdir / kind).mkdir(parents=True)
    with (stage / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(["sumber", "foto_asli", "bagian_asal", "bagian_baru", "foto_baru",
                             "status", "padanan", "sha256", "objek_pothole"])
        for photo in photos:
            used = photo.status == "dipakai"
            new_name = f"{photo.source}_{photo.path.name}" if used else ""
            if used:
                folder = stage / PARTS[photo.split]
                shutil.copyfile(photo.path, folder / "images" / new_name)
                text = "".join("0 " + " ".join(f"{value:.8f}" for value in box) + "\n"
                               for box in photo.boxes)
                (folder / "labels" / (Path(new_name).stem + ".txt")).write_text(text, encoding="utf-8")
            csv_writer.writerow([photo.source, photo.path.name, photo.old_split,
                                 photo.split if used else "", new_name, photo.status, photo.match,
                                 photo.sha256, len(photo.boxes)])
        for source, name, old_split, reason in errors:
            csv_writer.writerow([source, name, old_split, "", "", reason, "", "", ""])

    for yaml_name, test_path in (
        ("data.yaml", "testing/images"),
        ("data_baseline_test.yaml", "testing_baseline.txt"),
    ):
        (stage / yaml_name).write_text(
            f"train: training/images\nval: validation/images\ntest: {test_path}\nnc: 1\nnames:\n  0: pothole\n",
            encoding="utf-8",
        )
    baseline_test = sorted(f"./testing/images/road_damage_{p.path.name}" for p in photos
                           if p.source == "road_damage" and p.split == "test" and p.status == "dipakai")
    (stage / "testing_baseline.txt").write_text("\n".join(baseline_test) + "\n", encoding="utf-8")
    (stage / "ringkasan_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    lines = ["# Dataset gabungan deteksi lubang", "",
             "Kelas YOLO hanya 0: pothole. Foto Road Damage yang memiliki anotasi valid "
             "tanpa kotak lubang tetap disertakan dengan label kosong.", "",
             "| Bagian | Road Damage | Potholes-Detection-YOLOv8 | Total |",
             "|---|---:|---:|---:|"]
    for key, folder in PARTS.items():
        part = report["bagian"][key]
        a, b = (part[k]["gambar"] for k in ("road_damage", "potholes_yolov8"))
        lines.append(f"| {folder} | {a} | {b} | {a+b} |")
    lines += [
        "", "Gunakan data.yaml untuk pelatihan dan evaluasi gabungan. Untuk perbandingan "
        "langsung dengan mAP50 eksperimen awal, gunakan data_baseline_test.yaml dengan split=test. "
        "Daftar testing_baseline.txt berisi 294 foto uji eksperimen awal.",
        "", "Sumber kedua memiliki bagian train dan valid. Setelah audit, train menjadi kandidat "
        "latih, sedangkan valid dibagi per kelompok foto menjadi validasi dan uji. Foto uji Road Damage "
        "diprioritaskan jika ada kemiripan dengan foto latih atau validasi.",
        "", "manifest.csv mencatat asal, bagian, checksum, dan alasan foto dikeluarkan. "
        "ringkasan_audit.json berisi jumlah gambar dan kotak. Pencocokan dHash/pHash mengurangi "
        "kemiripan lintas bagian, dan dapat melewatkan variasi seperti potongan besar atau sudut kamera berbeda.",
        "", "Sumber kedua hanya berisi foto berlubang. Untuk memahami deteksi palsu dan perubahan "
        "kinerja antar sumber, laporkan skor per sumber bersama skor gabungan.",
    ]
    (stage / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    stage.rename(destination)


def main():
    parser = argparse.ArgumentParser(description="Audit dan perpaduan dua dataset deteksi lubang.")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with MANIFEST.open(encoding="utf-8", newline="") as file:
        manifest = {row["foto"]: row for row in csv.DictReader(file)}
    errors = []
    first = args.root / "1. Road Damage Dataset Potholes, Cracks and Manholes"
    second = args.root / "2. Potholes-Detection-YOLOv8"
    photos = inspect_dataset(first, "road_damage", manifest, errors)
    if len(photos) != len(manifest):
        raise RuntimeError("Gambar baseline tidak lengkap.")
    photos += inspect_dataset(second, "potholes_yolov8", manifest, errors)
    hits = find_matches(photos)
    groups = assign(photos, hits)
    if sum(p.status == "dipakai" and p.source == "road_damage" and p.split == "test" for p in photos) != 294:
        raise RuntimeError("Bagian uji baseline berubah.")
    report = summarize(photos, errors, hits)
    print(json.dumps(report, indent=2), flush=True)
    print("Kelompok visual terbesar:", max(map(len, groups.values())), flush=True)
    print("Alasan file sumber kedua yang tidak valid:",
          Counter(reason.split(": ", 1)[-1] for src, _, _, reason in errors if src == "potholes_yolov8"))
    if args.write:
        destination = args.root / "gabungan_yolo"
        write_output(destination, photos, errors, report)
        print(destination)


if __name__ == "__main__":
    main()
