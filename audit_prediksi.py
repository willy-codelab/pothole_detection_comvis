import argparse
import csv
import json
from collections import Counter
from pathlib import Path


CONFIDENCE_GRID = (0.03, 0.05, 0.075, 0.10, 0.125, 0.15, 0.175, 0.20, 0.225, 0.25, 0.30, 0.40)


def read_boxes(label, width, height):
    boxes = []
    for row in label.read_text(encoding="utf-8").splitlines():
        _, x, y, w, h = map(float, row.split())
        boxes.append(((x - w / 2) * width, (y - h / 2) * height,
                      (x + w / 2) * width, (y + h / 2) * height))
    return boxes


def iou(first, second):
    ax0, ay0, ax1, ay1 = first
    bx0, by0, bx1, by1 = second
    area_a = (ax1 - ax0) * (ay1 - ay0)
    area_b = (bx1 - bx0) * (by1 - by0)
    shared = max(0, min(ax1, bx1) - max(ax0, bx0)) * max(0, min(ay1, by1) - max(ay0, by0))
    return shared / max(area_a + area_b - shared, 1e-9)


def count_matches(guesses, labels, cutoff):
    small = {i for i, (x0, y0, x1, y1) in enumerate(labels) if min(x1-x0, y1-y0) < 16}
    matched = set()
    false_positives = 0
    for confidence, box in guesses:
        if confidence < cutoff:
            break
        overlap, index = max(
            ((iou(box, label), i) for i, label in enumerate(labels) if i not in matched),
            default=(0, -1),
        )
        if overlap >= 0.5:
            matched.add(index)
        else:
            false_positives += 1
    return dict(tp=len(matched), fp=false_positives, fn=len(labels)-len(matched),
                small=len(small), small_tp=len(small & matched), empty_gt=int(not labels))


def summarize(rows, cutoff):
    total = Counter()
    for row in rows:
        total.update({k: v for k, v in row.items() if k != "foto"})
    tp, fp, fn = (total[k] for k in ("tp", "fp", "fn"))
    return dict(cutoff=cutoff, tp=tp, fp=fp, fn=fn, precision=tp / max(1, tp+fp),
                recall=tp / max(1, tp+fn), f1=2 * tp / max(1, 2*tp+fp+fn),
                small=total["small"], small_tp=total["small_tp"],
                fp_on_empty=sum(row["fp"] for row in rows if row["empty_gt"]),
                empty_images_with_fp=sum(bool(row["fp"]) for row in rows if row["empty_gt"]))


def main():
    parser = argparse.ArgumentParser(description="Audit prediksi aplikasi pada bagian validasi.")
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--imgsz", type=int, required=True)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="val")
    parser.add_argument("--cutoff", type=float, nargs="+")
    args = parser.parse_args()
    if args.split == "test" and not args.cutoff:
        parser.error("Gunakan ambang yang sudah dipilih pada validasi untuk --split test.")
    cutoffs = args.cutoff or CONFIDENCE_GRID
    if any(not 0 < cutoff <= 1 for cutoff in cutoffs):
        parser.error("Ambang harus lebih besar dari 0 dan maksimal 1.")

    import torch
    from ultralytics import YOLO

    torch.set_num_threads(2)
    model = YOLO(str(args.weights))
    rows = {cutoff: [] for cutoff in cutoffs}
    # A directory streams one image at a time with batch=1.
    images = args.dataset / "images" / args.split
    predictions = model.predict(
        source=str(images), stream=True, batch=1, imgsz=args.imgsz, augment=args.augment,
        conf=min(cutoffs), device="cpu", verbose=False,
    )
    for p in predictions:
        name = Path(p.path)
        height, width = p.orig_shape
        truth = read_boxes(args.dataset / "labels" / args.split / (name.stem + ".txt"), width, height)
        guesses = sorted(zip(p.boxes.conf.tolist(), p.boxes.xyxy.tolist()), reverse=True)
        for cutoff in rows:
            rows[cutoff].append({"foto": name.name, **count_matches(guesses, truth, cutoff)})
    if not rows[min(rows)]:
        raise ValueError(f"Bagian {args.split} kosong.")

    scores = [summarize(items, cutoff) for cutoff, items in rows.items()]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    config = {"imgsz": args.imgsz, "augment": args.augment, "iou_match": 0.5}
    if args.split == "test":
        args.output.write_text(json.dumps({"config": config, "test": scores}, indent=2), encoding="utf-8")
        print(scores, flush=True)
        return

    best = max(scores, key=lambda row: row["f1"])
    args.output.write_text(json.dumps({
        "config": config,
        "best_f1": best, "grid": scores,
    }, indent=2), encoding="utf-8")
    with args.output.with_name(args.output.stem + "_per_foto.csv").open("w", newline="", encoding="utf-8") as file:
        best_rows = rows[best["cutoff"]]
        writer = csv.DictWriter(file, fieldnames=best_rows[0].keys())
        writer.writeheader()
        writer.writerows(best_rows)
    print(best, flush=True)


if __name__ == "__main__":
    main()
