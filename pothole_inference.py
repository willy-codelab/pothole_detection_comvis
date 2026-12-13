from PIL import Image, ImageOps
from ultralytics import YOLO


MAX_PIXELS = 20_000_000


def load_pothole_model(path):
    model = YOLO(path, task="detect")
    if model.names != {0: "pothole"}:
        raise ValueError("Model harus memiliki satu kelas bernama pothole.")
    return model


def open_photo(source):
    with Image.open(source) as image:
        if image.format not in {"JPEG", "PNG"}:
            raise ValueError("Gunakan foto berformat JPEG atau PNG.")
        if image.width * image.height > MAX_PIXELS:
            raise ValueError("Resolusi foto melebihi 20 megapiksel.")
        return ImageOps.exif_transpose(image).convert("RGB")


def detect(model, photo, confidence, image_size):
    return model.predict(
        source=photo, imgsz=image_size, conf=confidence, device="cpu", verbose=False
    )[0]
