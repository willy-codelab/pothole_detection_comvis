import json
from functools import lru_cache
from pathlib import Path

import gradio as gr
from PIL import Image, ImageDraw, ImageFont, UnidentifiedImageError

from pothole_inference import detect, load_pothole_model, open_photo


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "weights" / "best_gabungan.pt"
METRICS_PATH = PROJECT_DIR / "weights" / "metrik_gabungan.json"
EXAMPLE_PATH = PROJECT_DIR / "contoh" / "foto_uji_gabungan.jpg"
MIN_CONFIDENCE_PERCENT = 2.5
MAX_CONFIDENCE_PERCENT = 95
INITIAL_STATUS = "### Hasil deteksi\nPilih foto dan tekan **Deteksi lubang**."

CSS = """
.gradio-container { background: var(--background-fill-secondary); }
#workspace { max-width: 1200px; margin: 0 auto; padding: 28px 0; }
#page-header {
    background: #102f2d;
    border-radius: 18px;
    padding: clamp(22px, 4vw, 42px);
    margin-bottom: 12px;
}
#page-header h1 {
    color: #f5fbf7;
    font-size: clamp(2rem, 4.6vw, 3rem);
    letter-spacing: -0.045em;
    line-height: 1.06;
    margin: 0 0 12px;
}
#page-header p { color: #c4ded4; margin: 0; }
.photo-panel {
    background: var(--block-background-fill);
    border: 1px solid var(--border-color-primary);
    border-radius: 16px;
    padding: 16px;
    gap: 14px;
}
#result-summary { min-height: 64px; }
#result-summary h3 { margin-bottom: 3px; }
#result-summary p { margin: 0; }
#detect-button {
    background: #a9e680;
    border-color: #a9e680;
    color: #102f2d;
    font-weight: 700;
}
#detect-button:hover { background: #c0ef9f; border-color: #c0ef9f; }
#detect-button:focus-visible { outline: 3px solid #438674; outline-offset: 3px; }
@media (max-width: 660px) {
    #workspace { padding-top: 12px; }
    .photo-panel { padding: 12px; }
}
"""


@lru_cache(maxsize=1)
def model():
    return load_pothole_model(str(MODEL_PATH))


def percent(value):
    return f"{value:.1f}%".replace(".", ",")


def draw_detections(photo, boxes):
    annotated = photo.copy()
    draw = ImageDraw.Draw(annotated)
    line_width = max(2, round(min(photo.size) / 220))
    font_size = max(14, 5 * line_width)
    font = ImageFont.load_default(size=font_size)
    color = "#baf477"

    for index, (left, top, right, bottom) in enumerate(boxes, start=1):
        draw.rectangle((left, top, right, bottom), outline=color, width=line_width)
        label = str(index)
        text_width = draw.textlength(label, font=font)
        badge_width = text_width + 4 * line_width
        badge_height = font_size + 2 * line_width
        badge_x = max(0, min(left, photo.width - badge_width))
        badge_y = max(0, min(top - badge_height, photo.height - badge_height))
        draw.rectangle(
            (badge_x, badge_y, badge_x + badge_width, badge_y + badge_height), fill=color
        )
        draw.text(
            (badge_x + badge_width / 2, badge_y + badge_height / 2),
            label, font=font, fill="#102f2d", anchor="mm",
        )
    return annotated


def inspect_photo(photo_path, threshold, image_size):
    if photo_path is None:
        return None, "### Pilih foto jalan terlebih dahulu.", []
    if threshold is None or not MIN_CONFIDENCE_PERCENT <= threshold <= MAX_CONFIDENCE_PERCENT:
        return None, "### Ambang skor berada di luar rentang yang tersedia.", []
    try:
        photo = open_photo(photo_path)
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return None, "### Foto tidak bisa dibaca\nGunakan JPG atau PNG hingga 20 megapiksel.", []

    prediction = detect(model(), photo, threshold / 100, image_size)
    coordinates = prediction.boxes.xyxy.tolist()
    scores = prediction.boxes.conf.tolist()
    summary = f"### {len(scores)} lubang terdeteksi\nAmbang yang dipakai **{percent(threshold)}**."
    rows = [[index, percent(score * 100)] for index, score in enumerate(scores, start=1)]
    return draw_detections(photo, coordinates), summary, rows


def clear_result():
    return None, INITIAL_STATUS, []


def build_app():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Bobot hasil Colab tidak ditemukan di {MODEL_PATH}.")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    def run_detection(photo_path, threshold):
        return inspect_photo(photo_path, threshold, image_size=metrics["imgsz"])

    with gr.Blocks(title="Deteksi Lubang Jalan", analytics_enabled=False) as demo:
        with gr.Column(elem_id="workspace"):
            gr.Markdown(
                "# Deteksi lubang jalan\n"
                "Unggah foto jalan untuk melihat lokasi dan jumlah lubang yang terdeteksi oleh YOLOv8n.",
                elem_id="page-header",
            )
            with gr.Row(equal_height=False):
                with gr.Column(elem_classes="photo-panel", min_width=300):
                    photo = gr.Image(
                        label="Foto jalan", sources=["upload"], type="filepath", image_mode=None,
                        height=350, buttons=["fullscreen"], alt_text="Foto jalan yang diunggah",
                    )
                    gr.Markdown("JPG atau PNG · Maks. 10 MB · Maks. 20 megapiksel")
                    threshold = gr.Slider(
                        minimum=MIN_CONFIDENCE_PERCENT, maximum=MAX_CONFIDENCE_PERCENT,
                        value=round(100 * metrics["ambang_demo"], 1), step=0.1,
                        label="Ambang skor deteksi (%)",
                    )
                    with gr.Row():
                        submit = gr.Button("Deteksi lubang", variant="primary", elem_id="detect-button")
                        if EXAMPLE_PATH.is_file():
                            example = gr.Button("Pakai foto contoh", variant="secondary")
                            example.click(
                                lambda: str(EXAMPLE_PATH), outputs=photo, queue=False,
                                api_visibility="private",
                            )

                with gr.Column(elem_classes="photo-panel", min_width=300):
                    summary = gr.Markdown(INITIAL_STATUS, elem_id="result-summary")
                    result_image = gr.Image(
                        label="Foto dengan kotak deteksi", interactive=False, format="png",
                        height=350, buttons=["download", "fullscreen"],
                        alt_text="Foto jalan dengan kotak dan nomor setiap lubang yang terdeteksi",
                    )
                    scores = gr.Dataframe(
                        label="Skor per lubang", headers=["Nomor kotak", "Skor deteksi"],
                        datatype=["number", "str"], value=[], interactive=False, max_height=240,
                    )
        outputs = [result_image, summary, scores]
        submit.click(
            run_detection, [photo, threshold], outputs, api_name="deteksi",
            show_progress_on=result_image, concurrency_id="deteksi",
        )
        gr.on(
            [photo.change, threshold.change], clear_result, outputs=outputs,
            show_progress="hidden", concurrency_id="deteksi", api_visibility="private",
        )
    return demo


if __name__ == "__main__":
    build_app().launch(
        server_name="127.0.0.1", share=False, max_file_size="10mb",
        theme=gr.themes.Default(primary_hue="green", neutral_hue="slate"),
        css=CSS, footer_links=[],
        blocked_paths=[str(MODEL_PATH.parent)],
    )
