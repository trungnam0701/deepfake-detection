import tempfile
from pathlib import Path

import streamlit as st

from output import OnnxDeepfakeClassifier
from video_process import render_annotated_video
from face_extract.blaze_face import BlazeFaceExtractor

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

@st.cache_resource
def load_models():
    """Nạp 2 model một lần duy nhất và giữ trong RAM/VRAM giữa các lần tương tác."""
    face_extractor = BlazeFaceExtractor(
        model_path=MODELS_DIR / "blaze_face_short_range.tflite",
        yolo_onnx_path=MODELS_DIR / "yolov8n_face.onnx"
    )
    classifier = OnnxDeepfakeClassifier(
        MODELS_DIR / "convnext_bi_gru_640d.onnx",
        meta_path=MODELS_DIR / "model_meta.json",
    )
    return face_extractor, classifier


st.title("Deepfake Detection")

face_extractor, classifier = load_models()

uploaded_file = st.file_uploader(
    "Chọn file video",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_file is not None:
    st.video(uploaded_file)

    if st.button("Phân tích video"):
        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            video_path = Path(tmp_file.name)

        annotated_bytes = None
        annotated_path = video_path.with_name(f"{video_path.stem}_annotated.mp4")

        try:
            with st.spinner("Đang trích xuất khuôn mặt và phân loại..."):
                tracks, track_boxes = face_extractor.extract_tracks(video_path, return_meta=True)
                result = classifier.predict_tracks(tracks)

                if result is not None:
                    render_annotated_video(
                        video_path,
                        track_boxes,
                        result["track_probs"],
                        classifier.threshold,
                        annotated_path,
                    )
                    annotated_bytes = annotated_path.read_bytes()
        finally:
            video_path.unlink(missing_ok=True)
            annotated_path.unlink(missing_ok=True)

        if result is None:
            st.warning("Không tìm thấy khuôn mặt hợp lệ trong video.")
        else:
            label = "FAKE" if result["label"] == 1 else "REAL"
            prob = result["prob"]

            if result["label"] == 1:
                st.error(f"Kết quả: {label} (Xác suất Fake: {prob:.2%})")
            else:
                st.success(f"Kết quả: {label} (Xác suất Fake: {prob:.2%})")

            st.caption(
                f"Ngưỡng phân loại: {classifier.threshold:.2f} | "
                f"Số người phát hiện: {len(result['track_probs'])}"
            )

            if annotated_bytes is not None:
                st.video(annotated_bytes)

            with st.expander("Xem ảnh khuôn mặt đầu vào"):
                for track_idx, (track, track_prob) in enumerate(zip(tracks, result["track_probs"]), start=1):
                    images = track.transpose(0, 2, 3, 1)
                    st.markdown(f"**Người {track_idx}** — {len(images)} frames (Xác suất Fake: `{track_prob:.2%}`)")
                    cols = st.columns(8)
                    for i, img in enumerate(images):
                        cols[i % 8].image(img, caption=f"#{i + 1}", use_container_width=True)
