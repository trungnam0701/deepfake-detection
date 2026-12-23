import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import streamlit as st

from log_utils import get_logger
from output import OnnxDeepfakeClassifier
from video_process import render_annotated_video
from face_extract.yunet_face import YuNetFaceExtractor

MODELS_DIR = ROOT / "models"
logger = get_logger("deepfake_web", ROOT / "logs/app.log")

@st.cache_resource
def load_models():
    """Nạp bộ trích xuất khuôn mặt (YuNet + MobileFaceNet Re-ID) và mô hình phân loại một lần duy nhất."""
    face_extractor = YuNetFaceExtractor(
        yunet_onnx_path=MODELS_DIR / "face_detection_yunet.onnx",
        reid_onnx_path=MODELS_DIR / "mobilefacenet.onnx",
        margin_ratio=0.15,
        max_tracks=2,
    )
    classifier = OnnxDeepfakeClassifier(
        MODELS_DIR / "convnext_logreg_640d.onnx",
        meta_path=MODELS_DIR / "logreg_model_meta.json",
    )
    logger.info(
        "Loaded models | providers=%s | threshold=%.4f",
        classifier.session.get_providers(),
        classifier.threshold,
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
        progress_bar = st.progress(0, text="Đang chuẩn bị video...")

        suffix = Path(uploaded_file.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(uploaded_file.getbuffer())
            video_path = Path(tmp_file.name)

        tracks = []
        result = None
        annotated_bytes = None
        render_warning = None
        has_error = False
        video_name = uploaded_file.name
        annotated_path = video_path.with_name(f"{video_path.stem}_annotated.mp4")
        result_box = st.container()

        start_time = time.perf_counter()
        logger.info("Start analyze | file=%s", video_name)
        try:
            progress_bar.progress(15, text="Đang trích xuất khuôn mặt từ video...")
            step_start = time.perf_counter()
            tracks, track_boxes = face_extractor.extract_tracks(video_path, return_meta=True)
            # Chỉ fallback sang frontal_only=False khi toàn bộ video không có khuôn mặt chính diện nào
            if not tracks and face_extractor.frontal_only:
                try:
                    face_extractor.frontal_only = False
                    tracks, track_boxes = face_extractor.extract_tracks(video_path, return_meta=True)
                finally:
                    face_extractor.frontal_only = True
            extract_sec = time.perf_counter() - step_start
            total_frames = sum(len(track) for track in tracks)
            logger.info("Extracted | file=%s | tracks=%d | frames=%d | time=%.2fs", video_name, len(tracks), total_frames, extract_sec)

            progress_bar.progress(45, text="Đang chọn chuỗi khuôn mặt rõ nét và phân loại...")
            step_start = time.perf_counter()
            result = classifier.predict_tracks(tracks, track_boxes=track_boxes)
            predict_sec = time.perf_counter() - step_start

            render_sec = 0.0
            if result is not None:
                label_name = "FAKE" if result["label"] == 1 else "REAL"
                logger.info(
                    "Predicted | file=%s | label=%s | prob=%.4f | time=%.2fs",
                    video_name,
                    label_name,
                    result["prob"],
                    predict_sec,
                )

                # Hiển thị kết quả phân loại ngay lập tức, không chờ bước vẽ/nén video
                with result_box:
                    if result["label"] == 1:
                        st.error(f"Kết quả: {label_name}")
                    else:
                        st.success(f"Kết quả: {label_name}")
                    st.write(f"Xác suất giả mạo: {result['prob']:.2%}")
                    st.caption(
                        f"Ngưỡng phân loại: {classifier.threshold:.4f} | "
                        f"Số người phát hiện: {len(result['track_probs'])}"
                    )

                progress_bar.progress(65, text="Đang vẽ kết quả lên video...")
                step_start = time.perf_counter()

                def _on_render_progress(ratio):
                    pct = 65 + int(round(ratio * 33))
                    label_text = "Đang nén video kết quả..." if ratio >= 0.90 else "Đang vẽ kết quả lên video..."
                    progress_bar.progress(min(98, pct), text=label_text)

                try:
                    rendered_path = render_annotated_video(
                        video_path,
                        track_boxes,
                        result["track_probs"],
                        classifier.threshold,
                        annotated_path,
                        progress_callback=_on_render_progress,
                    )
                    render_sec = time.perf_counter() - step_start
                    if rendered_path is not None and annotated_path.exists():
                        annotated_bytes = annotated_path.read_bytes()
                        logger.info("Rendered | file=%s | time=%.2fs | bytes=%d", video_name, render_sec, len(annotated_bytes))
                    else:
                        render_warning = "Không thể đọc lại video để vẽ khung minh họa"
                        logger.warning("Render skipped (cannot open video) | file=%s", video_name)
                except subprocess.TimeoutExpired:
                    render_sec = time.perf_counter() - step_start
                    render_warning = "Nén video kết quả bị quá thời gian, đã bỏ qua bước render video."
                    logger.warning("Render timeout | file=%s | time=%.2fs", video_name, render_sec)
                except Exception:
                    render_sec = time.perf_counter() - step_start
                    render_warning = "Lỗi khi vẽ/nén video kết quả"
                    logger.exception("Render failed | file=%s | time=%.2fs", video_name, render_sec)

                total_sec = time.perf_counter() - start_time
                logger.info(
                    "Analyzed | file=%s | label=%s | prob=%.4f | tracks=%d | frames=%d | extract=%.2fs | predict=%.2fs | render=%.2fs | total=%.2fs",
                    video_name,
                    label_name,
                    result["prob"],
                    len(tracks),
                    total_frames,
                    extract_sec,
                    predict_sec,
                    render_sec,
                    total_sec,
                )
            else:
                logger.warning(
                    "No valid face | file=%s | tracks=%d | extract=%.2fs | predict=%.2fs",
                    video_name,
                    len(tracks),
                    extract_sec,
                    predict_sec,
                )

            progress_bar.progress(100, text="Hoàn tất phân tích!")
        except Exception:
            has_error = True
            logger.exception("Failed to analyze video | file=%s", video_name)
            st.error("Đã xảy ra lỗi khi phân tích video. Xem chi tiết trong logs/app.log.")
        finally:
            progress_bar.empty()
            video_path.unlink(missing_ok=True)
            annotated_path.unlink(missing_ok=True)

        if has_error:
            pass
        elif result is None:
            st.warning("Không tìm thấy khuôn mặt hợp lệ trong video.")
        else:
            if render_warning is not None:
                st.warning(render_warning)

            if annotated_bytes is not None:
                st.video(annotated_bytes)

            with st.expander("Xem ảnh khuôn mặt đầu vào"):
                for track_idx, (track, track_prob) in enumerate(zip(tracks, result["track_probs"]), start=1):
                    images = track.transpose(0, 2, 3, 1)
                    st.markdown(f"**Người {track_idx}** — {len(images)} frames (Xác suất Fake: `{track_prob:.2%}`)")
                    cols = st.columns(8)
                    for i, img in enumerate(images):
                        cols[i % 8].image(img, caption=f"#{i + 1}", use_container_width=True)
