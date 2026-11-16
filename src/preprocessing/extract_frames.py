import cv2
import os
import time
import csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_VIDEOS_DIR = ROOT_DIR / "data/raw/FaceForensic++"
FRAME_EXTRACT_DIR = ROOT_DIR / "data/processed/frames"
LOG_DIR = ROOT_DIR / "data/sample/logs"

C23_VIDEOS_DIR = RAW_VIDEOS_DIR / "C23"
C40_VIDEOS_DIR = RAW_VIDEOS_DIR / "C40"

C23_FRAMES_DIR = FRAME_EXTRACT_DIR / "C23"
C40_FRAMES_DIR = FRAME_EXTRACT_DIR / "C40"

C23_DEEPFAKE_FOLDERS = {
    'DeepFakeDetection': C23_VIDEOS_DIR / "DeepFakeDetection", 
    'Deepfakes': C23_VIDEOS_DIR / "Deepfakes", 
    'Face2Face': C23_VIDEOS_DIR / "Face2Face", 
    'FaceShifter': C23_VIDEOS_DIR / "FaceShifter", 
    'FaceSwap': C23_VIDEOS_DIR / "FaceSwap",
    'NeuralTextures': C23_VIDEOS_DIR / "NeuralTextures", 
    'original': C23_VIDEOS_DIR / "original"
}

C40_DEEPFAKE_FOLDERS = {
    'DeepFakeDetection': C40_VIDEOS_DIR / "DeepFakeDetection", 
    'Deepfakes': C40_VIDEOS_DIR / "Deepfakes", 
    'Face2Face': C40_VIDEOS_DIR / "Face2Face", 
    'FaceShifter': C40_VIDEOS_DIR / "FaceShifter", 
    'FaceSwap': C40_VIDEOS_DIR / "FaceSwap",
    'NeuralTextures': C40_VIDEOS_DIR / "NeuralTextures", 
    'original': C40_VIDEOS_DIR / "original"
}

FRAME_PER_VIDEO = 10

def process_video(folder_name, video_path):
    video_start = time.perf_counter()
    video_path = Path(video_path)
    video_name = video_path.stem

    save_dir = C40_FRAMES_DIR / folder_name
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {
            "folder": folder_name,
            "video_name": video_name,
            "frames_saved": 0,
            "processing_time_seconds": round(time.perf_counter() - video_start, 3),
            "status": "failed: cannot open video"
        }

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 24.0

        # Tính toán các chỉ số frame cần lấy đều nhau
        target_indices = set(int((i + 0.5) * total_frames / FRAME_PER_VIDEO) for i in range(FRAME_PER_VIDEO))
        
        frame_success_count = 0
        current_frame_idx = 0

        while current_frame_idx < total_frames and frame_success_count < FRAME_PER_VIDEO:
            if current_frame_idx in target_indices:
                # Chỉ decode đầy đủ khi đúng frame cần lấy
                ret, frame = cap.read()
                if not ret:
                    break

                timestamp = current_frame_idx / fps
                save_path = save_dir / f'{video_name}_frame_{timestamp:.2f}s.jpg'
                
                # Lưu trực tiếp: frame từ OpenCV đã ở định dạng BGR chuẩn
                if cv2.imwrite(str(save_path), frame):
                    frame_success_count += 1
            else:
                # Bỏ qua cực nhanh các frame ở giữa mà không tốn công decode
                if not cap.grab():
                    break
            
            current_frame_idx += 1

        delta_time = time.perf_counter() - video_start
        return {
            "folder": folder_name,
            "video_name": video_name,
            "frames_saved": frame_success_count,
            "processing_time_seconds": round(delta_time, 3),
            "status": "success" if frame_success_count == FRAME_PER_VIDEO else "incomplete"
        }

    except Exception as e:
        return {
            "folder": folder_name,
            "video_name": video_name,
            "frames_saved": 0,
            "processing_time_seconds": round(time.perf_counter() - video_start, 3),
            "status": f"failed: {str(e)}"
        }
    finally:
        cap.release()

def main():
    os.makedirs(C40_FRAMES_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)

    processing_logs = []
    start_time = time.perf_counter()

    video_tasks = []
    for video_path in sorted(C40_VIDEOS_DIR.rglob("*.mp4")):
        folder_name = str(video_path.parent.relative_to(C40_VIDEOS_DIR))
        video_tasks.append((folder_name, str(video_path)))

    print(f"Tổng số video cần xử lý: {len(video_tasks)}")

    # CPU i5-12450H có 12 luồng, sử dụng 8 workers mang lại hiệu năng cao nhất
    NUM_WORKERS = 8

    with ProcessPoolExecutor(max_workers=NUM_WORKERS) as executor:
        futures = [
            executor.submit(process_video, folder_name, video_path)
            for folder_name, video_path in video_tasks
        ]

        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing videos", unit="video"):
            try:
                result = future.result()
                processing_logs.append(result)

                if result["status"] != "success":
                    tqdm.write(f"Lỗi: {result['video_name']} - {result['status']}")

            except Exception as e:
                tqdm.write(f"Lỗi xử lý video: {e}")

    total_time = time.perf_counter() - start_time
    log_path = LOG_DIR / "processing_log.csv"

    with open(log_path, 'w', newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["folder", "video_name", "frames_saved", "processing_time_seconds", "status"])
        writer.writeheader()
        writer.writerows(processing_logs)

    total_videos = len(processing_logs)
    successful_videos = sum(log["status"] == "success" for log in processing_logs)
    total_frames = sum(log["frames_saved"] for log in processing_logs)

    print("\n========== KẾT QUẢ ==========")
    print(f"Tổng video xử lý: {total_videos}")
    print(f"Video thành công: {successful_videos}")
    print(f"Tổng frame lưu thành công: {total_frames}")
    print(f"Tổng thời gian: {total_time:.2f} giây")
    print(
        f"Tốc độ trung bình: {total_videos / total_time:.2f} video/giây"
        if total_time else "N/A"
    )
    print(f"Log được lưu tại: {log_path}")


if __name__ == '__main__':
    main()