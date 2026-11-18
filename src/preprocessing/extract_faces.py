from pathlib import Path
import cv2
from tqdm import tqdm
from ultralytics import YOLO
import urllib

ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data/processed"
COMPRESSION_LEVELS = ["C23", "C40"]
BATCH_SIZE = 32
MARGIN_RATIO = 0.10
SAVE_MODEL_DIR = ROOT / "models/face_detection"
SAVE_FACE_DIR = ROOT / "data/processed/faces"
FACE_DETECTOR_MODEL = SAVE_MODEL_DIR / "yolov8n-face.pt"

def main():

    # Tự động tải mô hình nếu chưa có trong máy
    if not FACE_DETECTOR_MODEL.exists():
        FACE_DETECTOR_MODEL.parent.mkdir(parents=True, exist_ok=True)
        print("Đang tải mô hình yolov8n-face.pt...")
        url = "https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov8n-face.pt"
        urllib.request.urlretrieve(url, FACE_DETECTOR_MODEL)
        print("Tải thành công!")

    model = YOLO(SAVE_MODEL_DIR / "yolov8n-face.pt")

    for comp in COMPRESSION_LEVELS:
        frames_dir = PROCESSED_DIR / f"frames/{comp}"
        faces_dir = PROCESSED_DIR / f"faces/{comp}"

        # Lấy toàn bộ danh sách đường dẫn ảnh
        image_paths = sorted(list(frames_dir.rglob("*.jpg")))
        if not image_paths:
            continue

        print(f"Đang xử lý mức nén {comp}: {len(image_paths)} ảnh...")

        # Chia danh sách ảnh thành các nhóm nhỏ (batch) để xử lý cùng lúc
        for i in tqdm(range(0, len(image_paths), BATCH_SIZE)):
            batch_paths = image_paths[i:i + BATCH_SIZE]
            batch_paths_str = [str(p) for p in batch_paths]

            # Quét khuôn mặt cho toàn bộ nhóm ảnh trong một lần gọi
            results = model(batch_paths_str, conf=0.5, verbose=False)
            for result in results:
                orig_img = result.orig_img
                orig_path = Path(result.path)

                # Dấu trúc thư mục con khi lưu mặt
                rel_dir = orig_path.parent.relative_to(frames_dir)
                save_folder = faces_dir / rel_dir
                save_folder.mkdir(parents=True, exist_ok=True)

                if len(result.boxes) == 0:
                    continue

                min_face_size = 80
                max_area = 0
                best_box = None

                # Trích xuất từng khuôn mặt tìm thấy trong ảnh
                for box in result.boxes.xyxy:
                    x1, y1, x2, y2 = map(int, box)
                    width = x2 - x1
                    height = y2 - y1
                    
                    if width < min_face_size or height < min_face_size:
                        continue

                    area = width * height
                    if area > max_area:
                        max_area = area
                        best_box = (x1, y1, x2, y2)

                    if best_box is None: 
                        continue

                    x1, y1, x2, y2 = best_box

                    # 1. Tìm tâm khuôn mặt và cạnh lớn nhất để tạo khung vuông
                    center_x = (x1 + x2) // 2
                    center_y = (y1 + y2) // 2
                    max_side = max(x2 - x1, y2 - y1)

                    # 2. Mở rộng khung vuông theo tỉ lệ (đảm bảo lấy đủ trán, cằm và viền má)
                    half_size = int((max_side * (1 + MARGIN_RATIO)) / 2)

                    # 3. Giới hạn tọa độ nằm trọn trong khung hình gốc
                    h, w = orig_img.shape[:2]
                    new_x1 = max(0, center_x - half_size)
                    new_y1 = max(0, center_y - half_size)
                    new_x2 = min(w, center_x + half_size)
                    new_y2 = min(h, center_y + half_size)

                    if new_x2 > new_x1 and new_y2 > new_y1:
                        face = orig_img[new_y1:new_y2, new_x1:new_x2]

                        # 4. Thu nhỏ về 224x224 với thuật toán INTER_AREA để giữ độ sắc nét
                        face = cv2.resize(face, (224, 224), interpolation=cv2.INTER_AREA)

                        face_filename = f"{orig_path.stem}_face.jpg"
                        cv2.imwrite(str(save_folder / face_filename), face)

if __name__ == '__main__':
    main()

    