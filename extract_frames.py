from pathlib import Path
import cv2

VIDEOS_DIR = Path("videos")
OUT_DIR = Path("dataset/images_raw")

OUT_DIR.mkdir(parents=True, exist_ok=True)

# lấy 1 frame mỗi N frame (ví dụ 10 = ~ mỗi 0.3-0.5s tuỳ fps)
FRAME_INTERVAL = 10

def extract_from_video(video_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[ERR] Cannot open {video_path}")
        return 0

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % FRAME_INTERVAL == 0:
            # đặt tên ảnh: tênvideo_frameXXXX.jpg
            img_name = f"{video_path.stem}_frame{frame_count:06d}.jpg"
            out_path = OUT_DIR / img_name
            cv2.imwrite(str(out_path), frame)
            saved_count += 1

        frame_count += 1

    cap.release()
    print(f"{video_path.name}: saved {saved_count} frames")
    return saved_count

def main():
    video_files = list(VIDEOS_DIR.glob("*.mp4")) + list(VIDEOS_DIR.glob("*.avi"))
    if not video_files:
        print("No videos found in 'videos/'")
        return

    total = 0
    for v in video_files:
        total += extract_from_video(v)

    print(f"Done. Total frames saved: {total}")

if __name__ == "__main__":
    main()
