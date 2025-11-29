import cv2

from src.inference.detector import Detector
from src.tracking.simple_tracker import SimpleTracker
from src.utils.visualization import draw_tracks, put_fps_text
from src.utils.profiling import FPSCounter


def main():
    # 0 = default webcam. Replace with "video.mp4" for a video file.
    video_source = 0
    # breakpoint()
    cap = cv2.VideoCapture(video_source)
    # breakpoint()
    if not cap.isOpened():
        print(f"[Error] Cannot open video source: {video_source}")
        return

    detector = Detector(
        weights_path="yolov8n.pt",
        device=None,          # auto "cuda" if available
        conf_thres=0.4,
    )
    class_names = detector.get_class_names()

    tracker = SimpleTracker(iou_thres=0.3, max_age=15)
    fps_counter = FPSCounter(window=30)

    print("[Info] Starting real-time FP32 detection + tracking...")
    print("[Info] Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Info] End of stream or cannot read frame.")
            break

        # 1. Detection (FP32)
        detections = detector.infer(frame)
        # detections: list of [x1, y1, x2, y2, score, class_id]

        # 2. Tracking (CPU IoU-based)
        tracks = tracker.update(detections)

        # 3. Visualization
        vis_frame = draw_tracks(frame, tracks, class_names=class_names)

        # 4. FPS
        fps = fps_counter.update()
        vis_frame = put_fps_text(vis_frame, fps)

        # 5. Show
        cv2.imshow("Real-Time Detection + Tracking (FP32 Baseline)", vis_frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("[Info] Stopped.")


if __name__ == "__main__":
    main()
