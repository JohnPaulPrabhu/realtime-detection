import torch
from ultralytics import YOLO


class Detector:
    """
    FP32 detector wrapper using YOLOv8 (Ultralytics).
    """

    def __init__(
        self,
        weights_path: str = "yolov8n.pt",
        device: str | None = None,
        conf_thres: float = 0.4,
    ):
        """
        :param weights_path: path or name of YOLO weights
        :param device: "cuda", "cpu", or None for auto
        :param conf_thres: confidence threshold for detections
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.device = device
        self.model = YOLO(weights_path)
        self.model.to(self.device)
        self.conf_thres = conf_thres

        # Class names (COCO by default)
        self.class_names = self.model.names

    def infer(self, frame_bgr):
        """
        Run inference on a single BGR frame (numpy array, HxWx3, uint8).

        Returns:
            detections: list of [x1, y1, x2, y2, score, class_id]
        """
        # Ultralytics handles preprocessing & batching internally.
        # We pass a single frame.
        results = self.model(frame_bgr, verbose=False)[0]

        detections = []
        if results.boxes is None:
            return detections

        boxes = results.boxes.xyxy.cpu().numpy()   # shape [N, 4]
        scores = results.boxes.conf.cpu().numpy()  # shape [N]
        classes = results.boxes.cls.cpu().numpy()  # shape [N]

        for box, score, cls in zip(boxes, scores, classes):
            if score < self.conf_thres:
                continue

            x1, y1, x2, y2 = box.tolist()
            cls_id = int(cls)

            detections.append([x1, y1, x2, y2, float(score), cls_id])

        return detections

    def get_class_names(self):
        return self.class_names
