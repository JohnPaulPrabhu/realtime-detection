from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict


def iou(box_a, box_b) -> float:
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = max(0.0, (box_a[2] - box_a[0])) * max(0.0, (box_a[3] - box_a[1]))
    area_b = max(0.0, (box_b[2] - box_b[0])) * max(0.0, (box_b[3] - box_b[1]))

    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return inter / union


@dataclass
class Track:
    id: int
    bbox: list  # [x1, y1, x2, y2]
    score: float
    class_id: int
    max_age: int = 30
    age: int = 0
    time_since_update: int = 0

    def update(self, bbox, score):
        self.bbox = bbox
        self.score = score
        self.time_since_update = 0
        self.age += 1

    def mark_missed(self):
        self.time_since_update += 1

    def is_dead(self) -> bool:
        return self.time_since_update > self.max_age


class SimpleTracker:
    """
    Very basic IoU-based tracker.
    - Each frame, match detections to existing tracks using IoU.
    - If IoU < threshold for all tracks, create a new track.
    - Old tracks are removed after `max_age` missed frames.
    """

    def __init__(self, iou_thres: float = 0.3, max_age: int = 30):
        self.iou_thres = iou_thres
        self.max_age = max_age
        self.tracks: List[Track] = []
        self._next_id: int = 1

    def update(self, detections: List[list]) -> List[Dict]:
        """
        :param detections: list of [x1, y1, x2, y2, score, class_id]
        :return: list of track dicts:
                 { "id", "bbox", "score", "class_id" }
        """
        # Mark all tracks as missed by default
        for t in self.tracks:
            t.mark_missed()

        unmatched_detections = list(range(len(detections)))

        # Match detections to tracks by IoU
        for det_idx, det in enumerate(detections):
            det_box = det[:4]
            det_score = det[4]

            best_iou = 0.0
            best_track = None

            for track in self.tracks:
                if track.is_dead():
                    continue

                iou_val = iou(det_box, track.bbox)
                if iou_val > best_iou:
                    best_iou = iou_val
                    best_track = track

            if best_track is not None and best_iou >= self.iou_thres:
                best_track.update(det_box, det_score)
                if det_idx in unmatched_detections:
                    unmatched_detections.remove(det_idx)

        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            x1, y1, x2, y2, score, class_id = detections[det_idx]
            new_track = Track(
                id=self._next_id,
                bbox=[x1, y1, x2, y2],
                score=score,
                class_id=class_id,
                max_age=self.max_age,
            )
            self.tracks.append(new_track)
            self._next_id += 1

        # Remove dead tracks
        self.tracks = [t for t in self.tracks if not t.is_dead()]

        # Export as simple dicts
        output = []
        for t in self.tracks:
            output.append(
                {
                    "id": t.id,
                    "bbox": t.bbox,
                    "score": t.score,
                    "class_id": t.class_id,
                }
            )

        return output
