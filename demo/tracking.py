"""Online, two-pass association of traffic sign detections. One tracker per video."""
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Track:
    track_id: int
    class_id: int
    label: str
    color: str
    box: np.ndarray
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    hits: int = 1
    missed: int = 0
    votes: Counter = field(default_factory=Counter)

    def predict(self):
        # Velocity is per frame. Limit extrapolation during longer occlusions.
        box = self.box + min(self.missed + 1, 4) * self.velocity
        if np.any(box[2:] - box[:2] < 2):
            return self.box
        return box

    def observe(self, detection):
        measurement = np.asarray(detection['bbox_xyxy'], dtype=float)
        step = (measurement - self.box) / (self.missed + 1)
        predicted = self.predict()
        self.velocity = 0.6 * step + 0.4 * self.velocity
        self.box = 0.85 * measurement + 0.15 * predicted
        self.score = detection['confidence']
        self.missed = 0
        self.hits += 1


def _cost(track, detection, weak):
    if track.class_id != detection['class_id']:
        return np.inf
    a = track.predict()
    b = np.asarray(detection['bbox_xyxy'])
    size_a, size_b = a[2:] - a[:2], b[2:] - b[:2]
    small, large = np.minimum(size_a, size_b), np.maximum(size_a, size_b)
    if np.any(small < 0.5 * large):
        return np.inf
    # Normalize displacement by sign dimensions so tiny signs can still move.
    distance = np.linalg.norm((a[:2] + a[2:] - b[:2] - b[2:]) / (size_a + size_b))
    if distance > (0.55 if weak else 0.95):
        return np.inf
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2]))
    intersection = overlap.prod()
    iou = intersection / (size_a.prod() + size_b.prod() - intersection)
    return 1 - iou + 0.5 * distance + 0.05 * track.missed


def _associate(tracks, detections, weak=False):
    if not tracks or not detections:
        return tracks, detections
    costs = np.array([[_cost(t, d, weak) for d in detections] for t in tracks])
    rows, cols = linear_sum_assignment(np.where(np.isfinite(costs), costs, 1e6))
    matched_tracks, matched_boxes = set(), set()
    for row, col in zip(rows, cols):
        if np.isfinite(costs[row, col]):
            tracks[row].observe(detections[col])
            matched_tracks.add(row)
            matched_boxes.add(col)
    return ([t for i, t in enumerate(tracks) if i not in matched_tracks],
            [d for i, d in enumerate(detections) if i not in matched_boxes])


class SignTracker:
    def __init__(self, high=0.30, low=0.15, max_gap=8, min_hits=2):
        if not 0 < low <= high <= 1 or max_gap < 0 or min_hits < 1:
            raise ValueError('Ngưỡng điểm hoặc thời gian giữ ID không hợp lệ.')
        self.high, self.low = high, low
        self.max_gap, self.min_hits = max_gap, min_hits
        self.tracks = []
        self.next_id = 1
        self.total_confirmed = 0

    def update(self, detections):
        """Return confirmed tracks seen in this frame. Lost tracks stay internal."""
        strong = [d for d in detections if d['confidence'] >= self.high]
        weak = [d for d in detections if self.low <= d['confidence'] < self.high]
        unmatched, new = _associate(self.tracks, strong)
        # Tentative IDs require consecutive strong observations. Only confirmed
        # tracks can use a weak detection to bridge a dip in confidence.
        lost, _ = _associate([t for t in unmatched if t.hits >= self.min_hits], weak, True)
        for track in lost:
            track.missed += 1
        expired = {t.track_id for t in unmatched if t.hits < self.min_hits}
        self.tracks = [t for t in self.tracks
                       if t.track_id not in expired and t.missed <= self.max_gap]
        for d in new:
            self.tracks.append(Track(self.next_id, d['class_id'], d['label'], d['color'],
                                     np.asarray(d['bbox_xyxy'], dtype=float), d['confidence']))
            self.next_id += 1
        visible = [t for t in self.tracks if t.missed == 0 and t.hits >= self.min_hits]
        self.total_confirmed += sum(t.hits == self.min_hits for t in visible)
        return visible
