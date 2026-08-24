"""
Simple post-processing and tracker utility to stabilize detections across frames.
This is a lightweight IoU-based tracker (conceptually similar to SORT) that avoids
external dependencies and is sufficient for temporal voting and reducing false positives.
"""

from typing import List, Dict


def iou(boxA, boxB):
    # box: [x1,y1,x2,y2]
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    interW = max(0, xB - xA)
    interH = max(0, yB - yA)
    interArea = interW * interH
    boxAArea = max(0, boxA[2] - boxA[0]) * max(0, boxA[3] - boxA[1])
    boxBArea = max(0, boxB[2] - boxB[0]) * max(0, boxB[3] - boxB[1])
    union = boxAArea + boxBArea - interArea
    return interArea / union if union > 0 else 0


class SimpleTracker:
    def __init__(self, iou_threshold=0.3, max_misses=5, min_hits=3):
        self.iou_threshold = iou_threshold
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.next_id = 1
        self.tracks = {}  # id -> track dict

    def update(self, detections: List[Dict]):
        # detections: list of {'bbox':[x1,y1,x2,y2], 'class_id':int, 'conf':float}
        assigned = set()
        # match existing tracks
        for tid, track in list(self.tracks.items()):
            best_iou = 0
            best_det_idx = -1
            for i, det in enumerate(detections):
                if i in assigned:
                    continue
                if det['class_id'] != track['class_id']:
                    continue
                val = iou(track['bbox'], det['bbox'])
                if val > best_iou:
                    best_iou = val
                    best_det_idx = i
            if best_det_idx >= 0 and best_iou >= self.iou_threshold:
                det = detections[best_det_idx]
                track['bbox'] = det['bbox']
                track['conf'] = det['conf']
                track['hits'] += 1
                track['misses'] = 0
                assigned.add(best_det_idx)
            else:
                track['misses'] += 1

            if track['misses'] > self.max_misses:
                del self.tracks[tid]

        # create tracks for unassigned detections
        for i, det in enumerate(detections):
            if i in assigned:
                continue
            # new track
            self.tracks[self.next_id] = {
                'id': self.next_id,
                'bbox': det['bbox'],
                'class_id': det['class_id'],
                'conf': det['conf'],
                'hits': 1,
                'misses': 0,
            }
            self.next_id += 1

        # return list of tracks
        return [dict(t) for t in self.tracks.values()]
