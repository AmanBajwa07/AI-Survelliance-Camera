from deep_sort_realtime.deepsort_tracker import DeepSort

class Tracker:
    def __init__(self):
        self.tracker = DeepSort(max_age=30)

    def update(self, detections, frame):
        dets = []

        for d in detections:
            x1, y1, x2, y2 = d["box"]
            w, h = x2 - x1, y2 - y1

            dets.append(([x1, y1, w, h], d["score"], d["label"]))

        tracks = self.tracker.update_tracks(dets, frame=frame)

        results = []

        for t in tracks:
            if not t.is_confirmed():
                continue

            l, t_, r, b = map(int, t.to_ltrb())

            results.append({
                "id": t.track_id,
                "box": [l, t_, r, b]
            })

        return results