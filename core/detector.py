from ultralytics import YOLO

# ── Toggle weapon detection here ─────────────────────────────────────────────
WEAPON_DETECTION = True  # Set to True when best.pt is ready
# ─────────────────────────────────────────────────────────────────────────────

class Detector:
    def __init__(self):
        # Person detection model
        self.person_model = YOLO("models/yolov8n.pt")
        self.person_model.to("cuda")

        # Weapon model (only loaded when enabled)
        if WEAPON_DETECTION:
            self.weapon_model = YOLO("models/best.pt")
            self.weapon_model.to("cuda")
        else:
            self.weapon_model = None

        self.weapon_classes = {"Gun", "Explosive", "Grenade", "Knife"}
        self._frame_count = 0

    def detect(self, frame, conf=0.6, run_weapon=True):
        detections = []
        self._frame_count += 1

        # ── Person detection (every frame) ───────────────────────────────────
        for r in self.person_model(frame, conf=conf, verbose=False, device=0)[0].boxes.data:
            x1, y1, x2, y2, score, cls = r
            if self.person_model.names[int(cls)] == "person":
                detections.append({
                    "box":      [int(x1), int(y1), int(x2), int(y2)],
                    "label":    "person",
                    "score":    float(score),
                    "sublabel": "person"
                })

        # ── Weapon detection (every 3rd frame, min 0.75 confidence) ──────────
        if WEAPON_DETECTION and self.weapon_model and self._frame_count % 3 == 0:
            for r in self.weapon_model(frame, conf=0.3, imgsz=640, verbose=False, device=0)[0].boxes.data:
                x1, y1, x2, y2, score, cls = r
                sublabel = self.weapon_model.names[int(cls)]
                if sublabel in self.weapon_classes:
                    detections.append({
                        "box":      [int(x1), int(y1), int(x2), int(y2)],
                        "label":    "weapon",
                        "score":    float(score),
                        "sublabel": sublabel
                    })

        return detections