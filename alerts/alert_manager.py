import os, time, cv2
from alerts.notifier import Notifier

os.makedirs("logs", exist_ok=True)

class AlertManager:
    def __init__(self):
        self.last_alert = {}
        self.notifier = Notifier()   # ✅ create once

    def trigger(self, frame, alert_type):
        now = time.time()

        # cooldown (5 sec)
        if alert_type in self.last_alert:
            if now - self.last_alert[alert_type] < 5:
                return

        self.last_alert[alert_type] = now

        ts = time.strftime("%H-%M-%S")

        # save log
        with open("logs/alerts.txt", "a") as f:
            f.write(f"[{ts}] {alert_type}\n")

        # save image
        cv2.imwrite(f"logs/{alert_type}_{ts}.jpg", frame)

        # send SMS
        try:
            self.notifier.send(f"🚨 {alert_type} detected at {ts}")
        except Exception as e:
            print("SMS failed:", e)