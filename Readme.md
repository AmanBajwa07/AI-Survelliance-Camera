# ⬡ Guardian — AI Surveillance System

> Real-time AI-powered surveillance with weapon detection, loitering, intrusion, fight, and crowd alerts — with instant SMS notifications.

---

## 📌 Overview

Guardian is an intelligent surveillance system built with Python and YOLOv8. It monitors live camera feeds in real-time, detects suspicious activity, and instantly alerts via SMS. Designed for banks, campuses, ATMs, and public security setups.

---

## 🚀 Features

| Feature | Description |
|---|---|
| 🔫 Weapon Detection | Detects guns, knives, via custom-trained YOLOv8 model |
| 🚶 Loitering Detection | Flags individuals staying in frame beyond a configurable time threshold |
| 🚫 Intrusion Detection | ROI-based restricted zone monitoring — draw zone directly on feed |
| 🥊 Fight Detection | Optical flow motion analysis to detect violent activity |
| 👥 Crowd Detection | Alerts when person count exceeds a set threshold |
| 📹 Multi-Camera Support | Supports 1–3 simultaneous camera feeds |
| 📩 SMS Alerts | Real-time Twilio SMS with timestamp |
| 📸 Snapshot Logging | Auto-saves annotated alert images to `/logs` |
| 📝 Alert Logging | Text log of every alert with timestamp and person count |
| 🎛️ Live Threshold Control | Adjust all detection thresholds in real-time via dashboard sliders |

---

## 🧠 Tech Stack

- **Python 3.10+**
- **OpenCV** — Video capture, optical flow, frame annotation
- **YOLOv8 (Ultralytics)** — Person + weapon detection
- **DeepSort** — Multi-object tracking with persistent IDs
- **Tkinter** — Dashboard GUI
- **Twilio API** — SMS alert delivery
- **python-dotenv** — Environment variable management
| **PyTorch (CUDA)** | GPU-accelerated inference via NVIDIA CUDA |
---

## 📂 Project Structure

Guardian/
│
├── main.py                  
├── config.py               
├── .env                     
├── README.md                
│
├── core/                    
│   ├── __init__.py
│   ├── detector.py          
│   ├── tracker.py           
│   ├── fight_detector.py    
│   └── cameras.py           
│
├── alerts/                  
│   ├── __init__.py
│   ├── alert_manager.py     
│   └── notifier.py          
│
├── ui/                      
│   ├── __init__.py
│   └── UI_dashboard.py     
│
├── models/                  
│   ├── yolov8n.pt
│   └── best.pt
│
└── logs/                    

---

## ⚙️ Setup Instructions

### 1. Clone the Repository
```bash
git clone https://github.com/yourname/guardian.git
cd guardian
```

### 2. Create Virtual Environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# Install dependencies
```bash
pip install opencv-python ultralytics deep-sort-realtime pillow twilio python-dotenv numpy

# For GPU acceleration (NVIDIA only) — skip if no GPU
pip uninstall torch torchvision torchaudio -y
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

### 4. Add Model Files
Place your models inside the `models/` folder:
```
models/
├── yolov8n.pt     # download from ultralytics
└── best.pt        # your custom weapon detection model
```

### 5. Configure Twilio
Create a `.env` file in the project root:
```env
TWILIO_SID=your_account_sid
TWILIO_AUTH=your_auth_token
TWILIO_FROM=+1xxxxxxxxxx
TWILIO_TO=+91xxxxxxxxxx
```

> ⚠️ Twilio trial accounts require the destination number to be verified.

### 6. Run the App
```bash
python main.py
```

---

## 📷 Camera Configuration

Edit `main.py` to set your camera sources:

```python
# Single webcam
sources = [0]

# Two cameras
sources = [0, 1]

# Three cameras
sources = [0, 1, 2]
```

You can also use RTSP streams:
```python
sources = ["rtsp://username:password@192.168.1.1/stream"]
```

---

## 🎛️ Dashboard Controls

| Control | Description |
|---|---|
| ▶ START CAMERA | Initializes cameras and begins detection |
| ■ STOP CAMERA | Stops all feeds and releases cameras |
| ⊘ CLEAR ROI | Removes the drawn restricted zone |
| Draw on feed | Click + drag on any camera feed to define a restricted zone |

### Adjustable Thresholds (live sliders)

| Slider | Default | Description |
|---|---|---|
| Loiter (s) | 60s | Seconds before loitering alert fires |
| Motion | 6.0 | Optical flow sensitivity for fight detection |
| Confidence | 0.6 | Minimum YOLO detection confidence |
| Crowd count | 5 | Person count to trigger crowd alert |
| Cooldown (s) | 5 | Minimum seconds between repeated alerts |

---

## 📩 Alert System

Every alert triggers:
1. **SMS** sent via Twilio with alert type and timestamp
2. **Snapshot** saved to `logs/ALERTTYPE_HH-MM-SS.jpg` with annotated banner
3. **Log entry** appended to `logs/alerts.txt`

Example SMS:
```
🚨 WEAPON detected at 14:32:10
```

Example log entry:
```
[14-32-10] WEAPON | persons=2
```

---

## 🔍 How It Works

```
Camera Feed
    │
    ▼
YOLOv8 Detection (person + weapon, every frame)
    │
    ▼
DeepSort Tracking (assigns persistent IDs)
    │
    ├──▶ Loitering Check   (time-based per track ID)
    ├──▶ Intrusion Check   (ROI zone intersection)
    ├──▶ Fight Check       (optical flow analysis)
    ├──▶ Crowd Check       (person count threshold)
    └──▶ Weapon Alert      (direct from YOLO detection)
              │
              ▼
        Alert Manager
        ├── SMS (Twilio)
        ├── Snapshot saved
        └── Log entry written
```

---

## 🎯 Use Cases

- 🏦 Banks & ATMs
- 🏫 School & Campus Security
- 🏢 Office Building Monitoring
- 🏪 Retail Store Surveillance
- 🏛️ Public Space Monitoring

---

## ⚠️ Known Limitations

- Weapon detection works best when the weapon is clearly visible and reasonably close to the camera (model trained at 640px resolution)
- Fight detection uses optical flow — very fast non-violent motion (e.g., running, waving) may occasionally trigger false positives; tune the Motion slider as needed
- Twilio trial plan requires verified phone numbers and has a limited message quota

---

## 👨‍💻 Authors

- **Amanpreet Singh**
- **Jagjot Singh**
- **Gurmehar Singh**
- **Arshdeep Singh Grover**

---

## 📄 License

This project is intended for educational and research purposes.
