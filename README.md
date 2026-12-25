# VisionGuard — Real-Time Industrial Robot Workcell Safety & Intrusion System

A pure **Python & OpenCV** computer vision safety pipeline (**20–30+ FPS on CPU**) inspired by industrial KUKA robot workcells. It monitors a restricted Region of Interest (ROI) for human operator or hand/tool intrusion, triggers an instant **EMERGENCY STOP** state, and automatically captures timestamped visual evidence.

## Key Technical Features
- **Dual-Layer Intrusion Detection:** Combines **Haar Cascade Human Detection** (`detectMultiScale`) with **Adaptive MOG2 Background Subtraction & Morphological Contour Filtering** (`createBackgroundSubtractorMOG2`) to detect both operator proximity and static/moving hand reach-ins.
- **Auto-Exposure Recovery:** Automatically recalibrates background weights when sudden full-frame ambient lighting shifts (`>88% ROI area`) occur.
- **Virtual Safety Curtain HUD:** Semi-transparent ROI overlay (`cv2.addWeighted`) switches dynamically from **Safe Green (`ROBOT: RUNNING SAFELY`)** to **Alert Red (`ROBOT: EMERGENCY STOP!`)** upon boundary breach.
- **Automated Evidence Capture:** Saves timestamped breach snapshots into `alerts/` with a 3-second debounce cooldown.

## Tech Stack & Execution
- **Language:** Python 3
- **Computer Vision:** OpenCV (`cv2`) — Zero GPU or heavy deep-learning dependencies required

```bash
pip install opencv-python
python vision_guard.py
