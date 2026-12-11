# Bob_wehadababyitzaboi
A privacy-first intelligent elderly-care system that learns daily routines, detects unusual events, supports emergency response, and enables secure remote monitoring through predominantly local processing.

## What Works So Far

The current prototype ([prototype_pose_object.py](prototype_pose_object.py)) runs local pose tracking and contextual object detection on the sample videos in `sample_videos/`:

- **Pose & Tracking (every frame):** Runs `yolo26n-pose.pt` with ByteTrack (`bytetrack.yaml`) on every frame to detect people, extract pose keypoints, and maintain persistent track IDs.
- **Contextual Object Detection (strided):** Runs `yolo26n.pt` every 15 frames (`--obj-stride 15` by default) to detect non-person objects (e.g., chairs, bags) and caches those bounding boxes on in-between frames to stay above the 10 FPS edge target.
- **Outputs:** Saves annotated videos (`outputs/<video>_annotated.mp4`) and a performance/detection summary in `outputs/benchmark_summary.json` (FPS, model latencies, track IDs, detected object classes, and 10 FPS target check).

## How to Run

### 1. Create and activate a virtual environment

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the prototype
```bash
python prototype_pose_object.py
```
> Note: On the first run, Ultralytics will automatically download `yolo26n-pose.pt` and `yolo26n.pt` if they are not already in the project folder.

Useful options:
- `--video sample_videos/fall_detection_1.mp4` — run on a single video instead of the whole `sample_videos/` folder.
- `--obj-stride 15` — run object detection every N frames (`0` disables it).
- `--show` — display live annotated frames in a window (press `q` to quit).
- `--no-save-video` — skip saving annotated `.mp4` files (benchmark JSON only).
