"""Prototype harness for running YOLO26 pose tracking and strided object detection.

Reads sample videos, runs yolo26n-pose with ByteTrack on every frame, and runs
yolo26n object detection at a configurable frame stride to preserve edge FPS.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
from ultralytics import YOLO

PERSON_CLASS_ID = 0


@dataclass
class CachedObject:
    """Represents a detected non-person contextual object."""

    class_id: int
    label: str
    confidence: float
    bbox_xyxy: tuple[int, int, int, int]


@dataclass
class VideoBenchmark:
    """Benchmark metrics collected for a single processed video."""

    video_name: str
    resolution: str
    source_fps: float
    frames_processed: int
    total_time_s: float
    avg_pipeline_fps: float
    avg_pose_ms: float
    avg_obj_ms: float
    obj_runs: int
    unique_track_ids: list[int]
    detected_object_classes: list[str]
    meets_prd_10fps: bool
    output_video: str | None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run YOLO26 pose tracking (ByteTrack) + strided object detection on videos."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("sample_videos"),
        help="Directory containing input .mp4 videos (default: sample_videos).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Optional path to a single video file (overrides --input-dir).",
    )
    parser.add_argument(
        "--pose-model",
        type=str,
        default="fall-detection-yolo26-pose-v2.pt",
        help="YOLO pose model weights (default: yolo26n-pose.pt).",
    )
    parser.add_argument(
        "--obj-model",
        type=str,
        default="yolo26s.pt",
        help="YOLO object detection model weights (default: yolo26s.pt).",
    )
    parser.add_argument(
        "--obj-stride",
        type=int,
        default=15,
        help="Run object detection every N frames; 0 disables it (default: 15).",
    )
    parser.add_argument(
        "--tracker",
        type=str,
        default="bytetrack.yaml",
        help="Tracker config for pose tracking (default: bytetrack.yaml).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for both models (default: 0.25).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (default: 640).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory for annotated videos and benchmark JSON (default: outputs).",
    )
    parser.add_argument(
        "--no-save-video",
        action="store_true",
        help="Skip writing annotated output videos (benchmark only).",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display live annotated frames in an OpenCV window.",
    )
    return parser.parse_args()


def collect_video_paths(input_dir: Path, single_video: Path | None) -> list[Path]:
    """Return sorted list of video files to process."""
    if single_video is not None:
        if not single_video.exists():
            raise FileNotFoundError(f"Video not found: {single_video}")
        return [single_video]

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    videos = sorted(input_dir.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No .mp4 files found in {input_dir}")
    return videos


def extract_non_person_objects(obj_result: Any) -> list[CachedObject]:
    """Extract non-person object detections from an Ultralytics Result."""
    objects: list[CachedObject] = []
    boxes = obj_result.boxes
    if boxes is None or len(boxes) == 0:
        return objects

    names = obj_result.names
    for box in boxes:
        cls_id = int(box.cls[0].item())
        if cls_id == PERSON_CLASS_ID:
            continue
        conf = float(box.conf[0].item())
        x1, y1, x2, y2 = (int(v) for v in box.xyxy[0].tolist())
        objects.append(
            CachedObject(
                class_id=cls_id,
                label=str(names.get(cls_id, cls_id)),
                confidence=conf,
                bbox_xyxy=(x1, y1, x2, y2),
            )
        )
    return objects


def draw_cached_objects(frame: Any, objects: list[CachedObject]) -> None:
    """Draw cached contextual object boxes onto the frame in-place."""
    for obj in objects:
        x1, y1, x2, y2 = obj.bbox_xyxy
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 165, 0), 2)
        text = f"{obj.label} {obj.confidence:.2f}"
        cv2.putText(
            frame,
            text,
            (x1, max(20, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 165, 0),
            2,
            cv2.LINE_AA,
        )


def draw_hud(
    frame: Any,
    fps: float,
    pose_ms: float,
    obj_ms: float | None,
    obj_stride: int,
    person_count: int,
    obj_count: int,
) -> None:
    """Draw lightweight performance and count overlay."""
    obj_info = f"obj={obj_ms:.1f}ms" if obj_ms is not None else f"obj=cached(stride={obj_stride})"
    lines = [
        f"FPS: {fps:.1f} | pose={pose_ms:.1f}ms | {obj_info}",
        f"Tracked persons: {person_count} | Context objects: {obj_count}",
    ]
    for idx, line in enumerate(lines):
        y = 26 + idx * 24
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 128), 2, cv2.LINE_AA)


def process_video(
    video_path: Path,
    pose_model: YOLO,
    obj_model: YOLO | None,
    args: argparse.Namespace,
) -> VideoBenchmark:
    """Run pose tracking + strided object detection on one video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

    writer: cv2.VideoWriter | None = None
    output_video_path: Path | None = None
    if not args.no_save_video:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        output_video_path = args.output_dir / f"{video_path.stem}_annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_video_path), fourcc, source_fps, (width, height))

    frame_idx = 0
    pose_times_ms: list[float] = []
    obj_times_ms: list[float] = []
    unique_tracks: set[int] = set()
    seen_obj_labels: set[str] = set()
    cached_objects: list[CachedObject] = []

    t_video_start = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            t_frame_start = time.perf_counter()

            # 1. Pose estimation + ByteTrack on every frame
            t_pose_start = time.perf_counter()
            pose_results = pose_model.track(
                frame,
                persist=True,
                tracker=args.tracker,
                conf=args.conf,
                imgsz=args.imgsz,
                verbose=False,
            )
            pose_ms = (time.perf_counter() - t_pose_start) * 1000.0
            pose_times_ms.append(pose_ms)

            pose_result = pose_results[0]
            person_count = 0
            if pose_result.boxes is not None:
                person_count = len(pose_result.boxes)
                if pose_result.boxes.id is not None:
                    for tid in pose_result.boxes.id.tolist():
                        unique_tracks.add(int(tid))

            # 2. Contextual object detection at configurable stride
            current_obj_ms: float | None = None
            if obj_model is not None and args.obj_stride > 0 and (frame_idx % args.obj_stride == 0):
                t_obj_start = time.perf_counter()
                obj_results = obj_model.predict(
                    frame,
                    conf=args.conf,
                    imgsz=args.imgsz,
                    verbose=False,
                )
                current_obj_ms = (time.perf_counter() - t_obj_start) * 1000.0
                obj_times_ms.append(current_obj_ms)
                cached_objects = extract_non_person_objects(obj_results[0])
                for obj in cached_objects:
                    seen_obj_labels.add(obj.label)

            # 3. Render annotations
            if writer is not None or args.show:
                annotated = pose_result.plot()
                draw_cached_objects(annotated, cached_objects)
                inst_fps = 1.0 / max(1e-6, time.perf_counter() - t_frame_start)
                draw_hud(
                    annotated,
                    fps=inst_fps,
                    pose_ms=pose_ms,
                    obj_ms=current_obj_ms,
                    obj_stride=args.obj_stride,
                    person_count=person_count,
                    obj_count=len(cached_objects),
                )
                if writer is not None:
                    writer.write(annotated)
                if args.show:
                    cv2.imshow("YOLO26 Pose + Object Prototype", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    total_time_s = time.perf_counter() - t_video_start
    avg_fps = frame_idx / max(1e-6, total_time_s)
    avg_pose = sum(pose_times_ms) / max(1, len(pose_times_ms))
    avg_obj = sum(obj_times_ms) / max(1, len(obj_times_ms)) if obj_times_ms else 0.0

    return VideoBenchmark(
        video_name=video_path.name,
        resolution=f"{width}x{height}",
        source_fps=source_fps,
        frames_processed=frame_idx,
        total_time_s=round(total_time_s, 3),
        avg_pipeline_fps=round(avg_fps, 2),
        avg_pose_ms=round(avg_pose, 2),
        avg_obj_ms=round(avg_obj, 2),
        obj_runs=len(obj_times_ms),
        unique_track_ids=sorted(unique_tracks),
        detected_object_classes=sorted(seen_obj_labels),
        meets_prd_10fps=avg_fps >= 10.0,
        output_video=str(output_video_path) if output_video_path else None,
    )


def main() -> None:
    """Entry point for running the prototype over all target videos."""
    args = parse_args()
    videos = collect_video_paths(args.input_dir, args.video)

    print(f"Loading pose model: {args.pose_model}")
    pose_model = YOLO(args.pose_model)

    obj_model: YOLO | None = None
    if args.obj_stride > 0:
        print(f"Loading object model: {args.obj_model} (stride={args.obj_stride})")
        obj_model = YOLO(args.obj_model)
    else:
        print("Object detection disabled (--obj-stride 0)")

    benchmarks: list[VideoBenchmark] = []
    for video_path in videos:
        print(f"\nProcessing {video_path}...")
        # Reset tracker state between independent videos by re-instantiating predictor tracker
        if getattr(pose_model, "predictor", None) is not None:
            pose_model.predictor = None
        result = process_video(video_path, pose_model, obj_model, args)
        benchmarks.append(result)
        print(
            f"  Done: {result.frames_processed} frames in {result.total_time_s}s "
            f"({result.avg_pipeline_fps} FPS) | pose={result.avg_pose_ms}ms | "
            f"obj={result.avg_obj_ms}ms ({result.obj_runs} runs) | "
            f"tracks={result.unique_track_ids} | objects={result.detected_object_classes}"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps([asdict(b) for b in benchmarks], indent=2))
    print(f"\nSaved benchmark summary to {summary_path}")


if __name__ == "__main__":
    main()
