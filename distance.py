"""Stage 2: rough distance, in meters, for each box.

A phone has no depth sensor. Distance comes from how tall the box is:

    distance = focal_length_px * real_height_m / box_height_px

The focal length is for a typical phone wide camera: about 67 degrees
across a 16:9 frame (around a 26mm full-frame lens). A box cut off at
the top or bottom loses part of its height, so that distance is marked
with a question mark.

Usage:
    .venv/bin/python distance.py output/IMG_3667.MOV
"""

import math
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

import detect

# Typical real heights. A taller object than this will look closer than it is.
HEIGHT_M = {
    "person": 1.7,
    "bicycle": 1.1,
    "car": 1.5,
    "motorcycle": 1.2,
}

# Horizontal field of view for a phone wide camera, 16:9 video.
HFOV_DEG = 67.3


def focal_length_px(width):
    return (width / 2) / math.tan(math.radians(HFOV_DEG / 2))


def estimate_distance(name, box, frame_height, focal_px):
    x1, y1, x2, y2 = box
    pixel_h = y2 - y1
    if pixel_h < 2:
        return None, True
    # Top or bottom of the frame means the real object continues out of shot.
    clipped = y1 <= 2 or y2 >= frame_height - 2
    meters = focal_px * HEIGHT_M[name] / pixel_h
    return meters, clipped


def format_distance(meters, clipped):
    shown = max(1, round(meters))
    if clipped:
        return f"~{shown} m?"
    return f"~{shown} m"


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    index = int(round((len(ordered) - 1) * p))
    return ordered[index]


def process(model, src):
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{src.stem}_distance.mp4"

    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        print(f"Could not open {src}. Export it as an H.264 .mp4 and try again.")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{src.name}: estimating distance for people, cars, and bikes")

    writer = None
    codec = None
    focal_px = None
    seen = 0
    # Distances from boxes that are fully in frame, per class.
    clear = {name: [] for name in HEIGHT_M}
    clipped_count = {name: 0 for name in HEIGHT_M}
    batch = []

    def flush():
        nonlocal writer, codec, focal_px, seen
        if not batch:
            return
        results = model.predict(batch, classes=list(detect.KEEP), conf=0.35, verbose=False)
        for frame, result in zip(batch, results):
            if writer is None:
                height, width = frame.shape[:2]
                focal_px = focal_length_px(width)
                writer, codec = detect.open_writer(dst, fps, (width, height))
                if writer is None:
                    print("Could not create the output video.")
                    return 1
                print(f"  {width}x{height} at {fps:.1f} fps, about {frame_count} frames")
                print(f"  Using a {HFOV_DEG:.0f}° wide view, focal length {focal_px:.0f} px")

            frame_h = frame.shape[0]
            if result.boxes is not None:
                for box in result.boxes:
                    name = detect.KEEP[int(box.cls[0])]
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                    meters, cut = estimate_distance(name, (x1, y1, x2, y2), frame_h, focal_px)
                    if meters is None:
                        continue
                    if cut:
                        clipped_count[name] += 1
                    else:
                        clear[name].append(meters)
                    color = detect.COLORS[name]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    detect.draw_label(frame, f"{name} {format_distance(meters, cut)}", x1, y1, color)
            writer.write(frame)
            seen += 1
            if seen % 30 == 0:
                total = f"{frame_count}" if frame_count > 0 else "?"
                print(f"  {seen}/{total} frames")
        batch.clear()
        return None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        batch.append(frame)
        if len(batch) == 8:
            failed = flush()
            if failed:
                cap.release()
                return failed
    failed = flush()
    cap.release()
    if writer is not None:
        writer.release()
    if failed:
        return failed
    if seen == 0:
        print(f"No frames read from {src}")
        return 1

    print(f"Wrote {dst} ({seen} frames, codec {codec})")
    print("Distances use full boxes only. A ? on the video means the box is cut off.")
    print("Assumed heights: " + ", ".join(f"{name} {meters:.1f} m" for name, meters in HEIGHT_M.items()))
    for name in ("person", "car", "bicycle", "motorcycle"):
        values = clear[name]
        cut = clipped_count[name]
        if not values and cut == 0:
            print(f"  {name}: none")
            continue
        if not values:
            print(f"  {name}: {cut} cut-off boxes, no full box to measure")
            continue
        mid = percentile(values, 0.5)
        low = percentile(values, 0.1)
        high = percentile(values, 0.9)
        print(
            f"  {name}: {len(values)} full boxes, typical {mid:.0f} m, "
            f"most between {low:.0f} m and {high:.0f} m, {cut} cut off"
        )
    return 0


def main():
    if len(sys.argv) != 2:
        print("Usage: .venv/bin/python distance.py output/IMG_3667.MOV")
        sys.exit(1)
    src = Path(sys.argv[1])
    if not src.is_file():
        print(f"Could not find a video at {src}")
        sys.exit(1)
    print("Loading yolov8n.pt...")
    model = YOLO("yolov8n.pt")
    sys.exit(process(model, src))


if __name__ == "__main__":
    main()
