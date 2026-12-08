"""Stage 1: draw boxes for people, cars, and bikes on a street video.

This does not run live. It reads each video file, runs a pretrained YOLO model
on each frame, and writes a new video with boxes.

Other scripts (distance.py, tracks.py) reuse the helpers in this file, so the
"read video -> run YOLO -> get boxes" loop is written only once, here.

Usage:
    .venv/bin/python detect.py path/to/street.mov [more videos...]
"""

import sys
from pathlib import Path

import cv2

# These numbers are the COCO dataset class ids that YOLOv8 already knows.
KEEP = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
}

# Bicycles and motorcycles are both "bikes" when we match boxes between frames.
GROUP = {
    "person": "person",
    "bicycle": "bike",
    "car": "car",
    "motorcycle": "bike",
}

# OpenCV colors are Blue, Green, Red.
COLORS = {
    "person": (60, 140, 255),
    "bicycle": (80, 200, 90),
    "car": (255, 150, 40),
    "motorcycle": (200, 220, 60),
}

# YOLO must be at least this sure (35%) before we keep a box.
MIN_CONFIDENCE = 0.35
# Frames sent to YOLO at once. Bigger batches are a bit faster.
BATCH_SIZE = 8


def load_model(name="yolov8n.pt"):
    """Load YOLO. Ultralytics downloads the weights the first time (about 6 MB)."""
    from ultralytics import YOLO  # imported here so other helpers load quickly

    print(f"Loading {name}...")
    return YOLO(name)


def open_video(src):
    """Open a video file. Returns (capture, fps, frame_count), or exits with a message."""
    cap = cv2.VideoCapture(str(src))
    # Phone videos are often stored sideways. Ask OpenCV to honor that tag.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        print(f"Could not open {src}. Export it as an H.264 .mp4 and try again.")
        sys.exit(1)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, frame_count


def frames_with_boxes(model, src):
    """Yield (frame_index, frame, boxes) for every frame of the video.

    Each box is a dict: {"class": "car", "box": (x1, y1, x2, y2), "conf": 0.81}.
    "yield" makes this a generator: the caller gets one frame at a time,
    so we never hold the whole video in memory.
    """
    cap, fps, frame_count = open_video(src)
    batch = []
    index = 0

    def run(batch):
        frames = [frame for _, frame in batch]
        results = model.predict(frames, classes=list(KEEP), conf=MIN_CONFIDENCE, verbose=False)
        for (i, frame), result in zip(batch, results):
            boxes = []
            for box in result.boxes:
                x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                boxes.append(
                    {
                        "class": KEEP[int(box.cls[0])],
                        "box": (x1, y1, x2, y2),
                        "conf": float(box.conf[0]),
                    }
                )
            yield i, frame, boxes
            if (i + 1) % 60 == 0:
                total = frame_count if frame_count > 0 else "?"
                print(f"  {i + 1}/{total} frames")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        batch.append((index, frame))
        index += 1
        if len(batch) == BATCH_SIZE:
            yield from run(batch)
            batch = []
    if batch:
        yield from run(batch)
    cap.release()


def draw_label(frame, text, x, y, color):
    """Draw text on a filled box just above (x, y)."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - th - 8)
    cv2.rectangle(frame, (x, top), (x + tw + 8, top + th + baseline + 6), color, -1)
    cv2.putText(frame, text, (x + 4, top + th + 2), font, scale, (20, 20, 20), thickness, cv2.LINE_AA)


def open_writer(path, fps, size):
    """Start writing a video. avc1 (H.264) plays in browsers; mp4v is a fallback."""
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            if codec != "avc1":
                print("  Warning: saved as mp4v. Browsers may not play this file.")
            return writer
        writer.release()
    print(f"Could not create the output video {path}.")
    sys.exit(1)


def iou(a, b):
    """Intersection over union: how much two boxes overlap, from 0 (none) to 1 (same)."""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a + area_b - inter)


def process(model, src):
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{src.stem}_boxes.mp4"
    _, fps, _ = open_video(src)
    print(f"\n{src.name}: detecting people, cars, and bikes")

    writer = None
    counts = {name: 0 for name in KEEP.values()}
    conf_total = 0.0
    frames = 0
    for _, frame, boxes in frames_with_boxes(model, src):
        if writer is None:
            height, width = frame.shape[:2]
            print(f"  {width}x{height} at {fps:.1f} fps")
            writer = open_writer(dst, fps, (width, height))
        for det in boxes:
            name = det["class"]
            x1, y1, x2, y2 = det["box"]
            color = COLORS[name]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_label(frame, f"{name} {det['conf']:.0%}", x1, y1, color)
            counts[name] += 1
            conf_total += det["conf"]
        writer.write(frame)
        frames += 1

    if writer is None:
        print(f"No frames read from {src}")
        return
    writer.release()
    sightings = sum(counts.values())
    print(f"Wrote {dst} ({frames} frames)")
    print("Box sightings: " + ", ".join(f"{name} {n}" for name, n in counts.items()))
    if sightings:
        print(f"Average confidence: {conf_total / sightings:.0%}")
    print("For a count of separate objects, run tracks.py.")


def main():
    if len(sys.argv) < 2:
        print("Usage: .venv/bin/python detect.py path/to/street.mov [more videos...]")
        sys.exit(1)
    sources = [Path(arg) for arg in sys.argv[1:]]
    for src in sources:
        if not src.is_file():
            print(f"Could not find a video at {src}")
            sys.exit(1)
    model = load_model()
    for src in sources:
        process(model, src)


if __name__ == "__main__":
    main()
