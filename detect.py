"""Stage 1: draw boxes for people, cars, and bikes on a street video.

This does not run live. It reads each video file, runs a pretrained YOLO model
on each frame, and writes a new video with boxes.

Usage:
    .venv/bin/python detect.py path/to/street.mov [more videos...]
"""

import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

# These numbers are the COCO dataset class ids that YOLOv8 already knows.
# Bicycle and motorcycle are both "bikes" for this demo, kept as separate labels.
KEEP = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
}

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

# A box must overlap this much to count as the same object on the next frame.
IOU_MIN = 0.3
# How long a track can vanish and still be the same object, in frames.
MAX_GAP = 8


def draw_label(frame, text, x, y, color):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    top = max(0, y - th - 8)
    cv2.rectangle(frame, (x, top), (x + tw + 8, top + th + baseline + 6), color, -1)
    cv2.putText(
        frame,
        text,
        (x + 4, top + th + 2),
        font,
        scale,
        (20, 20, 20),
        thickness,
        cv2.LINE_AA,
    )


def open_writer(path, fps, size):
    # avc1 plays in QuickTime and browsers. mp4v is the fallback.
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, size)
        if writer.isOpened():
            return writer, codec
        writer.release()
    return None, None


def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def on_edge(box, width, height):
    # Boxes cut off by the frame are allowed to leave. That is not flicker.
    x1, y1, x2, y2 = box
    margin_x = width * 0.02
    margin_y = height * 0.02
    return x1 <= margin_x or y1 <= margin_y or x2 >= width - margin_x or y2 >= height - margin_y


def count_objects(per_frame, min_hits):
    """Count objects that stay visible long enough to be the same thing."""
    active = []
    finished = []

    for boxes in per_frame:
        pairs = []
        for ti, track in enumerate(active):
            for bi, det in enumerate(boxes):
                if det["group"] != track["group"]:
                    continue
                score = iou(track["box"], det["box"])
                if score >= IOU_MIN:
                    pairs.append((score, ti, bi))
        pairs.sort(reverse=True)

        matched_tracks = set()
        matched_boxes = set()
        for _score, ti, bi in pairs:
            if ti in matched_tracks or bi in matched_boxes:
                continue
            matched_tracks.add(ti)
            matched_boxes.add(bi)
            track = active[ti]
            track["box"] = boxes[bi]["box"]
            track["hits"] += 1
            track["gap"] = 0

        still = []
        for ti, track in enumerate(active):
            if ti in matched_tracks:
                still.append(track)
                continue
            track["gap"] += 1
            if track["gap"] <= MAX_GAP:
                still.append(track)
            else:
                finished.append(track)
        active = still

        for bi, det in enumerate(boxes):
            if bi in matched_boxes:
                continue
            active.append({"group": det["group"], "box": det["box"], "hits": 1, "gap": 0})

    finished.extend(active)
    counts = {"person": 0, "car": 0, "bike": 0}
    for track in finished:
        if track["hits"] >= min_hits:
            counts[track["group"]] += 1
    return counts


def flicker_rate(per_frame, width, height):
    """Share of in-frame boxes that are gone on the very next frame."""
    eligible = 0
    missing = 0
    by_group = {
        "person": {"eligible": 0, "missing": 0},
        "car": {"eligible": 0, "missing": 0},
        "bike": {"eligible": 0, "missing": 0},
    }
    for i in range(len(per_frame) - 1):
        upcoming = {"person": [], "car": [], "bike": []}
        for det in per_frame[i + 1]:
            upcoming[det["group"]].append(det["box"])
        for det in per_frame[i]:
            if on_edge(det["box"], width, height):
                continue
            eligible += 1
            by_group[det["group"]]["eligible"] += 1
            if iou_against(det["box"], upcoming[det["group"]]) < IOU_MIN:
                missing += 1
                by_group[det["group"]]["missing"] += 1

    overall = (missing / eligible) if eligible else None
    rates = {}
    for name, stats in by_group.items():
        rates[name] = (stats["missing"] / stats["eligible"]) if stats["eligible"] else None
    return overall, missing, eligible, rates


def iou_against(box, others):
    best = 0.0
    for other in others:
        best = max(best, iou(box, other))
    return best


def process(model, src):
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{src.stem}_boxes.mp4"

    cap = cv2.VideoCapture(str(src))
    # Phone videos are often stored sideways. Ask OpenCV to honor that tag.
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        print(f"Could not open {src}. Export it as an H.264 .mp4 and try again.")
        return None

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"\n{src.name}: detecting people, cars, and bikes")

    writer = None
    codec = None
    width = height = 0
    seen = 0
    conf_sum = {name: 0.0 for name in ("person", "car", "bike")}
    sightings = {name: 0 for name in ("person", "car", "bike")}
    label_counts = {name: 0 for name in KEEP.values()}
    per_frame = []
    batch = []

    def flush():
        nonlocal writer, codec, width, height, seen
        if not batch:
            return
        results = model.predict(batch, classes=list(KEEP), conf=0.35, verbose=False)
        for frame, result in zip(batch, results):
            if writer is None:
                height, width = frame.shape[:2]
                writer, codec = open_writer(dst, fps, (width, height))
                if writer is None:
                    print("Could not create the output video.")
                    sys.exit(1)
                print(f"  {width}x{height} at {fps:.1f} fps, about {frame_count} frames")

            dets = []
            if result.boxes is not None:
                for box in result.boxes:
                    name = KEEP[int(box.cls[0])]
                    group = GROUP[name]
                    x1, y1, x2, y2 = (int(v) for v in box.xyxy[0])
                    conf = float(box.conf[0])
                    color = COLORS[name]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    draw_label(frame, f"{name} {conf:.0%}", x1, y1, color)
                    label_counts[name] += 1
                    sightings[group] += 1
                    conf_sum[group] += conf
                    dets.append({"group": group, "box": (x1, y1, x2, y2), "conf": conf})
            writer.write(frame)
            per_frame.append(dets)
            seen += 1
            if seen % 30 == 0:
                total = f"{frame_count}" if frame_count > 0 else "?"
                print(f"  {seen}/{total} frames")
        batch.clear()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        batch.append(frame)
        if len(batch) == 8:
            flush()
    flush()
    cap.release()
    if writer is not None:
        writer.release()

    if seen == 0:
        print(f"No frames read from {src}")
        return None

    # A quarter-second of hits. Shorter blips are flicker, not a real object.
    min_hits = max(5, int(round(0.25 * fps)))
    objects = count_objects(per_frame, min_hits)
    flicker, missing, eligible, flicker_by_group = flicker_rate(per_frame, width, height)
    all_sightings = sum(sightings.values())
    avg_conf = (sum(conf_sum.values()) / all_sightings) if all_sightings else None

    groups = {}
    for name in ("person", "car", "bike"):
        groups[name] = {
            "objects": objects[name],
            "sightings": sightings[name],
            "avg_conf": (conf_sum[name] / sightings[name]) if sightings[name] else None,
            "flicker": flicker_by_group[name],
        }

    stats = {
        "file": src.name,
        "output": str(dst),
        "frames": seen,
        "fps": round(fps, 2),
        "seconds": round(seen / fps, 2),
        "groups": groups,
        "avg_conf": avg_conf,
        "flicker": flicker,
        "flicker_missing": missing,
        "flicker_eligible": eligible,
        "labels": label_counts,
        "min_hits": min_hits,
    }
    print(f"Wrote {dst} ({seen} frames, codec {codec})")
    print(
        "Objects seen at least 0.25s: "
        f"person {objects['person']}, car {objects['car']}, bike {objects['bike']}"
    )
    print(
        "Box sightings: "
        + ", ".join(f"{name} {total}" for name, total in label_counts.items())
    )
    if avg_conf is None:
        print("Average confidence: no boxes")
    else:
        print(f"Average confidence: {avg_conf:.0%}")
    if flicker is None:
        print("Flicker: no in-frame boxes to compare")
    else:
        print(
            f"In-frame boxes missing on the next frame: {flicker:.0%} "
            f"({missing} of {eligible})"
        )
    print("STATS " + json.dumps(stats))
    return stats


def main():
    if len(sys.argv) < 2:
        print("Usage: .venv/bin/python detect.py path/to/street.mov [more videos...]")
        sys.exit(1)

    sources = []
    for arg in sys.argv[1:]:
        src = Path(arg)
        if not src.is_file():
            print(f"Could not find a video at {src}")
            sys.exit(1)
        sources.append(src)

    print("Loading yolov8n.pt (downloads once, about 6 MB)...")
    model = YOLO("yolov8n.pt")
    for src in sources:
        process(model, src)


if __name__ == "__main__":
    main()
