"""Stage 3: stable ids and a JSON file for one video.

Each person, car, or bike keeps the same id while it stays in view.
A box that vanishes for a few frames and comes back keeps its id.
Tracks shorter than a quarter of a second are left out.

The web page reads output/<name>_tracks.json. Every frame lists
time, class, box, and distance for the objects still in view.

Usage:
    .venv/bin/python tracks.py output/IMG_3667.MOV
"""

import json
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

import detect
import distance


def match_tracks(active, next_id, dets):
    """Attach a stable id to each detection. Update the live track list."""
    pairs = []
    for ti, track in enumerate(active):
        for bi, det in enumerate(dets):
            if det["group"] != track["group"]:
                continue
            score = detect.iou(track["box"], det["box"])
            if score >= detect.IOU_MIN:
                pairs.append((score, ti, bi))
    pairs.sort(reverse=True)

    matched_tracks = set()
    matched_boxes = set()
    ids = [None] * len(dets)
    for _score, ti, bi in pairs:
        if ti in matched_tracks or bi in matched_boxes:
            continue
        matched_tracks.add(ti)
        matched_boxes.add(bi)
        track = active[ti]
        track["box"] = dets[bi]["box"]
        track["gap"] = 0
        track["hits"] += 1
        label = dets[bi]["class"]
        track["labels"][label] = track["labels"].get(label, 0) + 1
        ids[bi] = track["id"]

    still = []
    for ti, track in enumerate(active):
        if ti in matched_tracks:
            still.append(track)
            continue
        track["gap"] += 1
        if track["gap"] <= detect.MAX_GAP:
            still.append(track)
    active = still

    for bi, det in enumerate(dets):
        if bi in matched_boxes:
            continue
        track = {
            "id": next_id,
            "group": det["group"],
            "box": det["box"],
            "gap": 0,
            "hits": 1,
            "labels": {det["class"]: 1},
        }
        ids[bi] = next_id
        next_id += 1
        active.append(track)

    return ids, active, next_id


def majority_label(labels):
    return max(labels.items(), key=lambda item: item[1])[0]


def process(model, src):
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{src.stem}_tracks.json"

    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    if not cap.isOpened():
        print(f"Could not open {src}. Export it as an H.264 .mp4 and try again.")
        return 1

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1:
        fps = 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"{src.name}: tracking people, cars, and bikes")

    width = height = 0
    focal_px = None
    seen = 0
    active = []
    next_id = 1
    # id -> track record, so short tracks can be dropped after the whole clip.
    tracks = {}
    frames = []
    batch = []
    batch_index = []

    def flush():
        nonlocal width, height, focal_px, seen, active, next_id
        if not batch:
            return
        results = model.predict(batch, classes=list(detect.KEEP), conf=0.35, verbose=False)
        for frame_i, frame, result in zip(batch_index, batch, results):
            if focal_px is None:
                height, width = frame.shape[:2]
                focal_px = distance.focal_length_px(width)
                print(f"  {width}x{height} at {fps:.1f} fps, about {frame_count} frames")

            dets = []
            if result.boxes is not None:
                for box in result.boxes:
                    name = detect.KEEP[int(box.cls[0])]
                    xyxy = tuple(int(v) for v in box.xyxy[0])
                    meters, clipped = distance.estimate_distance(name, xyxy, height, focal_px)
                    if meters is None:
                        continue
                    dets.append(
                        {
                            "class": name,
                            "group": detect.GROUP[name],
                            "box": list(xyxy),
                            "distance_m": round(meters, 1),
                            "clipped": clipped,
                            "conf": round(float(box.conf[0]), 2),
                        }
                    )

            ids, active, next_id = match_tracks(active, next_id, dets)
            objects = []
            for det, track_id in zip(dets, ids):
                record = tracks.get(track_id)
                if record is None:
                    record = {
                        "id": track_id,
                        "group": det["group"],
                        "labels": {},
                        "hits": 0,
                        "start": round(frame_i / fps, 3),
                        "end": round(frame_i / fps, 3),
                    }
                    tracks[track_id] = record
                record["hits"] += 1
                record["end"] = round(frame_i / fps, 3)
                record["labels"][det["class"]] = record["labels"].get(det["class"], 0) + 1
                objects.append(
                    {
                        "id": track_id,
                        "class": det["class"],
                        "box": det["box"],
                        "distance_m": det["distance_m"],
                        "clipped": det["clipped"],
                        "conf": det["conf"],
                    }
                )

            frames.append(
                {
                    "frame": frame_i,
                    "t": round(frame_i / fps, 3),
                    "objects": objects,
                }
            )
            seen += 1
            if seen % 30 == 0:
                total = f"{frame_count}" if frame_count > 0 else "?"
                print(f"  {seen}/{total} frames")
        batch.clear()
        batch_index.clear()

    frame_i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        batch.append(frame)
        batch_index.append(frame_i)
        frame_i += 1
        if len(batch) == 8:
            flush()
    flush()
    cap.release()

    if seen == 0:
        print(f"No frames read from {src}")
        return 1

    min_hits = max(5, int(round(0.25 * fps)))
    kept = [track for track in tracks.values() if track["hits"] >= min_hits]
    kept.sort(key=lambda track: (track["start"], track["id"]))
    remap = {track["id"]: index for index, track in enumerate(kept, start=1)}

    for frame in frames:
        frame["objects"] = [
            {**obj, "id": remap[obj["id"]]}
            for obj in frame["objects"]
            if obj["id"] in remap
        ]

    summary = []
    counts = {"person": 0, "car": 0, "bike": 0}
    for new_id, track in enumerate(kept, start=1):
        label = majority_label(track["labels"])
        counts[track["group"]] += 1
        summary.append(
            {
                "id": new_id,
                "class": label,
                "group": track["group"],
                "start": track["start"],
                "end": track["end"],
                "frames": track["hits"],
            }
        )

    payload = {
        "video": src.name,
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "frames_count": seen,
        "seconds": round(seen / fps, 2),
        "min_hits": min_hits,
        "assumptions": {
            "hfov_deg": distance.HFOV_DEG,
            "heights_m": distance.HEIGHT_M,
            "note": "Distance is box height scaled by a typical phone camera. clipped means the box touches the top or bottom.",
        },
        "tracks": summary,
        "frames": frames,
    }
    dst.write_text(json.dumps(payload))
    print(f"Wrote {dst}")
    print(
        "Tracks kept at least 0.25s: "
        f"person {counts['person']}, car {counts['car']}, bike {counts['bike']}"
    )
    print(f"Ids run from 1 to {len(summary)}. Shorter blips were dropped.")
    return 0


def main():
    if len(sys.argv) != 2:
        print("Usage: .venv/bin/python tracks.py output/IMG_3667.MOV")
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
