"""Stage 3: stable ids, smoothed positions, and a JSON file for each video.

What it does, step by step:
  1. Run YOLO on every frame (detect.py) and estimate distance (distance.py).
  2. Give each box an id. A box on the next frame that overlaps where we
     expected the object to be gets the same id. An object can vanish for a
     few frames (hidden behind a pole) and keep its id.
  3. Drop tracks shorter than a quarter of a second (they are usually mistakes).
  4. Smooth each track over time, so shapes do not jitter.
  5. Write three files into output/:
       <name>_tracks.json    time, id, class, box, distance, position
       <name>_original.mp4   a clean copy of the video for the web page
                             (plays in every browser, no phone metadata)
       <name>_tracked.mp4    the same video with boxes, ids and distances
     and update output/clips.json, the list of clips the web page offers.

Usage:
    .venv/bin/python tracks.py path/to/clip.mov [more clips...]
    .venv/bin/python tracks.py --blur path/to/clip.mov    (blur faces and plates
        in both videos; see blur.py. Tracking still uses the sharp original.)
"""

import json
import math
import sys
from pathlib import Path

import cv2

import blur
import detect
import distance
import lens

OUT_DIR = Path("output")

# A box must overlap the expected box by this much (30%) to keep the same id.
IOU_MIN = 0.3
# How long an object can vanish (behind a car, a pole...) and keep its id, in seconds.
MAX_GAP_SECONDS = 1.0
# When an object comes back after vanishing, its box center must be within this
# many box-heights of where we expected it, and its height within 30%.
REJOIN_DISTANCE = 0.6
# Tracks seen for less than this many seconds are dropped as flicker.
MIN_SECONDS = 0.25
# Smoothing looks this many seconds before and after each moment.
SMOOTH_SECONDS = 0.25


# ---------------------------------------------------------------------------
# Step 2: matching boxes between frames
# ---------------------------------------------------------------------------

def expected_box(track):
    """Where we expect the track's box to be now, if it keeps moving the same way."""
    x1, y1, x2, y2 = track["box"]
    dx, dy = track["velocity"]
    steps = min(track["gap"] + 1, 10)  # frames since we last saw it (guess at most 10 ahead)
    return (x1 + dx * steps, y1 + dy * steps, x2 + dx * steps, y2 + dy * steps)


def rejoin_score(track, det):
    """For an object that vanished: how far (in box heights) the box is from where
    we expected it. None if it is too far or a very different size."""
    guess = expected_box(track)
    guess_h = guess[3] - guess[1]
    det_h = det["box"][3] - det["box"][1]
    if guess_h <= 0 or not 0.7 <= det_h / guess_h <= 1.3:
        return None
    gx, gy = (guess[0] + guess[2]) / 2, (guess[1] + guess[3]) / 2
    dx, dy = (det["box"][0] + det["box"][2]) / 2, (det["box"][1] + det["box"][3]) / 2
    off = ((gx - dx) ** 2 + (gy - dy) ** 2) ** 0.5 / guess_h
    return off if off <= REJOIN_DISTANCE else None


def match_boxes(active, dets, next_id, max_gap):
    """Give each detection an id. Returns (ids, active_tracks, next_id).

    active is the list of tracks we are following. Each track is a dict with
    its id, group, last box, velocity (pixels per frame) and gap (frames unseen).
    Matching happens in two rounds:
      1. boxes that overlap where we expected a track to be (the usual case);
      2. leftovers: a box near where a recently vanished track was expected,
         at a similar size (an object reappearing from behind something).
    """
    # Score every possible (track, detection) pair, best overlap first.
    pairs = []
    for ti, track in enumerate(active):
        guess = expected_box(track)
        for di, det in enumerate(dets):
            if detect.GROUP[det["class"]] != track["group"]:
                continue
            score = detect.iou(guess, det["box"])
            if score >= IOU_MIN:
                pairs.append((score, ti, di))
    pairs.sort(reverse=True)

    # Round 2 pairs come after every round 1 pair. Smaller offset is better.
    rejoin = []
    for ti, track in enumerate(active):
        if track["gap"] == 0:
            continue
        for di, det in enumerate(dets):
            if detect.GROUP[det["class"]] != track["group"]:
                continue
            off = rejoin_score(track, det)
            if off is not None:
                rejoin.append((-off, ti, di))
    rejoin.sort(reverse=True)

    ids = [None] * len(dets)
    used_tracks = set()
    for _score, ti, di in pairs + rejoin:
        if ti in used_tracks or ids[di] is not None:
            continue
        used_tracks.add(ti)
        track = active[ti]
        new_box = dets[di]["box"]
        # Velocity: how far the box center moved per frame, averaged gently.
        steps = track["gap"] + 1
        old_cx = (track["box"][0] + track["box"][2]) / 2
        old_cy = (track["box"][1] + track["box"][3]) / 2
        new_cx = (new_box[0] + new_box[2]) / 2
        new_cy = (new_box[1] + new_box[3]) / 2
        vx = (new_cx - old_cx) / steps
        vy = (new_cy - old_cy) / steps
        track["velocity"] = (0.5 * track["velocity"][0] + 0.5 * vx, 0.5 * track["velocity"][1] + 0.5 * vy)
        track["box"] = new_box
        track["gap"] = 0
        ids[di] = track["id"]

    # Tracks not seen this frame wait a few frames before we give up on them.
    still_active = []
    for ti, track in enumerate(active):
        if ti not in used_tracks:
            track["gap"] += 1
        if track["gap"] <= max_gap:
            still_active.append(track)

    # Any detection left over is a new object.
    for di, det in enumerate(dets):
        if ids[di] is None:
            still_active.append(
                {"id": next_id, "group": detect.GROUP[det["class"]], "box": det["box"],
                 "velocity": (0.0, 0.0), "gap": 0}
            )
            ids[di] = next_id
            next_id += 1
    return ids, still_active, next_id


# ---------------------------------------------------------------------------
# Step 4: smoothing
# ---------------------------------------------------------------------------

def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def smooth(values, times, half_window):
    """Average each value with its neighbours within half_window seconds.

    First a median of 5 neighbours removes single-frame spikes,
    then a plain average evens out the small wobble.
    """
    n = len(values)
    spikes_removed = [median(values[max(0, i - 2) : i + 3]) for i in range(n)]
    out = []
    for i in range(n):
        near = [spikes_removed[j] for j in range(n) if abs(times[j] - times[i]) <= half_window]
        out.append(sum(near) / len(near))
    return out


def smooth_track(samples, width, focal_px):
    """Add smoothed distance and ground position (x_m, z_m) to each sample of one track.

    The camera is at (0, 0). x is meters to the right, z is meters forward
    (negative, because the 3D scene looks down the -z axis).
    """
    # A box cut at the top or bottom looks too far away. If we saw the object
    # fully a moment ago, it can't suddenly be farther than that.
    last_full = None
    fixed = []
    for s in samples:
        d = s["raw_distance_m"]
        if s["at_most"] and last_full is not None:
            d = min(d, last_full)
        elif not s["at_most"]:
            last_full = d
        fixed.append(d)

    times = [s["t"] for s in samples]
    centers = [(s["box"][0] + s["box"][2]) / 2 for s in samples]
    dist = smooth(fixed, times, SMOOTH_SECONDS)
    cx = smooth(centers, times, SMOOTH_SECONDS)
    for s, d, c in zip(samples, dist, cx):
        s["distance_m"] = round(d, 2)
        s["x_m"] = round((c - width / 2) / focal_px * d, 2)
        s["z_m"] = round(-d, 2)


# ---------------------------------------------------------------------------
# Camera height and tilt, so the 3D camera can match the phone
# ---------------------------------------------------------------------------

# Used when a clip has too few people to measure from.
DEFAULT_CAMERA = {"height_m": 1.4, "tilt_down_deg": 0.0, "measured": False}


def estimate_camera(frames, focal_px, height):
    """Work out how high the phone was held and how far it was tilted down.

    For a person standing on flat ground, their feet appear lower in the
    picture the closer they are. With a camera h meters up:

        feet_row = horizon_row + h * (box_height / 1.7)

    Fitting a straight line through (box_height / 1.7, feet_row) for every
    fully visible person gives h (the slope) and the horizon row (where the
    line starts). The horizon's distance above the middle of the picture
    tells us the tilt.
    """
    xs, ys = [], []
    for record in frames:
        for obj in record["objects"]:
            if obj["class"] == "person" and not obj["edges"] and obj["conf"] >= 0.5:
                x1, y1, x2, y2 = obj["box"]
                xs.append((y2 - y1) / distance.HEIGHT_M["person"])
                ys.append(y2)
    if len(xs) < 30:
        return dict(DEFAULT_CAMERA)

    def fit(xs, ys):
        n = len(xs)
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0
        return slope, my - slope * mx

    # Fit, drop the worst fifth (people on steps, odd boxes), and fit again.
    for _ in range(3):
        slope, start = fit(xs, ys)
        misses = sorted(abs(y - (slope * x + start)) for x, y in zip(xs, ys))
        limit = misses[int(len(misses) * 0.8)]
        kept = [(x, y) for x, y in zip(xs, ys) if abs(y - (slope * x + start)) <= limit]
        xs, ys = [x for x, _ in kept], [y for _, y in kept]
    slope, horizon_row = fit(xs, ys)
    tilt = math.degrees(math.atan((height / 2 - horizon_row) / focal_px))
    if not (0.5 <= slope <= 4 and -30 <= tilt <= 30):
        return dict(DEFAULT_CAMERA)  # an unlikely answer: don't trust it
    return {"height_m": round(slope, 2), "tilt_down_deg": round(tilt, 1), "measured": True}


# ---------------------------------------------------------------------------
# Step 5: videos and the clip list
# ---------------------------------------------------------------------------

def label_for(obj):
    return f"#{obj['id']} {obj['class']} {distance.format_distance(obj['distance_m'], obj['at_most'])}"


def write_videos(src, frames, fps, name, blur_areas=None):
    """Read the video again and write a clean copy plus a copy with boxes and ids.

    blur_areas, if given, lists faces and plates to blur in each frame (blur.py).
    """
    clean_path = OUT_DIR / f"{name}_original.mp4"
    tracked_path = OUT_DIR / f"{name}_tracked.mp4"
    cap, _, _ = detect.open_video(src)
    clean = tracked = None
    for record in frames:
        ok, frame = cap.read()
        if not ok:
            break
        if clean is None:
            size = (frame.shape[1], frame.shape[0])
            clean = detect.open_writer(clean_path, fps, size)
            tracked = detect.open_writer(tracked_path, fps, size)
        if blur_areas is not None:
            blur.apply_blur(frame, blur.areas_near(blur_areas, record["frame"]))
        clean.write(frame)
        for obj in record["objects"]:
            x1, y1, x2, y2 = obj["box"]
            color = detect.COLORS[obj["class"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            detect.draw_label(frame, label_for(obj), x1, y1, color)
        tracked.write(frame)
    cap.release()
    if clean is not None:
        clean.release()
        tracked.release()
    return clean_path, tracked_path


def update_clip_list():
    """Write output/clips.json listing every clip that has all three files."""
    clips = []
    for data in sorted(OUT_DIR.glob("*_tracks.json")):
        name = data.name[: -len("_tracks.json")]
        original = OUT_DIR / f"{name}_original.mp4"
        tracked = OUT_DIR / f"{name}_tracked.mp4"
        if original.exists() and tracked.exists():
            blurred = json.loads(data.read_text()).get("blurred", False)
            clips.append({"name": name, "data": data.name, "original": original.name,
                          "tracked": tracked.name, "blurred": blurred})
    (OUT_DIR / "clips.json").write_text(json.dumps(clips, indent=2))
    return clips


# ---------------------------------------------------------------------------
# The whole pipeline for one video
# ---------------------------------------------------------------------------

def process(model, src, blurrer=None, name=None):
    name = name or src.stem
    OUT_DIR.mkdir(exist_ok=True)
    _, fps, _ = detect.open_video(src)
    fov, mm, lens_source = lens.long_side_fov_deg(src)
    print(f"\n{src.name}: tracking people, cars, and bikes")
    print(f"  Lens: {mm:g}mm-equivalent, {fov:.1f}° across the long side ({lens_source})")

    width = height = 0
    focal_px = None
    active = []
    next_id = 1
    frames = []  # one record per video frame
    by_id = {}   # track id -> list of its samples, to smooth later

    # Steps 1 and 2.
    for i, frame, boxes in detect.frames_with_boxes(model, src):
        if focal_px is None:
            height, width = frame.shape[:2]
            focal_px = distance.focal_length_px(width, height, fov)
        dets = []
        for det in boxes:
            meters, edges, at_most = distance.estimate_distance(det["class"], det["box"], width, height, focal_px)
            if meters is not None:
                dets.append({**det, "raw_distance_m": meters, "edges": edges, "at_most": at_most})
        ids, active, next_id = match_boxes(active, dets, next_id, round(MAX_GAP_SECONDS * fps))

        objects = []
        for det, track_id in zip(dets, ids):
            obj = {
                "id": track_id,
                "class": det["class"],
                "box": list(det["box"]),
                "raw_distance_m": round(det["raw_distance_m"], 2),
                "at_most": det["at_most"],
                "edges": det["edges"],
                "conf": round(det["conf"], 2),
                "t": round(i / fps, 3),
            }
            objects.append(obj)
            by_id.setdefault(track_id, []).append(obj)
        frames.append({"frame": i, "t": round(i / fps, 3), "objects": objects})

    if not frames:
        print(f"No frames read from {src}")
        return 1

    # Step 3: keep tracks that last long enough, and number them 1, 2, 3...
    min_frames = max(5, round(MIN_SECONDS * fps))
    kept = [samples for samples in by_id.values() if len(samples) >= min_frames]
    kept.sort(key=lambda samples: samples[0]["t"])
    new_id = {samples[0]["id"]: n for n, samples in enumerate(kept, start=1)}

    # Better distances: once we know the phone's height and tilt, also use
    # where each object touches the ground (see distance.ground_distance).
    camera = estimate_camera(frames, focal_px, height)
    if camera["measured"]:
        print(f"  Phone held about {camera['height_m']} m up, tilted {camera['tilt_down_deg']}° down")
        for samples in kept:
            for s in samples:
                if "bottom" in s["edges"]:
                    continue  # feet or wheels out of the picture: box height only
                from_ground = distance.ground_distance(s["box"], camera, focal_px, height)
                if from_ground is None:
                    continue
                from_height = None if s["at_most"] else s["raw_distance_m"]  # top cut: height is wrong
                s["raw_distance_m"] = round(distance.combine_distances(from_height, from_ground, camera, focal_px), 2)
                s["at_most"] = False

    # Step 4.
    summary = []
    for samples in kept:
        smooth_track(samples, width, focal_px)
        classes = [s["class"] for s in samples]
        main_class = max(set(classes), key=classes.count)  # most common label
        summary.append(
            {"id": new_id[samples[0]["id"]], "class": main_class, "group": detect.GROUP[main_class],
             "start": samples[0]["t"], "end": samples[-1]["t"], "frames": len(samples)}
        )
    for record in frames:
        record["objects"] = [obj for obj in record["objects"] if obj["id"] in new_id]
        for obj in record["objects"]:
            obj["id"] = new_id[obj["id"]]
            del obj["t"]  # the frame already has the time

    # Step 5.
    payload = {
        "video": name,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frames_count": len(frames),
        "seconds": round(len(frames) / fps, 2),
        "lens": {"mm_35_equivalent": mm, "long_side_fov_deg": round(fov, 2), "source": lens_source},
        "focal_px": round(focal_px, 1),
        "camera": camera,
        "assumptions": {
            "heights_m": distance.HEIGHT_M,
            "note": "Distances are estimates from box height. at_most means the box is cut "
                    "at the top or bottom, so the object is probably closer. edges lists "
                    "the frame edges a box touches. x_m and z_m are smoothed ground positions "
                    "relative to the camera.",
        },
        "blurred": blurrer is not None,
        "tracks": summary,
        "frames": frames,
    }
    data_path = OUT_DIR / f"{name}_tracks.json"
    data_path.write_text(json.dumps(payload, separators=(",", ":")))
    blur_areas = blurrer.find_all(src) if blurrer else None
    print("  Writing videos...")
    clean_path, tracked_path = write_videos(src, frames, fps, name, blur_areas)

    counts = {}
    for track in summary:
        counts[track["group"]] = counts.get(track["group"], 0) + 1
    print(f"Wrote {data_path}, {clean_path}, {tracked_path}")
    print(f"Objects followed for at least {MIN_SECONDS}s: "
          + ", ".join(f"{group} {counts.get(group, 0)}" for group in ("person", "car", "bike")))
    return 0


def main():
    args = sys.argv[1:]
    use_blur = "--blur" in args
    args = [arg for arg in args if arg != "--blur"]
    if not args:
        print("Usage: .venv/bin/python tracks.py [--blur] path/to/clip.mov [more clips...]")
        sys.exit(1)
    sources = [Path(arg) for arg in args]
    for src in sources:
        if not src.is_file():
            print(f"Could not find a video at {src}")
            sys.exit(1)
    model = detect.load_model()
    blurrer = blur.Blurrer(model) if use_blur else None
    status = 0
    for src in sources:
        status |= process(model, src, blurrer)
    clips = update_clip_list()
    print(f"\noutput/clips.json lists {len(clips)} clip(s) for the web page.")
    sys.exit(status)


if __name__ == "__main__":
    main()
