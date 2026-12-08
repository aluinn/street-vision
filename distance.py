"""Stage 2: rough distance, in meters, for each box.

A phone has no depth sensor. Distance comes from how tall the box looks:

    distance = focal_length_px * real_height_m / box_height_px

So a 1.7 m person whose box is 200 px tall, with a focal length of 1400 px,
is about 1400 * 1.7 / 200 = 12 m away. All distances are estimates:
a tall person looks closer, a child looks farther, a hill or a tilted phone
adds error. Expect roughly +/- 20% at best.

Boxes cut off by the edge of the frame:
  - cut at the TOP or BOTTOM: we only see part of the height, so the box looks
    shorter and the object looks farther than it is. The number is a maximum:
    shown as "<12 m?".
  - cut at the LEFT or RIGHT: the height is fine, but the box center is
    pulled inward, so the sideways position is less reliable.

Usage:
    .venv/bin/python distance.py path/to/clip.mov
"""

import math
import sys
from pathlib import Path

import cv2

import detect
import lens

# Typical real heights. A taller object than this will look closer than it is.
HEIGHT_M = {
    "person": 1.7,
    "bicycle": 1.1,
    "car": 1.5,
    "motorcycle": 1.2,
}

# A box this close to the frame edge (as a share of the frame) counts as cut off.
EDGE_MARGIN = 0.01


def focal_length_px(width, height, long_side_fov_deg):
    """Focal length in pixels. The field of view is measured along the long side."""
    long_side = max(width, height)
    return (long_side / 2) / math.tan(math.radians(long_side_fov_deg / 2))


def cut_edges(box, width, height):
    """Which frame edges a box touches, e.g. ["left", "bottom"]."""
    x1, y1, x2, y2 = box
    mx = width * EDGE_MARGIN
    my = height * EDGE_MARGIN
    edges = []
    if x1 <= mx:
        edges.append("left")
    if x2 >= width - mx:
        edges.append("right")
    if y1 <= my:
        edges.append("top")
    if y2 >= height - my:
        edges.append("bottom")
    return edges


def estimate_distance(name, box, width, height, focal_px):
    """Return (meters, edges, at_most), or (None, edges, False) for a tiny box.

    at_most is True when the top or bottom is cut off: the real distance is
    probably smaller than the number.
    """
    x1, y1, x2, y2 = box
    edges = cut_edges(box, width, height)
    pixel_h = y2 - y1
    if pixel_h < 4:
        return None, edges, False
    meters = focal_px * HEIGHT_M[name] / pixel_h
    at_most = "top" in edges or "bottom" in edges
    return meters, edges, at_most


def ground_distance(box, camera, focal_px, frame_height):
    """Distance from where the object touches the ground, or None.

    Once we know how high the phone was and how far it was tilted (tracks.py
    works this out), the row of the picture where feet or wheels meet the
    ground tells us the distance directly: the lower in the picture, the
    closer. Seen from height h, a point an angle a below the horizon is
    h / tan(a) meters away.

    Close up this is far more accurate than box height, and it doesn't care
    how tall the object is. Near the horizon (far away) it gets shaky.
    """
    y_bottom = box[3]
    below_horizon = math.radians(camera["tilt_down_deg"]) + math.atan((y_bottom - frame_height / 2) / focal_px)
    if below_horizon < math.radians(0.5):
        return None  # at or above the horizon: no answer
    return camera["height_m"] / math.tan(below_horizon)


def combine_distances(from_height, from_ground, camera, focal_px):
    """Blend the two estimates, trusting each one by how accurate it usually is.

    From height: about +/- 20%. From the ground: a few pixels of error in
    where the feet are, which matters more the farther away it is.
    Each estimate counts in proportion to 1 / (its error squared).
    """
    if from_ground is None:
        return from_height
    if from_height is None:
        return from_ground
    height_error = 0.2 * from_height
    pixel_error = 6
    ground_error = math.hypot(from_ground**2 / (camera["height_m"] * focal_px) * pixel_error, 0.05 * from_ground)
    w_height = 1 / height_error**2
    w_ground = 1 / ground_error**2
    return (from_height * w_height + from_ground * w_ground) / (w_height + w_ground)


def format_distance(meters, at_most):
    shown = max(1, round(meters))
    if at_most:
        return f"<{shown} m?"
    return f"~{shown} m"


def process(model, src):
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{src.stem}_distance.mp4"
    _, fps, _ = detect.open_video(src)
    fov, mm, source = lens.long_side_fov_deg(src)
    print(f"{src.name}: estimating distance for people, cars, and bikes")
    print(f"  Lens: {mm:g}mm-equivalent, {fov:.1f}° across the long side ({source})")

    writer = None
    focal_px = None
    full = {name: [] for name in HEIGHT_M}  # distances from boxes fully in frame
    cut_count = {name: 0 for name in HEIGHT_M}

    for _, frame, boxes in detect.frames_with_boxes(model, src):
        height, width = frame.shape[:2]
        if writer is None:
            focal_px = focal_length_px(width, height, fov)
            print(f"  {width}x{height} at {fps:.1f} fps, focal length {focal_px:.0f} px")
            writer = detect.open_writer(dst, fps, (width, height))
        for det in boxes:
            name = det["class"]
            meters, edges, at_most = estimate_distance(name, det["box"], width, height, focal_px)
            if meters is None:
                continue
            if edges:
                cut_count[name] += 1
            else:
                full[name].append(meters)
            x1, y1, x2, y2 = det["box"]
            color = detect.COLORS[name]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            detect.draw_label(frame, f"{name} {format_distance(meters, at_most)}", x1, y1, color)
        writer.write(frame)

    if writer is None:
        print(f"No frames read from {src}")
        return 1
    writer.release()
    print(f"Wrote {dst}")
    print("Assumed heights: " + ", ".join(f"{n} {m:.1f} m" for n, m in HEIGHT_M.items()))
    for name, values in full.items():
        if not values and not cut_count[name]:
            continue
        values.sort()
        if values:
            mid = values[len(values) // 2]
            print(f"  {name}: {len(values)} full boxes, typical {mid:.0f} m, "
                  f"{cut_count[name]} touching an edge")
        else:
            print(f"  {name}: {cut_count[name]} boxes, all touching an edge")
    return 0


def main():
    if len(sys.argv) != 2:
        print("Usage: .venv/bin/python distance.py path/to/clip.mov")
        sys.exit(1)
    src = Path(sys.argv[1])
    if not src.is_file():
        print(f"Could not find a video at {src}")
        sys.exit(1)
    sys.exit(process(detect.load_model(), src))


if __name__ == "__main__":
    main()
