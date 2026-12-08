"""Blur faces and number plates before sharing footage.

How it finds them:
  - Faces: YOLO finds each person (at a higher resolution and a lower
    confidence than detect.py, so distant people are found too). We blur a
    generous oval at the top of each person's box, where the head is.
    (A YOLO "pose" model that finds eyes and noses was tried first, but it
    missed two thirds of the people in a busy street.)
  - Number plates: there is no plate detector in YOLO, so we play safe and
    blur the lower part of every nearby car, motorcycle, bus and truck,
    where plates are. It looks heavy-handed, but it doesn't miss plates.
  - Each blurred area is also used for 3 frames before and after, so a face
    the detector misses for a frame or two doesn't flash into view.
  - People and vehicles too small to recognize are left alone.

THIS IS NOT PERFECT. Always watch the result before sharing. Look out for
faces behind car or bus windows, reflections, and people at the very edge.

Usage:
    .venv/bin/python blur.py path/to/clip.mov
writes output/<name>_blurred.mp4 and output/<name>_blur_check.jpg
(one frame per second, for a quick check). To make a blurred web demo, run
    .venv/bin/python tracks.py --blur path/to/clip.mov
"""

import sys
from pathlib import Path

import cv2
import numpy as np

import detect

PERSON = 0
# COCO ids: car, motorcycle, bus, truck. (Bicycles have no plates.)
VEHICLES = [2, 3, 5, 7]
# Much lower than detect.py, because missing a face is worse than an extra blur.
CONFIDENCE = 0.1
# Run detection at a higher resolution, so small faces are found.
IMAGE_SIZE = 1280
# Skip people and vehicles smaller than this (in pixels): too small to recognize.
MIN_PERSON_HEIGHT = 40
MIN_VEHICLE_WIDTH = 80
# Use each blur area for this many frames before and after it was found.
HOLD_FRAMES = 3


class Blurrer:
    def __init__(self, model=None):
        # tracks.py passes in the YOLO model it already loaded.
        self.model = model or detect.load_model()

    def find_areas(self, frame):
        """Return areas to blur in one frame: (shape, x1, y1, x2, y2)."""
        areas = []
        result = self.model.predict(frame, classes=[PERSON] + VEHICLES, conf=CONFIDENCE,
                                     imgsz=IMAGE_SIZE, verbose=False)[0]
        for (x1, y1, x2, y2), cls in zip(result.boxes.xyxy.tolist(), result.boxes.cls.tolist()):
            w, h = x2 - x1, y2 - y1
            if int(cls) == PERSON:
                if h < MIN_PERSON_HEIGHT:
                    continue
                # Head size: about a fifth of a standing person's height. If the
                # person is cut off at the bottom the box is short, so also go
                # by its width (shoulders are about two heads wide).
                size = max(0.22 * h, 0.5 * w)
                cx = (x1 + x2) / 2
                areas.append(("oval", cx - 0.75 * size, y1 - 0.15 * size, cx + 0.75 * size, y1 + 1.1 * size))
            elif w >= MIN_VEHICLE_WIDTH:
                areas.append(("rect", x1, y1 + 0.45 * h, x2, y2))
        return areas

    def find_all(self, src):
        """Areas for every frame of a video (one list per frame)."""
        cap, _, frame_count = detect.open_video(src)
        print(f"{src.name}: finding faces and plates")
        all_areas = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            all_areas.append(self.find_areas(frame))
            if len(all_areas) % 60 == 0:
                print(f"  {len(all_areas)}/{frame_count} frames")
        cap.release()
        return all_areas


def areas_near(all_areas, i):
    """Areas found in frame i and the frames just before and after it."""
    out = []
    for j in range(max(0, i - HOLD_FRAMES), min(len(all_areas), i + HOLD_FRAMES + 1)):
        out.extend(all_areas[j])
    return out


def apply_blur(frame, areas):
    """Blur the given areas of a frame, in place. Heavy blur: nothing readable survives."""
    if not areas:
        return frame
    height, width = frame.shape[:2]
    mask = np.zeros((height, width), dtype=np.uint8)
    for shape, x1, y1, x2, y2 in areas:
        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(width - 1, int(x2)), min(height - 1, int(y2))
        if x2 <= x1 or y2 <= y1:
            continue
        if shape == "oval":
            center = ((x1 + x2) // 2, (y1 + y2) // 2)
            axes = (max(1, (x2 - x1) // 2), max(1, (y2 - y1) // 2))
            cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        else:
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
    # Shrink, blur and grow the whole frame: a very strong blur, quickly.
    small = cv2.resize(frame, (max(1, width // 16), max(1, height // 16)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (5, 5), 0)
    blurred = cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    frame[mask > 0] = blurred[mask > 0]
    return frame


def check_sheet(path, frames):
    """Save small copies of some frames side by side, for a quick look."""
    if not frames:
        return
    tiles = [cv2.resize(f, (480, int(480 * f.shape[0] / f.shape[1]))) for f in frames]
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + 4]) for i in range(0, len(tiles), 4)]
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    if len(sys.argv) != 2:
        print("Usage: .venv/bin/python blur.py path/to/clip.mov")
        sys.exit(1)
    src = Path(sys.argv[1])
    if not src.is_file():
        print(f"Could not find a video at {src}")
        sys.exit(1)
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)
    dst = out_dir / f"{src.stem}_blurred.mp4"

    all_areas = Blurrer().find_all(src)
    cap, fps, _ = detect.open_video(src)
    writer = None
    samples = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if writer is None:
            writer = detect.open_writer(dst, fps, (frame.shape[1], frame.shape[0]))
        apply_blur(frame, areas_near(all_areas, i))
        writer.write(frame)
        if i % round(fps) == 0:
            samples.append(frame.copy())
        i += 1
    cap.release()
    if writer is not None:
        writer.release()
    sheet = out_dir / f"{src.stem}_blur_check.jpg"
    check_sheet(sheet, samples)
    print(f"Wrote {dst} and {sheet}")
    print("Watch the whole video before sharing it. Automatic blurring can miss things.")


if __name__ == "__main__":
    main()
