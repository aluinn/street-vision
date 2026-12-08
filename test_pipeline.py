"""Quick checks for the maths in detect.py, distance.py and tracks.py.

These use made-up boxes, so no video or YOLO model is needed.
Run:  .venv/bin/python test_pipeline.py
"""

import detect
import distance
import tracks


def test_iou():
    assert detect.iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert detect.iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    # Half overlap: 50 shared / 150 total.
    assert abs(detect.iou((0, 0, 10, 10), (5, 0, 15, 10)) - 1 / 3) < 1e-9


def test_distance():
    focal = 1000
    # 1.7 m person, 100 px tall, focal 1000 px -> 17 m.
    meters, edges, at_most = distance.estimate_distance("person", (500, 400, 540, 500), 1920, 1080, focal)
    assert abs(meters - 17) < 1e-9 and edges == [] and at_most is False
    # Cut at the bottom: distance is only a maximum.
    _, edges, at_most = distance.estimate_distance("person", (500, 900, 540, 1080), 1920, 1080, focal)
    assert edges == ["bottom"] and at_most is True
    # Cut at the left: distance is still fine, but the edge is noted.
    _, edges, at_most = distance.estimate_distance("car", (0, 400, 300, 500), 1920, 1080, focal)
    assert edges == ["left"] and at_most is False
    assert distance.format_distance(12.4, False) == "~12 m"
    assert distance.format_distance(12.4, True) == "<12 m?"
    # Portrait and landscape use the long side, so they give the same focal length.
    assert distance.focal_length_px(1920, 1080, 70) == distance.focal_length_px(1080, 1920, 70)


def test_ground_distance():
    import math
    camera = {"height_m": 1.6, "tilt_down_deg": 4.0}
    focal, frame_h = 1332, 1080
    for meters in (5, 10, 20):
        # Where feet 'meters' away appear in the picture, then back again.
        row = frame_h / 2 + focal * math.tan(math.atan(1.6 / meters) - math.radians(4))
        found = distance.ground_distance((0, 0, 0, row), camera, focal, frame_h)
        assert abs(found - meters) < 0.01, (meters, found)
    # Above the horizon: no answer.
    assert distance.ground_distance((0, 0, 0, 100), camera, focal, frame_h) is None
    # Blending: close up, the ground estimate wins over a bad height guess.
    blended = distance.combine_distances(14.0, 10.0, camera, focal)
    assert 10.0 <= blended < 10.5, blended


def test_tracking_keeps_ids():
    active, next_id = [], 1
    # A car moving right 10 px per frame keeps id 1.
    for step in range(5):
        x = 100 + step * 10
        ids, active, next_id = tracks.match_boxes(active, [{"class": "car", "box": (x, 100, x + 200, 200)}], next_id, 30)
        assert ids == [1]
    # It hides for 10 frames, then reappears where it should be: still id 1.
    for _ in range(10):
        ids, active, next_id = tracks.match_boxes(active, [], next_id, 30)
    x = 140 + 11 * 10
    ids, active, next_id = tracks.match_boxes(active, [{"class": "car", "box": (x, 100, x + 200, 200)}], next_id, 30)
    assert ids == [1], ids
    # A person in the same place is a different object.
    ids, active, next_id = tracks.match_boxes(active, [{"class": "person", "box": (x, 100, x + 60, 200)}], next_id, 30)
    assert ids == [2], ids


def test_smoothing():
    # A still person whose distance jumps on one frame: the spike is removed.
    samples = []
    for i in range(30):
        raw = 30.0 if i == 15 else 10.0
        samples.append({"t": i / 30, "box": [960, 0, 960, 0], "raw_distance_m": raw, "at_most": False})
    tracks.smooth_track(samples, 1920, 1000)
    assert all(abs(s["distance_m"] - 10) < 1e-9 for s in samples)
    assert samples[0]["x_m"] == 0 and samples[0]["z_m"] == -10
    # Walking out of the bottom of the frame: the cut-off box looks farther,
    # but the object can't be farther than when we last saw it whole.
    samples = [{"t": 0.0, "box": [960, 0, 960, 0], "raw_distance_m": 5.0, "at_most": False}]
    samples += [{"t": i / 30, "box": [960, 0, 960, 0], "raw_distance_m": 9.0, "at_most": True} for i in range(1, 10)]
    tracks.smooth_track(samples, 1920, 1000)
    assert all(s["distance_m"] <= 5.0 for s in samples)


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
    print("all checks passed")
