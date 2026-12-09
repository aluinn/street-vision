# Street Vision

A small demo inspired by self-driving car visualisations. Film a short street
video on your phone, and a web page shows the video next to a simple 3D scene
where boxes stand in for the people, cars and bikes, and move as they did.

![Street Vision showing a blurred street clip next to its 3D scene](docs/screenshot-tracked.png)

- **Left:** the video, either clean or with tracked boxes, IDs and distances.
- **Right:** a 3D view from where the phone was, with:
  - fading **trails** showing where each object was over the last 3 seconds;
  - dotted **predicted paths** showing where it may go in the next 2 seconds.
- One play/pause button and one time slider control both sides.

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![Three.js r170](https://img.shields.io/badge/three.js-r170-black) ![Licence: AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-green)

It doesn't run live. A Python script processes the video first, then the page
plays it back.

> **Everything here is an estimate.** A phone camera can't measure depth.
> Distances come from how tall each box looks, assuming typical heights
> (person 1.7 m, car 1.5 m). Expect errors of 20% or more: a van looks
> closer than it is, a child farther, and a person half-hidden behind a
> car looks much farther away.

## What's in the repo

| File | Role |
|---|---|
| `tracks.py` | The main script: detection, distance, tracking, smoothing, JSON and videos. |
| `detect.py`, `distance.py`, `lens.py`, `blur.py` | The stages on their own, plus face and plate blurring. |
| `serve.py` | Local web server for the page and the `output/` clips. |
| `index.html`, `scene.mjs` | The page: video player, controls and the 3D scene. |
| `models.mjs`, `placement.mjs` | Car, person and bike models; placement, road, trails and predictions. |
| `test_pipeline.py`, `test_placement.mjs` | Tests for the Python and JavaScript sides. |
| `vendor/` | A copy of Three.js, so the page works offline. |

## Setup (once)

You need Python 3.10 or newer.

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The YOLOv8 model (`yolov8n.pt`, about 6 MB) downloads by itself the first time.

## Use it

1. **Process a video.** Phone videos (`.mov`, `.mp4`) work as they are:

   ```sh
   .venv/bin/python tracks.py path/to/clip.mov
   ```

   Add `--blur` to blur faces and number plates (see [Privacy](#privacy)):

   ```sh
   .venv/bin/python tracks.py --blur path/to/clip.mov
   ```

   This writes into `output/`:
   - `<name>_tracks.json`, the data;
   - `<name>_original.mp4`, a clean copy that plays in any browser;
   - `<name>_tracked.mp4`, a copy with the boxes drawn on.

   It also updates `output/clips.json`, the list of clips the page offers.

2. **Start the local web server:**

   ```sh
   .venv/bin/python serve.py
   ```

3. **Open http://localhost:8000** and pick a clip. Press Ctrl+C in the terminal to stop the server.

   Tip: `http://localhost:8000/?clip=IMG_3667&t=8.5` opens a clip at 8.5 seconds, and adding `&view=tracked` shows the tracked boxes.

The page needs the server; opening `index.html` by double-clicking won't work.

## The steps on their own

Each stage can also be run alone, which is handy for learning or checking:

| Script | What it does |
|---|---|
| `detect.py clip.mov` | Stage 1: draws YOLO boxes around people, cars, bicycles and motorcycles, writing `output/<name>_boxes.mp4`. |
| `distance.py clip.mov` | Stage 2: adds a rough distance to each box, writing `output/<name>_distance.mp4`. |
| `lens.py clip.mov` | Shows the camera's field of view, read from the video file. |
| `tracks.py clip.mov` | Stage 3: stable IDs, smoothing, JSON and both videos for the page. |
| `blur.py clip.mov` | Just blurs faces and plates: `output/<name>_blurred.mp4` plus a contact sheet to check. |

## How it works

1. **Detection:** a pretrained [YOLOv8n](https://docs.ultralytics.com/) model finds people, cars, bicycles and motorcycles in each frame.
2. **Distance:** two estimates, blended.
   - **From box height:** `distance = focal length × real height ÷ box height`. The focal length comes from the lens info iPhones store in each video (a typical phone camera is assumed without it). This is about ±20%. A box cut off at the **top or bottom** looks shorter, so on its own it only gives a maximum, shown as `<12 m?`.
   - **From the ground:** `tracks.py` first works out how high the phone was held and how far it was tilted, from where people's feet appear in the picture. After that, the row where feet or wheels touch the ground gives the distance directly: lower in the picture means closer. Close up this is accurate to about ±0.3 m, and it doesn't depend on how tall the object is.
   - Each estimate counts by how reliable it usually is: the ground estimate up close, box height far away. If the feet or wheels are cut off, only box height is used.
   - A box cut off at the **left or right** keeps an honest distance, but its sideways position is less certain.
3. **Tracking:** a box gets the same ID as the track it overlaps most, after allowing for how that track was moving. An object hidden for up to 1 second (behind a pole, say) keeps its ID if it comes back near where it was expected, at a similar size. Tracks shorter than 0.25 s are dropped as flicker.
4. **Smoothing:** each track's distance and position are smoothed over about half a second, which removes single-frame jumps and wobble. The smoothing looks a quarter of a second ahead as well as behind, which is fine because this isn't live.
5. **3D scene ([Three.js](https://threejs.org/)):** the camera stands where the phone was, at 1.4 m, with the same field of view. If the phone moved or turned, the whole scene moves with it.
   - Each object is a simple model built in code from basic shapes (`models.mjs`), so there are no model files to download.
   - A coloured glow under each model matches the class colour in the tracked video.
   - Moving objects turn to face where they're going: people swing their legs and wheels spin.
   - Parked cars face along the road.
   - **The road** is worked out from where the cars are (they line up along it) and drawn with lanes, kerbs and pavements. This needs at least 3 cars; with fewer, a plain grid is shown instead. Motorcycles and bikes don't count, because they're often parked on the pavement.
   - If a noisy distance puts a person inside a car, they're moved just outside it.
6. **Trails and predictions:**
   - Trails show the last 3 seconds and fade with age.
   - Predictions fit a straight line to the last 0.8 seconds of movement and extend it 2 seconds ahead.
   - No prediction is drawn for anything standing still, or for anything moving impossibly fast for what it is. That usually means a bad distance estimate, not a speeding pedestrian.
   - Lines disappear as soon as an object leaves the view.

## Privacy

Street footage shows faces, number plates and places. Before sharing any of it:

- **Never commit videos.** `.gitignore` keeps `output/`, `.mov` and `.mp4` files out of git.
- **Blur:** `tracks.py --blur` (or `blur.py`) blurs:
  - an oval over the head of every person found;
  - the lower part of every nearby car, motorcycle, bus and truck, where number plates are.
  
  Tracking still runs on the sharp original, so blurring doesn't hurt detection. The page shows whether a clip is blurred.
- **Check by eye. Automatic blurring is not perfect.** Watch the whole blurred video before sharing. It is most likely to miss:
  - people behind car or bus windows;
  - reflections;
  - people only partly in view, or hidden behind something.
- The videos `tracks.py` writes don't carry the phone's hidden metadata (device, time). OpenCV re-encodes them without it.

## Tests

```sh
.venv/bin/python test_pipeline.py    # distance, tracking and smoothing maths
node test_placement.mjs              # 3D placement, trails and predictions (needs Node.js)
```

Neither needs a video or the YOLO model.

## Limits

- It finds only people, cars, bicycles and motorcycles. Buses and trucks aren't shown in 3D.
- The ground is assumed flat, and the road straight.
- If the phone pans, the whole scene, road included, turns with it.
- Distances assume typical sizes, so tall vans and buses read too close, and children read too far.
- Audio is dropped from the processed videos.

## Licence

This project is licensed under the **GNU AGPL-3.0** (see `LICENSE`). It
uses [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is
AGPL-3.0. Ultralytics asks that projects using it be AGPL-3.0 too, unless
they buy an enterprise licence. `vendor/three.module.js` is
[Three.js](https://threejs.org/) r170, © Three.js authors, under the MIT licence.
