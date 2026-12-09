// Draws the 3D scene and keeps it in step with the video.
//
// The video is the clock: every screen refresh we read video.currentTime and
// place every shape, trail and predicted path for that moment. So one
// play/pause button and one time slider control both sides.
import * as THREE from "./vendor/three.module.js";
import { makeModel } from "./models.mjs";
import { MAX_SPEED, poseAt, roadLayout, predictAt, samplesFor, stillSpeed, trailAt, velocityAt, vfovDeg } from "./placement.mjs";

const $ = (selector) => document.querySelector(selector);
const video = $("#clip");
const stage = $("#stage");
const labels = $("#labels");
const status = $("#status");
const privacy = $("#privacy");
const select = $("#clip-select");
const playButton = $("#play");
const scrub = $("#scrub");
const timeText = $("#time");
const trailsButton = $("#toggle-trails");
const predictButton = $("#toggle-predict");
const originalButton = $("#show-original");
const trackedButton = $("#show-tracked");


// Class colors, matching the tracked video. The models are in models.mjs.
const COLOR = {
  person: 0xff8c3c,
  car: 0x2896ff,
  bicycle: 0x5ac850,
  motorcycle: 0x3cdcc8,
};

// Vehicles that haven't moved yet face along the road (see roadLayout).
// People face the camera.
const VEHICLES = new Set(["car", "bicycle", "motorcycle"]);

// What the page is showing right now.
const view = { trails: true, predict: true, tracked: false, clip: null };

// ---------------------------------------------------------------------------
// The fixed parts of the scene: ground, grid, lights, camera, renderer
// ---------------------------------------------------------------------------

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x101820);
scene.fog = new THREE.Fog(0x101820, 45, 120);

const ground = new THREE.Mesh(new THREE.PlaneGeometry(200, 200), new THREE.MeshLambertMaterial({ color: 0x1a2430 }));
ground.rotation.x = -Math.PI / 2; // a plane starts upright; lay it flat
ground.position.set(0, 0, -60);
scene.add(ground);

const grid = new THREE.GridHelper(100, 50, 0x3d5166, 0x2a3a48); // 2 m squares
grid.position.set(0, 0.01, -40);
scene.add(grid);

scene.add(new THREE.HemisphereLight(0xb9c6d6, 0x1a2430, 0.9));
const sun = new THREE.DirectionalLight(0xffffff, 1.2);
sun.position.set(-8, 14, 6);
scene.add(sun);

// The camera stands where the phone was, looking down the street (-z).
// placeCamera sets its height and tilt for each clip.
const camera = new THREE.PerspectiveCamera(45, 16 / 9, 0.1, 250);

function placeCamera(info) {
  const height = info?.height_m ?? 1.4;
  const tilt = ((info?.tilt_down_deg ?? 0) * Math.PI) / 180;
  camera.position.set(0, height, 0);
  camera.lookAt(0, height - Math.tan(tilt), -1); // a point 1 m ahead, lower by the tilt
}

// ---------------------------------------------------------------------------
// The road: asphalt, lane markings, kerbs and pavements
// ---------------------------------------------------------------------------

const asphalt = new THREE.MeshLambertMaterial({ color: 0x1f232a });
const pavementMaterial = new THREE.MeshLambertMaterial({ color: 0x55606f });
const kerbMaterial = new THREE.MeshLambertMaterial({ color: 0x8c97a6 });
const paintMaterial = new THREE.MeshBasicMaterial({ color: 0xc9d1db });
let roadGroup = null;

// A flat rectangle on the ground: `across` and `along` are its size.
function flat(across, along, material, x, y) {
  const geometry = new THREE.PlaneGeometry(across, along);
  geometry.rotateX(-Math.PI / 2);
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.set(x, y, 0);
  return mesh;
}

// Dashes along the road at `x` (across the road): 3 m of paint, 6 m gap.
function dashes(x) {
  const count = 45;
  const geometry = new THREE.PlaneGeometry(0.15, 3);
  geometry.rotateX(-Math.PI / 2);
  const mesh = new THREE.InstancedMesh(geometry, paintMaterial, count);
  const place = new THREE.Matrix4();
  for (let i = 0; i < count; i += 1) {
    place.makeTranslation(x, 0.015, -200 + i * 9);
    mesh.setMatrixAt(i, place);
  }
  return mesh;
}

// Build the road for one clip. The group is drawn as if the road ran along
// z, then turned to the road's real direction. Inside it, x is "across the
// road" and z is "along the road".
function buildRoad(road) {
  if (roadGroup) scene.remove(roadGroup);
  roadGroup = null;
  grid.visible = !road; // the plain grid only when there's no road to show
  if (!road) return;

  const group = new THREE.Group();
  const half = road.width / 2;
  const left = road.center - half;
  const right = road.center + half;
  const LENGTH = 400;
  group.add(flat(road.width, LENGTH, asphalt, road.center, 0.005));

  // Pavements on both sides. The camera stands on one of them, so that
  // one reaches past the camera.
  for (const [edge, side] of [[left, -1], [right, 1]]) {
    // The camera is at 0. It's on this side if the edge lies between it and the road.
    const cameraThisSide = side < 0 ? edge > 0 : edge < 0;
    const pavementWidth = cameraThisSide ? Math.max(5, Math.abs(edge) + 3) : 5;
    group.add(flat(pavementWidth, LENGTH, pavementMaterial, edge + (side * pavementWidth) / 2, 0.01));
    const kerb = new THREE.Mesh(new THREE.BoxGeometry(0.25, 0.14, LENGTH), kerbMaterial);
    kerb.position.set(edge + side * 0.125, 0.07, 0);
    group.add(kerb);
    group.add(flat(0.12, LENGTH, paintMaterial, edge - side * 0.35, 0.012)); // solid edge line
  }

  // Lane dividers: lanes about 3.3 m wide.
  const lanes = Math.max(2, Math.round(road.width / 3.3));
  for (let i = 1; i < lanes; i += 1) group.add(dashes(left + (road.width * i) / lanes));

  group.rotation.y = road.heading;
  scene.add(group);
  roadGroup = group;
}

// People can't stand inside a car. If noisy distances put someone there,
// move them to the nearest point just outside it.
const PERSONAL_SPACE = 0.35;
function keepPeopleOutOfVehicles(visible) {
  const vehicles = visible.filter((a) => a.cls !== "person");
  for (const person of visible) {
    if (person.cls !== "person") continue;
    const p = person.mesh.position;
    for (const car of vehicles) {
      const c = car.mesh.position;
      const h = car.mesh.rotation.y;
      const ax = Math.sin(h); // the car's length direction
      const az = Math.cos(h);
      let along = (p.x - c.x) * ax + (p.z - c.z) * az;
      let across = (p.x - c.x) * az - (p.z - c.z) * ax;
      const halfL = car.model.footprint.length / 2 + PERSONAL_SPACE;
      const halfW = car.model.footprint.width / 2 + PERSONAL_SPACE;
      if (Math.abs(along) >= halfL || Math.abs(across) >= halfW) continue; // not inside
      // Step out through whichever side is closest.
      if (halfL - Math.abs(along) < halfW - Math.abs(across)) along = Math.sign(along || 1) * halfL;
      else across = Math.sign(across || 1) * halfW;
      p.set(c.x + along * ax + across * az, 0, c.z + along * az - across * ax);
    }
  }
}

const renderer = new THREE.WebGLRenderer({ canvas: $("#view"), antialias: true });
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));


// ---------------------------------------------------------------------------
// Flat strips on the ground, used for trails (solid) and predictions (dashes)
// ---------------------------------------------------------------------------

// A strip is a mesh of quads lying on the ground. Each corner has its own
// color with transparency (RGBA), which is how the lines fade.
function makeStrip(maxQuads, color, height) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(maxQuads * 4 * 3), 3));
  geometry.setAttribute("color", new THREE.BufferAttribute(new Float32Array(maxQuads * 4 * 4), 4));
  const index = [];
  for (let q = 0; q < maxQuads; q += 1) {
    const a = q * 4;
    index.push(a, a + 1, a + 2, a + 2, a + 1, a + 3);
  }
  geometry.setIndex(index);
  const material = new THREE.MeshBasicMaterial({
    vertexColors: true, transparent: true, depthWrite: false, side: THREE.DoubleSide,
  });
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false; // its points change every frame
  mesh.renderOrder = 1;
  mesh.visible = false;
  return { mesh, maxQuads, rgb: new THREE.Color(color), height };
}

// Fill a strip with quads. Each segment is {a, b, alphaA, alphaB}, where a
// and b are ground points {x, z}. The strip stands up like a low ribbon:
// seen from a phone at chest height, a flat line on the ground would look
// almost invisible. Far away ribbons are taller so they stay visible.
function drawSegments(strip, segments) {
  const pos = strip.mesh.geometry.attributes.position;
  const col = strip.mesh.geometry.attributes.color;
  let q = 0;
  for (const { a, b, alphaA, alphaB } of segments) {
    if (q >= strip.maxQuads) break;
    if (Math.hypot(b.x - a.x, b.z - a.z) < 1e-4) continue;
    [[a, alphaA], [b, alphaB]].forEach(([p, alpha], k) => {
      const tall = 0.06 + 0.012 * Math.abs(p.z);
      const v = q * 4 + k * 2;
      pos.setXYZ(v, p.x, strip.height, p.z); // bottom edge
      pos.setXYZ(v + 1, p.x, strip.height + tall, p.z); // top edge
      col.setXYZW(v, strip.rgb.r, strip.rgb.g, strip.rgb.b, alpha);
      col.setXYZW(v + 1, strip.rgb.r, strip.rgb.g, strip.rgb.b, alpha);
    });
    q += 1;
  }
  strip.mesh.geometry.setDrawRange(0, q * 6);
  pos.needsUpdate = true;
  col.needsUpdate = true;
  strip.mesh.visible = q > 0;
}

function drawTrail(strip, points) {
  // Solid line: every point joined to the next. Opacity drops with age.
  const fade = (age) => 0.85 * Math.max(0, 1 - age / 3);
  const segments = [];
  for (let i = 1; i < points.length; i += 1) {
    segments.push({ a: points[i - 1], b: points[i], alphaA: fade(points[i - 1].age), alphaB: fade(points[i].age) });
  }
  drawSegments(strip, segments);
}

function drawPrediction(strip, points) {
  // Dotted line: join every other pair of points, leaving gaps between.
  const fade = (ahead) => 0.9 * (1 - ahead / 2.6);
  const segments = [];
  for (let i = 1; i < points.length; i += 2) {
    segments.push({ a: points[i - 1], b: points[i], alphaA: fade(points[i - 1].ahead), alphaB: fade(points[i].ahead) });
  }
  drawSegments(strip, segments);
}

// ---------------------------------------------------------------------------
// One "actor" per tracked object: a box, a label, a trail and a prediction
// ---------------------------------------------------------------------------

let actors = [];

function clearActors() {
  for (const actor of actors) {
    scene.remove(actor.mesh, actor.trail.mesh, actor.prediction.mesh);
    actor.trail.mesh.geometry.dispose();
    actor.trail.mesh.material.dispose();
    actor.prediction.mesh.geometry.dispose();
    actor.prediction.mesh.material.dispose();
    actor.label.remove();
  }
  actors = [];
}

function buildActors(data) {
  clearActors();
  const tracks = samplesFor(data);
  const road = roadLayout(tracks);
  buildRoad(road);
  const parkedHeading = road ? road.heading : Math.PI / 2; // side-on if we don't know
  for (const track of tracks.values()) {
    const cls = COLOR[track.class] ? track.class : "car";
    const model = makeModel(cls, COLOR[cls]);
    const mesh = model.group;
    mesh.visible = false;
    mesh.rotation.y = VEHICLES.has(cls) ? parkedHeading : 0;
    const trail = makeStrip(200, COLOR[cls], 0.03);
    const prediction = makeStrip(20, COLOR[cls], 0.04);
    scene.add(mesh, trail.mesh, prediction.mesh);
    const label = document.createElement("div");
    label.className = "tag";
    label.hidden = true;
    labels.append(label);
    actors.push({ id: track.id, cls, model, height: model.height, samples: track.samples, mesh, trail, prediction, label });
  }
}

// ---------------------------------------------------------------------------
// Drawing one moment in time
// ---------------------------------------------------------------------------

function formatDistance(meters, atMost) {
  const shown = Math.max(1, Math.round(meters));
  return atMost ? `<${shown} m?` : `~${shown} m`;
}

const scratch = new THREE.Vector3();
function toScreen(x, y, z) {
  scratch.set(x, y, z).project(camera);
  if (scratch.z < -1 || scratch.z > 1) return null; // behind the camera or too far
  return { x: (scratch.x * 0.5 + 0.5) * stage.clientWidth, y: (-scratch.y * 0.5 + 0.5) * stage.clientHeight };
}

// Turn smoothly instead of snapping: cover a fifth of the remaining turn
// each screen refresh, going the short way round.
function turnTowards(mesh, target) {
  let diff = target - mesh.rotation.y;
  diff = Math.atan2(Math.sin(diff), Math.cos(diff)); // wrap to -180°..180°
  mesh.rotation.y += diff * 0.2;
}

function show(t) {
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  const labeled = [];
  const shown = []; // visible actors, with what their labels should say

  for (const actor of actors) {
    const pose = poseAt(actor.samples, t);
    if (!pose) {
      // Out of view: hide everything, so no old lines are left behind.
      actor.mesh.visible = false;
      actor.trail.mesh.visible = false;
      actor.prediction.mesh.visible = false;
      actor.label.hidden = true;
      continue;
    }
    actor.mesh.visible = true;

    // Is it moving? Same rules as the predicted path: not when standing
    // still, and not at speeds too fast to be real.
    const v = velocityAt(actor.samples, t);
    const speed = v ? Math.hypot(v.vx, v.vz) : 0;
    const moving = speed >= stillSpeed(pose.distance) && speed <= (MAX_SPEED[actor.cls] ?? 25);
    if (moving) turnTowards(actor.mesh, Math.atan2(v.vx, v.vz));
    actor.model.animate(t, moving ? speed : 0);

    // The distance is to the nearest part of the object, but the model is
    // centered. Move it back from the camera by half its depth as seen
    // from here, so its front is where the object was measured.
    const away = Math.hypot(pose.x, pose.z) || 1;
    const rx = pose.x / away;
    const rz = pose.z / away;
    const heading = actor.mesh.rotation.y;
    const along = Math.abs(rx * Math.sin(heading) + rz * Math.cos(heading));
    const across = Math.abs(rx * Math.cos(heading) - rz * Math.sin(heading));
    const half = (along * actor.model.footprint.length + across * actor.model.footprint.width) / 2;
    actor.mesh.position.set(pose.x + rx * half, 0, pose.z + rz * half);

    // Trails only for things that really went somewhere: someone standing
    // still would just leave a smudge of distance-estimate wobble.
    const trail = view.trails ? trailAt(actor.samples, t) : [];
    const travelled = trail.length > 1 ? Math.hypot(trail.at(-1).x - trail[0].x, trail.at(-1).z - trail[0].z) : 0;
    if (travelled >= 1) drawTrail(actor.trail, trail);
    else actor.trail.mesh.visible = false;

    const guess = view.predict ? predictAt(actor.samples, t, actor.cls) : null;
    if (guess) {
      drawPrediction(actor.prediction, guess.points);
    } else {
      actor.prediction.mesh.visible = false;
    }

    shown.push({ actor, pose });
  }

  keepPeopleOutOfVehicles(shown.map((item) => item.actor));

  for (const { actor, pose } of shown) {
    const at = actor.mesh.position;
    const point = toScreen(at.x, actor.height + 0.2, at.z);
    if (point && point.x >= 0 && point.x <= width && point.y >= 0 && point.y <= height) {
      actor.label.textContent = `#${actor.id} ${actor.cls} ${formatDistance(pose.distance, pose.atMost)}`;
      labeled.push({ actor, point, distance: pose.distance });
    } else {
      actor.label.hidden = true;
    }
  }

  // Nearer objects get their label first; a label that would overlap one
  // already placed is hidden.
  labeled.sort((a, b) => a.distance - b.distance);
  const placed = []; // rectangles of labels already shown
  for (const { actor, point } of labeled) {
    actor.label.hidden = false;
    const w = actor.label.offsetWidth;
    const h = actor.label.offsetHeight;
    // Centered above the shape, but kept inside the picture.
    const left = Math.min(Math.max(point.x - w / 2, 2), width - w - 2);
    const rect = { left, right: left + w, top: point.y - h, bottom: point.y };
    const overlaps = placed.some((r) => rect.left < r.right + 4 && rect.right + 4 > r.left && rect.top < r.bottom && rect.bottom > r.top);
    if (overlaps) {
      actor.label.hidden = true;
      continue;
    }
    placed.push(rect);
    actor.label.style.left = `${left}px`;
    actor.label.style.top = `${rect.top}px`;
  }
  renderer.render(scene, camera);
}

// ---------------------------------------------------------------------------
// Controls: one play button and one slider for both sides
// ---------------------------------------------------------------------------

function formatTime(seconds) {
  const s = Math.max(0, seconds || 0);
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, "0")}`;
}

function updateControls() {
  const playing = !video.paused && !video.ended;
  playButton.textContent = playing ? "❚❚ Pause" : "▶ Play";
  playButton.setAttribute("aria-label", playing ? "Pause" : "Play");
  const duration = video.duration || 0;
  if (!scrubbing) scrub.value = duration ? String(video.currentTime / duration) : "0";
  timeText.textContent = `${formatTime(video.currentTime)} / ${formatTime(duration)}`;
}

function togglePlay() {
  if (video.paused || video.ended) video.play().catch(() => {});
  else video.pause();
}

let scrubbing = false;
scrub.addEventListener("pointerdown", () => { scrubbing = true; });
scrub.addEventListener("pointerup", () => { scrubbing = false; });
scrub.addEventListener("input", () => {
  if (video.duration) video.currentTime = Number(scrub.value) * video.duration;
});
playButton.addEventListener("click", togglePlay);
document.addEventListener("keydown", (event) => {
  const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(event.target.tagName) && event.target.type !== "range";
  if (event.code === "Space" && !typing) {
    event.preventDefault();
    togglePlay();
  }
});
for (const name of ["play", "pause", "ended", "loadedmetadata"]) video.addEventListener(name, updateControls);

function setPressed(button, on) {
  button.setAttribute("aria-pressed", String(on));
}
trailsButton.addEventListener("click", () => {
  view.trails = !view.trails;
  setPressed(trailsButton, view.trails);
});
predictButton.addEventListener("click", () => {
  view.predict = !view.predict;
  setPressed(predictButton, view.predict);
});

// Swap the left video between the clean copy and the one with boxes,
// keeping the same moment and play state.
function setVideoFile(file) {
  const at = video.currentTime;
  const wasPlaying = !video.paused && !video.ended;
  video.src = `output/${file}`;
  video.addEventListener("loadedmetadata", () => {
    video.currentTime = at;
    if (wasPlaying) video.play().catch(() => {});
  }, { once: true });
}
function showTracked(on) {
  view.tracked = on;
  setPressed(originalButton, !on);
  setPressed(trackedButton, on);
  if (view.clip) setVideoFile(on ? view.clip.tracked : view.clip.original);
}
originalButton.addEventListener("click", () => showTracked(false));
trackedButton.addEventListener("click", () => showTracked(true));

// ---------------------------------------------------------------------------
// Loading clips
// ---------------------------------------------------------------------------

function resize() {
  const width = stage.clientWidth;
  const height = stage.clientHeight;
  if (width < 2 || height < 2) return;
  renderer.setSize(width, height, false);
  camera.aspect = width / height;
  camera.updateProjectionMatrix();
}

async function loadClip(clip, startAt = 0) {
  status.textContent = "";
  video.pause();
  const response = await fetch(`output/${clip.data}`);
  if (!response.ok) throw new Error(`Could not load output/${clip.data}. Run tracks.py again.`);
  const data = await response.json();

  view.clip = clip;
  privacy.textContent = data.blurred
    ? "Faces and number plates are blurred in this clip."
    : "Not blurred: don't share this clip publicly without running tracks.py --blur.";
  privacy.className = data.blurred ? "privacy ok" : "privacy warn";
  document.documentElement.style.setProperty("--aspect", `${data.width} / ${data.height}`);
  camera.fov = vfovDeg(data.width, data.height, data.focal_px);
  placeCamera(data.camera);
  buildActors(data);
  resize();

  video.src = `output/${view.tracked ? clip.tracked : clip.original}`;
  video.addEventListener("loadedmetadata", () => { video.currentTime = startAt; }, { once: true });
  const url = new URL(location.href);
  url.searchParams.set("clip", clip.name);
  history.replaceState(null, "", url);
}

function tick() {
  show(video.currentTime || 0);
  updateControls();
  requestAnimationFrame(tick);
}

async function main() {
  if (location.protocol === "file:") {
    throw new Error("This page needs the small local server.\nIn Terminal, in the project folder, run:  python3 serve.py\nThen open http://localhost:8000");
  }
  const response = await fetch("output/clips.json");
  if (!response.ok) {
    throw new Error("No clips yet. Make one with:\n  .venv/bin/python tracks.py path/to/clip.mov");
  }
  const clips = await response.json();
  if (!clips.length) throw new Error("output/clips.json is empty. Run tracks.py on a video first.");

  for (const clip of clips) select.append(new Option(clip.name, clip.name));
  const params = new URLSearchParams(location.search);
  const first = clips.find((clip) => clip.name === params.get("clip")) || clips[0];
  select.value = first.name;
  select.addEventListener("change", () => {
    const clip = clips.find((c) => c.name === select.value);
    loadClip(clip).catch((error) => { status.textContent = error.message; });
  });

  new ResizeObserver(resize).observe(stage);
  // ?view=tracked opens with the tracked boxes; ?t=8.5 opens at 8.5 seconds.
  if (params.get("view") === "tracked") showTracked(true);
  await loadClip(first, Number(params.get("t")) || 0);
  requestAnimationFrame(tick);
}

main().catch((error) => {
  status.textContent = error.message || String(error);
});
