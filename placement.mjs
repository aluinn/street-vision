// The maths behind the 3D scene. No drawing here, so test_placement.mjs can
// check it with Node, without a browser.
//
// World layout (meters), matching tracks.py:
//   the camera stands at x = 0, z = 0
//   +x is to the right of the picture
//   -z is straight ahead, down the street
//   y is up; the ground is y = 0

// tracks.py keeps a track alive through gaps of up to 1 second
// (an object hidden behind something). Longer gaps hide the shape.
export const MAX_GAP = 1.05;

export const TRAIL_SECONDS = 3;
export const PREDICT_SECONDS = 2;
// Movement over this window decides the predicted direction and speed.
export const PREDICT_HISTORY = 0.8;

// Camera field of view, top to bottom, that matches the video's sideways view.
export function vfovDeg(width, height, focalPx) {
  return (2 * Math.atan(height / 2 / focalPx) * 180) / Math.PI;
}

// Turn the JSON into one list of samples per track, sorted by time.
export function samplesFor(data) {
  const byId = new Map();
  for (const track of data.tracks) byId.set(track.id, { ...track, samples: [] });
  for (const frame of data.frames) {
    for (const obj of frame.objects) {
      const track = byId.get(obj.id);
      if (!track) continue;
      track.samples.push({
        t: frame.t,
        x: obj.x_m,
        z: obj.z_m,
        distance: obj.distance_m,
        atMost: obj.at_most,
        edges: obj.edges,
      });
    }
  }
  return byId;
}

// Index of the last sample at or before time t (-1 if none). Binary search.
function lastIndexAtOrBefore(samples, t) {
  let lo = 0;
  let hi = samples.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo - 1;
}

// Where the object is at time t, blending between the two nearest samples.
// null means "not in view right now".
export function poseAt(samples, t, maxGap = MAX_GAP) {
  const i = lastIndexAtOrBefore(samples, t);
  if (i < 0) return null;
  const prev = samples[i];
  const next = samples[i + 1];
  if (!next) return t - prev.t <= 1 / 20 ? { ...prev, t } : null; // last frame
  if (next.t - prev.t > maxGap) return null;
  const u = (t - prev.t) / (next.t - prev.t);
  return {
    t,
    x: prev.x + (next.x - prev.x) * u,
    z: prev.z + (next.z - prev.z) * u,
    distance: prev.distance + (next.distance - prev.distance) * u,
    atMost: u < 0.5 ? prev.atMost : next.atMost,
    edges: u < 0.5 ? prev.edges : next.edges,
  };
}

// Samples from the last `seconds` before t, oldest first, stopping at any
// gap: an object that left and came back starts a fresh trail.
function recent(samples, t, seconds, maxGap = MAX_GAP) {
  const out = [];
  let i = lastIndexAtOrBefore(samples, t);
  let newer = t;
  while (i >= 0 && t - samples[i].t <= seconds && newer - samples[i].t <= maxGap) {
    out.push(samples[i]);
    newer = samples[i].t;
    i -= 1;
  }
  return out.reverse();
}

// Motion trail: points from the last 3 seconds up to now. Each point has an
// age in seconds (0 = now) so the drawing can fade older parts.
export function trailAt(samples, t, seconds = TRAIL_SECONDS) {
  const now = poseAt(samples, t);
  if (!now) return [];
  const points = recent(samples, t, seconds).map((s) => ({ x: s.x, z: s.z, age: t - s.t }));
  points.push({ x: now.x, z: now.z, age: 0 });
  return points;
}

// Average velocity (meters per second) over the recent past, using a
// straight-line fit. Returns null if there isn't enough history yet.
export function velocityAt(samples, t, history = PREDICT_HISTORY) {
  const pts = recent(samples, t, history);
  if (pts.length < 6 || t - pts[0].t < history * 0.6) return null;
  const n = pts.length;
  const mt = pts.reduce((sum, p) => sum + p.t, 0) / n;
  const mx = pts.reduce((sum, p) => sum + p.x, 0) / n;
  const mz = pts.reduce((sum, p) => sum + p.z, 0) / n;
  let tt = 0;
  let tx = 0;
  let tz = 0;
  for (const p of pts) {
    tt += (p.t - mt) ** 2;
    tx += (p.t - mt) * (p.x - mx);
    tz += (p.t - mt) * (p.z - mz);
  }
  if (tt === 0) return null;
  return { vx: tx / tt, vz: tz / tt };
}

// Below this speed an object counts as standing still. Far objects get a
// bigger allowance, because their distance estimate wobbles more.
export function stillSpeed(distance) {
  return 0.6 + 0.04 * distance;
}

// Faster than this (meters per second) is more likely a bad distance estimate
// than real movement, so we don't predict. A runner is about 6 m/s.
export const MAX_SPEED = { person: 7, bicycle: 15, motorcycle: 25, car: 25 };

// Predicted path: where the object will be over the next 2 seconds if it
// keeps its recent speed and direction. null if it's standing still,
// moving impossibly fast, not in view, or we haven't seen it long enough.
export function predictAt(samples, t, cls = "car", seconds = PREDICT_SECONDS, step = 0.1) {
  const now = poseAt(samples, t);
  if (!now) return null;
  const v = velocityAt(samples, t);
  if (!v) return null;
  const speed = Math.hypot(v.vx, v.vz);
  if (speed < stillSpeed(now.distance)) return null;
  if (speed > (MAX_SPEED[cls] ?? 25)) return null;
  const points = [];
  for (let ahead = 0; ahead <= seconds + 1e-9; ahead += step) {
    points.push({ x: now.x + v.vx * ahead, z: now.z + v.vz * ahead, ahead });
  }
  return { points, speed };
}
