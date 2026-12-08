// The only conversion from a detection box into the 3D scene.
//
// The camera sits where the phone was:
//   +X  image right
//   +Y  up
//   -Z  down the street, in front of the camera
//
// distance.py uses the same focal length:
//   x = (box_center_x - width / 2) / focal_px * distance
//   z = -distance

export function focalLengthPx(width, hfovDeg) {
  return width / 2 / Math.tan((hfovDeg * Math.PI) / 360);
}

export function worldFromBox(cx, distance, width, hfovDeg) {
  const focal = focalLengthPx(width, hfovDeg);
  const x = ((cx - width / 2) / focal) * distance;
  return { x, z: -distance };
}

// Keep the phone's horizontal field of view when the canvas aspect changes.
export function vfovDeg(hfovDeg, aspect) {
  const halfH = Math.tan((hfovDeg * Math.PI) / 360);
  return (Math.atan(halfH / aspect) * 360) / Math.PI;
}

// samples are sorted by time. A gap hides the shape instead of stretching it.
export function poseAt(samples, t, maxGap = 0.4) {
  const n = samples.length;
  if (n === 0) return null;
  if (t < samples[0].t || t > samples[n - 1].t) return null;

  let lo = 0;
  let hi = n;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (samples[mid].t < t) lo = mid + 1;
    else hi = mid;
  }

  if (lo === 0) return { ...samples[0] };
  const prev = samples[lo - 1];
  const next = lo < n ? samples[lo] : prev;
  if (next === prev || next.t === prev.t) return { ...prev };
  if (next.t - prev.t > maxGap) return null;

  const u = (t - prev.t) / (next.t - prev.t);
  return {
    x: prev.x + (next.x - prev.x) * u,
    z: prev.z + (next.z - prev.z) * u,
    distance: prev.distance + (next.distance - prev.distance) * u,
    clipped: prev.clipped || next.clipped,
    cls: prev.cls,
  };
}

export function samplesFor(data) {
  const byId = new Map();
  for (const track of data.tracks) {
    byId.set(track.id, { ...track, samples: [] });
  }
  const hfov = data.assumptions.hfov_deg;
  for (const frame of data.frames) {
    for (const obj of frame.objects) {
      const track = byId.get(obj.id);
      if (!track) continue;
      const cx = (obj.box[0] + obj.box[2]) / 2;
      const pos = worldFromBox(cx, obj.distance_m, data.width, hfov);
      track.samples.push({
        t: frame.t,
        x: pos.x,
        z: pos.z,
        distance: obj.distance_m,
        clipped: obj.clipped,
        cls: obj.class,
      });
    }
  }
  return byId;
}
