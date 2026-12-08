import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { focalLengthPx, poseAt, samplesFor, vfovDeg, worldFromBox } from "./placement.mjs";

const data = JSON.parse(readFileSync(new URL("./output/IMG_3667_tracks.json", import.meta.url), "utf8"));

// Locked to distance.py: focal = (width / 2) / tan(hfov / 2), then
// x = (cx - width / 2) / focal * distance, z = -distance.
assert.ok(Math.abs(focalLengthPx(1920, 67.3) - 1442.1841) < 1e-3);

const center = worldFromBox(960, 10, 1920, 67.3);
assert.ok(Math.abs(center.x) < 1e-9);
assert.equal(center.z, -10);

const person = worldFromBox((312 + 615) / 2, 4.5, 1920, 67.3);
assert.ok(Math.abs(person.x - -1.5492) < 1e-3);
assert.equal(person.z, -4.5);
assert.ok(person.x < 0);

const car = worldFromBox((1454 + 1623) / 2, 21.9, 1920, 67.3);
assert.ok(Math.abs(car.x - 8.7847) < 1e-3);
assert.equal(car.z, -21.9);
assert.ok(car.x > person.x);

const edge = worldFromBox(1920, 10, 1920, 67.3);
assert.ok(Math.abs(edge.x - 6.6566) < 1e-3);
assert.ok(edge.x > 0);

const vfov = vfovDeg(67.3, 16 / 9);
assert.ok(vfov > 35 && vfov < 48, String(vfov));

const tracks = samplesFor(data);
const atPerson = poseAt(tracks.get(16).samples, 8.767);
assert.ok(atPerson);
assert.ok(atPerson.x < 0);
assert.ok(Math.abs(atPerson.z + 4.5) < 0.35);

const early = poseAt(tracks.get(2).samples, 0.5);
const later = poseAt(tracks.get(2).samples, 6);
assert.ok(early && later);
assert.ok(Math.abs(early.z - later.z) + Math.abs(early.x - later.x) > 0.3);
assert.equal(poseAt(tracks.get(2).samples, 30), null);

assert.equal(
  poseAt(
    [
      { t: 0, x: 0, z: -5, distance: 5, clipped: false, cls: "car" },
      { t: 2, x: 1, z: -6, distance: 6, clipped: false, cls: "car" },
    ],
    1,
    0.4
  ),
  null
);

console.log("placement ok");
