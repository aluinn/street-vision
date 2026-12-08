// Checks for placement.mjs using made-up tracks (no video needed).
// Run:  node test_placement.mjs
import assert from "node:assert/strict";
import { poseAt, predictAt, roadLayout, samplesFor, trailAt, velocityAt, vfovDeg } from "./placement.mjs";

const close = (a, b, tol = 1e-6) => assert.ok(Math.abs(a - b) <= tol, `${a} is not close to ${b}`);

// Build a fake tracks.json: track 1 walks right at 1.5 m/s for 4 s,
// track 2 stands still, track 3 vanishes for 2 s in the middle.
function fakeData() {
  const frames = [];
  for (let i = 0; i <= 120; i += 1) {
    const t = i / 30;
    const objects = [
      { id: 1, x_m: -3 + 1.5 * t, z_m: -10, distance_m: 10, at_most: false, edges: [] },
      { id: 2, x_m: 2, z_m: -8, distance_m: 8, at_most: false, edges: [] },
    ];
    if (t < 1 || t > 3) objects.push({ id: 3, x_m: t, z_m: -12, distance_m: 12, at_most: false, edges: [] });
    frames.push({ t, objects });
  }
  return {
    tracks: [
      { id: 1, class: "person" },
      { id: 2, class: "car" },
      { id: 3, class: "person" },
    ],
    frames,
  };
}

const tracks = samplesFor(fakeData());
const walker = tracks.get(1).samples;
const parked = tracks.get(2).samples;
const hider = tracks.get(3).samples;

// The 3D camera sees the same top-to-bottom angle as the phone.
close(vfovDeg(1920, 1080, 1332), 44.14, 0.01);

// Position: halfway between frames is halfway between positions.
const mid = poseAt(walker, 1.0 + 1 / 60);
close(mid.x, -3 + 1.5 * (1.0 + 1 / 60));
assert.equal(poseAt(walker, -1), null, "not in view before it appears");
assert.equal(poseAt(walker, 10), null, "not in view after it leaves");
assert.equal(poseAt(hider, 2), null, "hidden during a 2 s gap");

// Trail: covers the last 3 s, oldest first, ends at "now" with age 0.
const trail = trailAt(walker, 3.5);
close(trail[0].age, 3, 0.04);
assert.equal(trail.at(-1).age, 0);
assert.ok(trail.every((p, i) => i === 0 || p.age <= trail[i - 1].age), "ages go down");
// After a gap, the trail starts fresh: nothing older than the comeback.
assert.ok(trailAt(hider, 3.5).every((p) => p.age <= 0.5 + 1e-9));
assert.deepEqual(trailAt(hider, 2), [], "no trail while out of view");

// Velocity: 1.5 m/s to the right, 0 forward.
const v = velocityAt(walker, 2);
close(v.vx, 1.5, 1e-6);
close(v.vz, 0, 1e-6);
assert.equal(velocityAt(walker, 0.1), null, "not enough history yet");

// Prediction: 2 s ahead the walker is 3 m further right.
const guess = predictAt(walker, 2, "person");
assert.ok(guess);
close(guess.points.at(-1).x, -3 + 1.5 * 2 + 1.5 * 2, 1e-6);
close(guess.points.at(-1).ahead, 2, 1e-9);
assert.equal(predictAt(parked, 2, "car"), null, "no prediction when standing still");
assert.equal(predictAt(hider, 2, "person"), null, "no prediction when out of view");

// Impossible speed (a person at 20 m/s): no prediction.
const sprinter = Array.from({ length: 40 }, (_, i) => ({ t: i / 30, x: 20 * (i / 30), z: -10, distance: 10 }));
assert.equal(predictAt(sprinter, 1.2, "person"), null);
assert.ok(predictAt(sprinter, 1.2, "car"), "a car at 20 m/s is fine");

// Road: four parked cars in a line running left to right, 10-13 m ahead.
// The road should run sideways (heading 90°) with its middle about 11.5 m away.
const parkedCars = new Map();
[[-9, -10], [-3, -11], [3, -12], [9, -13]].forEach(([x, z], i) => {
  const samples = Array.from({ length: 20 }, (_, k) => ({ t: k / 30, x, z, distance: -z }));
  parkedCars.set(i, { id: i, class: "car", samples });
});
const road = roadLayout(parkedCars);
assert.ok(road, "a road is found");
// The cars go 18 m sideways and 3 m further away: that's the road's direction.
// (A road has no "forwards", so angles half a turn apart count as the same.)
const expected = Math.atan2(18, -3);
const off = Math.abs(Math.sin(road.heading - expected));
assert.ok(off < 0.02, `road follows the cars (heading ${road.heading}, expected ${expected})`);
assert.ok(road.width >= 6.5 && road.width <= 12, "believable width");
// Too few cars: no road rather than a guess.
assert.equal(roadLayout(new Map([...parkedCars].slice(0, 2))), null);
// Parked motorcycles don't count (they're often on the pavement).
assert.equal(roadLayout(new Map([...parkedCars].map(([k, t]) => [k, { ...t, class: "motorcycle" }]))), null);

console.log("placement ok");
