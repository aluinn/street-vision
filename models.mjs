// Simple 3D models for the scene, built from basic Three.js shapes.
// No model files to download: every part is made here in code.
//
// Every model:
//   - stands on the ground (y = 0) with its center at x = 0, z = 0
//   - faces +z (so turning it to a direction is one rotation)
//   - is light grey, like a car display, with a colored glow on the
//     ground underneath that matches the class color in the tracked video
//
// makeModel(cls, color) returns { group, height, footprint, animate(t, speed) }.
// footprint is the model's size on the ground in meters.
// animate swings legs and spins wheels; speed is in meters per second.
import * as THREE from "./vendor/three.module.js";

// Shared materials (one copy for every model, which keeps things fast).
const paint = new THREE.MeshStandardMaterial({ color: 0xdfe4ea, roughness: 0.45, metalness: 0.1 });
const glass = new THREE.MeshStandardMaterial({ color: 0x1c2530, roughness: 0.15, metalness: 0.4 });
const rubber = new THREE.MeshStandardMaterial({ color: 0x23272d, roughness: 0.9 });
const skin = new THREE.MeshStandardMaterial({ color: 0xc9ced6, roughness: 0.6 });

const glowMaterials = new Map();
function glowMaterial(color) {
  if (!glowMaterials.has(color)) {
    glowMaterials.set(color, new THREE.MeshBasicMaterial({
      color, transparent: true, opacity: 0.45, depthWrite: false,
    }));
  }
  return glowMaterials.get(color);
}

// A rectangle with rounded corners, as a 2D outline.
function roundedRect(width, length, radius) {
  const shape = new THREE.Shape();
  const w = width / 2;
  const l = length / 2;
  shape.moveTo(-w + radius, -l);
  shape.lineTo(w - radius, -l);
  shape.quadraticCurveTo(w, -l, w, -l + radius);
  shape.lineTo(w, l - radius);
  shape.quadraticCurveTo(w, l, w - radius, l);
  shape.lineTo(-w + radius, l);
  shape.quadraticCurveTo(-w, l, -w, l - radius);
  shape.lineTo(-w, -l + radius);
  shape.quadraticCurveTo(-w, -l, -w + radius, -l);
  return shape;
}

// The colored patch on the ground under a model.
function groundGlow(width, length, color) {
  const geometry = new THREE.ShapeGeometry(roundedRect(width, length, Math.min(width, length) * 0.45));
  geometry.rotateX(-Math.PI / 2); // lay it flat on the ground
  const mesh = new THREE.Mesh(geometry, glowMaterial(color));
  mesh.position.y = 0.02;
  mesh.renderOrder = 1;
  return mesh;
}

// Turn a side outline (points along the length, then up) into a solid
// shape `width` meters wide, pointing along +z.
function sideProfile(points, width, bevel = 0.06) {
  const shape = new THREE.Shape(points.map(([along, up]) => new THREE.Vector2(along, up)));
  const geometry = new THREE.ExtrudeGeometry(shape, {
    depth: width - 2 * bevel, bevelEnabled: true, bevelSize: bevel, bevelThickness: bevel, bevelSegments: 3,
  });
  // The outline was drawn in x/y and pushed out along z. Turn it so the
  // length runs along z and the width along x, centered.
  geometry.translate(0, 0, -(width - 2 * bevel) / 2);
  geometry.rotateY(-Math.PI / 2);
  return geometry;
}

// One wheel: a short dark cylinder standing on its edge, rolling along z.
function wheel(radius, thickness) {
  const geometry = new THREE.CylinderGeometry(radius, radius, thickness, 24);
  geometry.rotateZ(Math.PI / 2); // axle points sideways (x)
  return new THREE.Mesh(geometry, rubber);
}

// A thin bar from point a to point b, for bike frames.
function bar(a, b, radius = 0.025, material = paint) {
  const start = new THREE.Vector3(...a);
  const end = new THREE.Vector3(...b);
  const geometry = new THREE.CylinderGeometry(radius, radius, start.distanceTo(end), 8);
  const mesh = new THREE.Mesh(geometry, material);
  mesh.position.copy(start).add(end).multiplyScalar(0.5);
  mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), end.clone().sub(start).normalize());
  return mesh;
}

// ---------------------------------------------------------------------------
// Car: 4.4 m long, 1.8 m wide, 1.45 m tall
// ---------------------------------------------------------------------------

const carBody = sideProfile(
  // Side outline, from the back bumper (-2.2) to the front (+2.2).
  [[-2.2, 0.3], [2.2, 0.3], [2.25, 0.62], [2.05, 0.82], [0.9, 0.92], [-1.9, 0.95], [-2.2, 0.85]],
  1.8,
);
const carCabin = sideProfile(
  // Windows: a sloped windscreen at the front, a shorter slope at the back.
  [[-1.75, 0.9], [0.85, 0.9], [0.05, 1.38], [-1.2, 1.42], [-1.75, 1.05]],
  1.56, 0.04,
);

function makeCar(color) {
  const group = new THREE.Group();
  group.add(new THREE.Mesh(carBody, paint), new THREE.Mesh(carCabin, glass));
  const wheels = [];
  for (const z of [-1.4, 1.4]) {
    for (const x of [-0.82, 0.82]) {
      const w = wheel(0.34, 0.24);
      w.position.set(x, 0.34, z);
      wheels.push(w);
      group.add(w);
    }
  }
  group.add(groundGlow(2.2, 4.8, color));
  return {
    group,
    height: 1.45,
    footprint: { width: 1.8, length: 4.4 },
    animate(t, speed) {
      for (const w of wheels) w.rotation.x = (t * speed) / 0.34; // distance / radius = turn
    },
  };
}

// ---------------------------------------------------------------------------
// Person: 1.7 m tall, with legs and arms that swing while walking
// ---------------------------------------------------------------------------

const legGeometry = new THREE.CapsuleGeometry(0.075, 0.68, 4, 10);
legGeometry.translate(0, -0.42, 0); // hang down from the hip
const armGeometry = new THREE.CapsuleGeometry(0.055, 0.5, 4, 10);
armGeometry.translate(0, -0.3, 0); // hang down from the shoulder
const torsoGeometry = new THREE.CapsuleGeometry(0.19, 0.42, 6, 14);
torsoGeometry.scale(1, 1, 0.65); // flatter front to back
const headGeometry = new THREE.SphereGeometry(0.115, 20, 14);

function makePerson(color) {
  const group = new THREE.Group();
  const torso = new THREE.Mesh(torsoGeometry, paint);
  torso.position.y = 1.18;
  const head = new THREE.Mesh(headGeometry, skin);
  head.position.y = 1.58;
  group.add(torso, head);

  // Legs and arms pivot at the hip and shoulder, so swinging looks natural.
  const limbs = [];
  for (const side of [-1, 1]) {
    const leg = new THREE.Mesh(legGeometry, rubber);
    leg.position.set(0.1 * side, 0.88, 0);
    const arm = new THREE.Mesh(armGeometry, paint);
    arm.position.set(0.25 * side, 1.42, 0);
    group.add(leg, arm);
    limbs.push({ leg, arm, side });
  }
  group.add(groundGlow(0.8, 0.8, color));
  return {
    group,
    height: 1.7,
    footprint: { width: 0.5, length: 0.3 },
    animate(t, speed) {
      // Steps get bigger with speed, up to a brisk walk; standing still means no swing.
      const amount = Math.min(speed / 1.4, 1) * 0.5;
      const swing = Math.sin(t * Math.PI * 2 * 1.8) * amount;
      for (const { leg, arm, side } of limbs) {
        leg.rotation.x = swing * side;
        arm.rotation.x = -swing * side * 0.8;
      }
    },
  };
}

// ---------------------------------------------------------------------------
// Bicycle and motorcycle (riders are detected as people, so none here)
// ---------------------------------------------------------------------------

function makeBicycle(color) {
  const group = new THREE.Group();
  const r = 0.34;
  const ring = new THREE.TorusGeometry(r, 0.03, 8, 32);
  ring.rotateY(Math.PI / 2); // wheel stands in the y/z plane
  const wheels = [];
  for (const z of [-0.55, 0.55]) {
    const w = new THREE.Mesh(ring, rubber);
    w.position.set(0, r, z);
    wheels.push(w);
    group.add(w);
  }
  // Frame: back wheel, seat, pedals, handlebars, front wheel.
  const back = [0, r, -0.55];
  const front = [0, r, 0.55];
  const seat = [0, 0.95, -0.2];
  const pedals = [0, 0.32, 0];
  const bars = [0, 1.05, 0.4];
  group.add(
    bar(back, seat), bar(back, pedals), bar(seat, pedals),
    bar(pedals, [0, 0.9, 0.38]), bar(seat, [0, 0.9, 0.38]), bar(front, bars),
    bar([-0.25, 1.05, 0.4], [0.25, 1.05, 0.4], 0.02, rubber),
    bar([0, 0.98, -0.32], [0, 0.98, -0.08], 0.05, rubber), // saddle
  );
  group.add(groundGlow(0.6, 1.6, color));
  return {
    group,
    height: 1.1,
    footprint: { width: 0.6, length: 1.6 },
    animate(t, speed) {
      for (const w of wheels) w.rotation.x = (t * speed) / r;
    },
  };
}

const motoBody = sideProfile(
  [[-0.75, 0.45], [0.55, 0.45], [0.75, 0.75], [0.45, 0.95], [-0.1, 0.85], [-0.75, 0.82], [-0.95, 0.7]],
  0.36, 0.05,
);

function makeMotorcycle(color) {
  const group = new THREE.Group();
  group.add(new THREE.Mesh(motoBody, paint));
  const wheels = [];
  for (const z of [-0.75, 0.8]) {
    const w = wheel(0.32, 0.14);
    w.position.set(0, 0.32, z);
    wheels.push(w);
    group.add(w);
  }
  group.add(
    bar([0, 0.32, 0.8], [0, 1.1, 0.55], 0.03),
    bar([-0.35, 1.1, 0.55], [0.35, 1.1, 0.55], 0.025, rubber),
  );
  const seat = new THREE.Mesh(new THREE.BoxGeometry(0.3, 0.1, 0.6), rubber);
  seat.position.set(0, 0.9, -0.35);
  group.add(seat, groundGlow(0.8, 2.3, color));
  return {
    group,
    height: 1.2,
    footprint: { width: 0.8, length: 2.2 },
    animate(t, speed) {
      for (const w of wheels) w.rotation.x = (t * speed) / 0.32;
    },
  };
}

const MAKERS = { car: makeCar, person: makePerson, bicycle: makeBicycle, motorcycle: makeMotorcycle };

export function makeModel(cls, color) {
  return (MAKERS[cls] || makeCar)(color);
}
