import * as THREE from "./vendor/three.module.js";
import { poseAt, samplesFor, vfovDeg } from "./placement.mjs";

const clip = document.querySelector("#clip");
const stage = document.querySelector("#stage");
const canvas = document.querySelector("#view");
const labels = document.querySelector("#labels");
const status = document.querySelector("#status");

const EYE_Y = 1.4;

const SHAPE = {
  person: { size: [0.5, 1.7, 0.4], color: 0xff8c3c },
  car: { size: [1.8, 1.5, 4.2], color: 0x2896ff },
  bicycle: { size: [0.6, 1.1, 1.8], color: 0x5ac850 },
  motorcycle: { size: [0.8, 1.2, 2.2], color: 0x3cdcc8 },
};

window.__errors = [];
window.addEventListener("error", (event) => {
  window.__errors.push(String(event.message));
});

function formatDistance(meters, clipped) {
  const shown = Math.max(1, Math.round(meters));
  return clipped ? `~${shown} m?` : `~${shown} m`;
}

function makeShape(spec) {
  const [w, h, d] = spec.size;
  return {
    geometry: new THREE.BoxGeometry(w, h, d),
    material: new THREE.MeshLambertMaterial({ color: spec.color }),
    height: h,
  };
}

const shapes = Object.fromEntries(
  Object.entries(SHAPE).map(([name, spec]) => [name, makeShape(spec)])
);

function groundFacesUp(mesh) {
  // PlaneGeometry faces local +Z. Tip it onto the ground and read the normal back.
  const normal = new THREE.Vector3(0, 0, 1).applyQuaternion(mesh.quaternion);
  return normal;
}

async function main() {
  const response = await fetch("output/IMG_3667_tracks.json");
  if (!response.ok) throw new Error("Could not load output/IMG_3667_tracks.json");
  const data = await response.json();
  const hfov = data.assumptions.hfov_deg;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101820);
  scene.fog = new THREE.Fog(0x101820, 45, 120);

  const camera = new THREE.PerspectiveCamera(vfovDeg(hfov, 16 / 9), 16 / 9, 0.1, 200);
  // Level camera: image-right stays world +X, and straight ahead is -Z.
  camera.position.set(0, EYE_Y, 0);
  camera.up.set(0, 1, 0);
  camera.lookAt(0, EYE_Y, -1);

  const ground = new THREE.Mesh(
    new THREE.PlaneGeometry(160, 160),
    new THREE.MeshLambertMaterial({ color: 0x1a2430 })
  );
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(0, 0, -50);
  scene.add(ground);

  const grid = new THREE.GridHelper(80, 40, 0x3d5166, 0x2a3a48);
  grid.position.set(0, 0.02, -30);
  scene.add(grid);

  scene.add(new THREE.HemisphereLight(0xb9c6d6, 0x1a2430, 0.9));
  const sun = new THREE.DirectionalLight(0xffffff, 1.2);
  sun.position.set(-8, 14, 6);
  scene.add(sun);

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));

  const actors = [];
  for (const track of samplesFor(data).values()) {
    const shape = shapes[track.class] || shapes.car;
    const mesh = new THREE.Mesh(shape.geometry, shape.material);
    mesh.visible = false;
    scene.add(mesh);
    const label = document.createElement("div");
    label.className = "tag";
    label.hidden = true;
    labels.append(label);
    actors.push({
      id: track.id,
      cls: track.class,
      height: shape.height,
      samples: track.samples,
      mesh,
      label,
    });
  }

  const scratch = new THREE.Vector3();

  function resize() {
    const width = stage.clientWidth;
    const height = stage.clientHeight;
    if (width < 2 || height < 2) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.fov = vfovDeg(hfov, camera.aspect);
    camera.updateProjectionMatrix();
  }

  function screenPoint(x, y, z) {
    scratch.set(x, y, z);
    scratch.project(camera);
    if (scratch.z < 0 || scratch.z > 1) return null;
    return {
      x: (scratch.x * 0.5 + 0.5) * stage.clientWidth,
      y: (-scratch.y * 0.5 + 0.5) * stage.clientHeight,
    };
  }

  function show(t) {
    const width = stage.clientWidth;
    const height = stage.clientHeight;
    const labeled = [];
    for (const actor of actors) {
      const pose = poseAt(actor.samples, t);
      if (!pose) {
        actor.mesh.visible = false;
        actor.label.hidden = true;
        continue;
      }
      actor.mesh.visible = true;
      actor.mesh.position.set(pose.x, actor.height / 2, pose.z);
      actor.label.textContent = `${actor.cls} ${formatDistance(pose.distance, pose.clipped)}`;
      const point = screenPoint(pose.x, actor.height + 0.15, pose.z);
      const onScreen = point && point.x >= 0 && point.x <= width && point.y >= 0 && point.y <= height;
      if (!onScreen) {
        actor.label.hidden = true;
        continue;
      }
      labeled.push({ actor, point, distance: pose.distance });
    }
    // Closer shapes keep the name. A nearby label would sit on top of it.
    labeled.sort((a, b) => a.distance - b.distance);
    const used = [];
    for (const item of labeled) {
      const crowded = used.some((point) => Math.hypot(point.x - item.point.x, point.y - item.point.y) < 78);
      if (crowded) {
        item.actor.label.hidden = true;
        continue;
      }
      used.push(item.point);
      let left = item.point.x;
      let shift = "-50%";
      if (left < 90) {
        shift = "0";
        left = Math.max(8, left);
      } else if (left > width - 90) {
        shift = "-100%";
        left = Math.min(width - 8, left);
      }
      item.actor.label.hidden = false;
      item.actor.label.style.transform = `translate(${shift}, -120%)`;
      item.actor.label.style.left = `${left}px`;
      item.actor.label.style.top = `${item.point.y}px`;
    }
    renderer.render(scene, camera);
  }

  let hold = null;
  clip.addEventListener("seeked", () => {
    if (hold == null) show(clip.currentTime || 0);
  });

  function tick() {
    show(hold == null ? clip.currentTime || 0 : hold);
    requestAnimationFrame(tick);
  }

  resize();
  new ResizeObserver(resize).observe(stage);
  show(0);
  requestAnimationFrame(tick);

  window.__street = {
    show(t) {
      hold = t;
      show(t);
    },
    release() {
      hold = null;
    },
    actor(id) {
      const actor = actors.find((item) => item.id === id);
      if (!actor || !actor.mesh.visible) return null;
      return {
        id,
        cls: actor.cls,
        x: actor.mesh.position.x,
        y: actor.mesh.position.y,
        z: actor.mesh.position.z,
      };
    },
    cameraForward() {
      const fwd = new THREE.Vector3();
      camera.getWorldDirection(fwd);
      return { x: fwd.x, y: fwd.y, z: fwd.z };
    },
    screenRight() {
      camera.updateMatrixWorld();
      const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
      return { x: right.x, y: right.y, z: right.z };
    },
    groundNormal() {
      const normal = groundFacesUp(ground);
      return { x: normal.x, y: normal.y, z: normal.z };
    },
    visibleIds() {
      return actors.filter((actor) => actor.mesh.visible).map((actor) => actor.id);
    },
  };

  if (location.hash === "#probe") {
    window.__street.show(8.767);
    const probe = document.querySelector("#probe");
    probe.hidden = false;
    probe.textContent = "waiting";
  }
}

main().catch((error) => {
  status.textContent = error.message || String(error);
  window.__errors.push(status.textContent);
});
