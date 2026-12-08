// "Explore in 3D": two small places to look and walk around in, grown from the single profile photo.
// Only the seated portrait is real. A generative image model (FLUX.2 klein) imagined a photo studio around
// it, and a patch of the Moon outside the studio's door, each as a 360-degree panorama. Those were lifted
// to 3D Gaussian splats (SHARP), merged with the photo's own reconstruction and stored as .spz files,
// which Spark renders on three.js. This module is imported on demand: nothing loads until a visitor asks.
import * as THREE from 'three';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

// Each place has its origin where its panorama was imagined from. Angles are in degrees; yaw grows to the
// right of the starting direction, pitch grows upward. `roam` is how far (metres) one can walk from the
// origin before the 3D stops holding up. `door` leads to the other place.
var PLACES = {
  studio: {
    file: 'linkedin_photo_room.spz', backdrop: '#e9e7ea', roam: 0.55,
    start: { yaw: 0, pitch: -11.3 }, arrive: { yaw: 14, pitch: -4 },
    door: { yaw: -148, pitch: -1, distance: 3.0, to: 'moon', label: 'Step outside' }
  },
  moon: {
    file: 'linkedin_photo_moon.spz', backdrop: '#000000', roam: 0.75,
    start: { yaw: 0, pitch: 2 }, arrive: { yaw: 0, pitch: 2 },
    door: { yaw: -176, pitch: -1, distance: 3.2, to: 'studio', label: 'Back to the studio' }
  }
};
var MAX_PITCH = 1.05;  // how far up or down one can look, radians
var SPEED = 0.9;       // walking speed, metres per second
var RAD = Math.PI / 180;

var CSS =
  '.world-veil{position:fixed;inset:0;z-index:1000;display:flex;flex-direction:column;align-items:center;' +
  'justify-content:center;background:rgba(18,16,22,.97);opacity:0;transition:opacity .25s ease;}' +
  '.world-veil.open{opacity:1;}' +
  '.world-stage{position:relative;width:min(94vw,1180px,calc(78vh*1.6));aspect-ratio:16/10;' +
  'border-radius:6px;overflow:hidden;background:#e9e7ea;cursor:grab;touch-action:none;outline:none;}' +
  '@media (max-aspect-ratio:4/5){.world-stage{width:94vw;aspect-ratio:3/4;}}' +
  '.world-stage:active{cursor:grabbing;}' +
  '.world-stage canvas{display:block;width:100%;height:100%;}' +
  '.world-fade{position:absolute;inset:0;background:#000;opacity:0;pointer-events:none;transition:opacity .55s ease;' +
  'display:flex;align-items:center;justify-content:center;color:#cfcbd6;font:14px Lato,Verdana,Helvetica,sans-serif;}' +
  '.world-fade.on{opacity:1;}' +
  '.world-note{position:absolute;left:0;right:0;top:50%;transform:translateY(-50%);text-align:center;' +
  'color:#3b3740;font:14px Lato,Verdana,Helvetica,sans-serif;pointer-events:none;}' +
  '.world-go{position:absolute;right:12px;bottom:12px;padding:8px 14px;border:0;border-radius:999px;' +
  'background:rgba(20,18,26,.72);color:#fff;font:13px Lato,Verdana,Helvetica,sans-serif;cursor:pointer;}' +
  '.world-go:hover,.world-go:focus-visible{background:rgba(20,18,26,.92);outline:none;}' +
  '.world-go[hidden]{display:none;}' +
  '.world-caption{margin-top:12px;max-width:min(94vw,780px);text-align:center;color:#d9d5df;' +
  'font:13px Lato,Verdana,Helvetica,sans-serif;line-height:1.5;}' +
  '.world-caption span{color:#a49fad;}' +
  '.world-close{position:fixed;top:14px;right:18px;width:38px;height:38px;border:0;border-radius:50%;' +
  'background:rgba(255,255,255,.14);color:#fff;font:22px/38px Lato,Verdana,sans-serif;cursor:pointer;}' +
  '.world-close:hover,.world-close:focus-visible{background:rgba(255,255,255,.28);outline:none;}';

var ui = null;

// A point given as yaw/pitch/distance from a place's origin, in three.js coordinates (y up, -z ahead).
function toward(yawDeg, pitchDeg, distance) {
  var y = yawDeg * RAD, p = pitchDeg * RAD;
  return new THREE.Vector3(Math.sin(y) * Math.cos(p), Math.sin(p), -Math.cos(y) * Math.cos(p)).multiplyScalar(distance);
}

// A floating ring with a label, marking a door one can go through.
function marker(label) {
  var c = document.createElement('canvas');
  c.width = 512; c.height = 256;
  var g = c.getContext('2d');
  g.lineWidth = 10; g.strokeStyle = 'rgba(255,255,255,.95)'; g.shadowColor = 'rgba(0,0,0,.6)'; g.shadowBlur = 12;
  g.beginPath(); g.arc(256, 92, 60, 0, Math.PI * 2); g.stroke();
  g.fillStyle = 'rgba(255,255,255,.95)';
  g.beginPath(); g.arc(256, 92, 20, 0, Math.PI * 2); g.fill();
  g.font = '600 44px Lato, Verdana, sans-serif'; g.textAlign = 'center';
  g.fillText(label, 256, 222);
  var sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: new THREE.CanvasTexture(c), transparent: true, depthTest: false, depthWrite: false
  }));
  sprite.renderOrder = 10;
  return sprite;
}

function build(base) {
  var style = document.createElement('style');
  style.textContent = CSS;
  document.head.appendChild(style);

  var veil = document.createElement('div');
  veil.className = 'world-veil';
  veil.setAttribute('role', 'dialog');
  veil.setAttribute('aria-modal', 'true');
  veil.setAttribute('aria-label', '3D places generated around the profile photo');
  var stage = document.createElement('div');
  stage.className = 'world-stage';
  var note = document.createElement('div');
  note.className = 'world-note';
  note.textContent = 'Loading 3D room (10 MB)…';
  var fade = document.createElement('div');
  fade.className = 'world-fade';
  var go = document.createElement('button');
  go.className = 'world-go';
  go.type = 'button';
  go.hidden = true;
  var caption = document.createElement('div');
  caption.className = 'world-caption';
  var coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
  caption.innerHTML = (coarse
    ? 'Drag to look around · pinch to step forward or back'
    : 'Drag to look around · W A S D or arrow keys to walk · scroll to step forward or back') +
    '<br><span>Turn around to find the camera, and take the door to step outside. Only the seated portrait is a real ' +
    'photo: everything else was imagined by a generative model and lifted to 3D Gaussian splats.</span>';
  var close = document.createElement('button');
  close.className = 'world-close';
  close.type = 'button';
  close.setAttribute('aria-label', 'Close 3D view');
  close.textContent = '×';
  stage.appendChild(note);
  stage.appendChild(fade);
  stage.appendChild(go);
  veil.appendChild(stage);
  veil.appendChild(caption);
  veil.appendChild(close);
  document.body.appendChild(veil);

  var renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  stage.insertBefore(renderer.domElement, note);

  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(62, 1.6, 0.05, 400);
  camera.rotation.order = 'YXZ';
  scene.add(new SparkRenderer({ renderer: renderer }));

  // Places are loaded when first needed: the studio at once, the Moon as soon as the studio is in.
  var loaded = {};
  function load(name) {
    if (!loaded[name]) {
      var place = PLACES[name];
      var mesh = new SplatMesh({ url: base + place.file });
      var sign = marker(place.door.label);
      sign.position.copy(toward(place.door.yaw, place.door.pitch + 6, place.door.distance * 0.8));
      sign.scale.set(0.9, 0.45, 1);
      loaded[name] = { mesh: mesh, sign: sign, ready: mesh.initialized };
    }
    return loaded[name];
  }

  function fit() {
    var w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.fov = w >= h ? 62 : 78;
    camera.updateProjectionMatrix();
  }

  // Where the visitor is and where they look; the "aim" values are eased toward each frame.
  var here = null;                                   // name of the place currently shown
  var yaw = 0, pitch = 0, aimYaw = 0, aimPitch = 0;  // radians, three.js convention (yaw grows to the left)
  var pos = new THREE.Vector3(), aimPos = new THREE.Vector3();
  var keys = {}, touched = false, busy = false, openedAt = 0, last = 0, pushing = 0;
  var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  function enter(name, view) {
    if (here) { scene.remove(loaded[here].mesh); scene.remove(loaded[here].sign); }
    here = name;
    var place = PLACES[name], item = load(name);
    scene.add(item.mesh); scene.add(item.sign);
    renderer.setClearColor(new THREE.Color(place.backdrop), 1);
    stage.style.background = place.backdrop;
    yaw = aimYaw = -view.yaw * RAD; pitch = aimPitch = view.pitch * RAD;
    pos.set(0, 0, 0); aimPos.set(0, 0, 0);
    go.textContent = place.door.label;
    go.hidden = false;
  }

  function walk(forward, sideways) {
    aimPos.x += -Math.sin(aimYaw) * forward + Math.cos(aimYaw) * sideways;
    aimPos.z += -Math.cos(aimYaw) * forward - Math.sin(aimYaw) * sideways;
    var limit = PLACES[here].roam, r = Math.hypot(aimPos.x, aimPos.z);
    if (r > limit) { aimPos.x *= limit / r; aimPos.z *= limit / r; }
    return r > limit;
  }

  // How far (radians) the visitor is looking away from the current place's door.
  function offDoor() {
    var d = -PLACES[here].door.yaw * RAD - aimYaw;
    return Math.abs(Math.atan2(Math.sin(d), Math.cos(d)));
  }

  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }

  // Go through the door: turn to it, walk at it while the view fades, and come out in the other place.
  function travel() {
    if (busy || !here) return;
    busy = true; touched = true; go.hidden = true;
    var door = PLACES[here].door, target = PLACES[door.to], item = load(door.to);
    var turn = -door.yaw * RAD - aimYaw;
    aimYaw += Math.atan2(Math.sin(turn), Math.cos(turn));
    aimPitch = door.pitch * RAD;
    wait(calm ? 0 : 450).then(function () {
      if (!calm) aimPos.add(toward(door.yaw, 0, 1.1));
      fade.textContent = '';
      fade.classList.add('on');
      return wait(600);
    }).then(function () {
      var slow = setTimeout(function () { fade.textContent = 'Loading…'; }, 400);
      return item.ready.then(function () { clearTimeout(slow); fade.textContent = ''; });
    }).then(function () {
      enter(door.to, target.arrive);
      if (!calm) { pos.copy(toward(target.arrive.yaw + 180, 0, 0.5)); }   // arrive a step back and walk in
      fade.classList.remove('on');
      return wait(600);
    }).catch(function () {
      fade.classList.remove('on');
      go.hidden = false;
    }).then(function () { busy = false; });
  }
  go.addEventListener('click', travel);

  // Dragging moves the scene with the pointer, as if grabbing it; a plain click on a door marker goes through.
  var pointers = new Map(), pinch = 0, moved = 0, ray = new THREE.Raycaster();
  stage.addEventListener('pointerdown', function (e) {
    if (e.target === go) return;
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    pinch = 0; moved = 0; touched = true;
  });
  stage.addEventListener('pointermove', function (e) {
    var p = pointers.get(e.pointerId);
    if (!p || busy) return;
    var dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    moved += Math.abs(dx) + Math.abs(dy);
    if (pointers.size === 1) {
      var perPixel = camera.fov * RAD / stage.clientHeight;
      aimYaw += dx * perPixel;
      aimPitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, aimPitch + dy * perPixel));
    } else if (pointers.size === 2) {
      var pts = Array.from(pointers.values());
      var gap = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (pinch) walk((gap - pinch) * 0.004, 0);
      pinch = gap;
    }
  });
  function release(e) {
    if (pointers.delete(e.pointerId) && moved < 6 && here && !busy) {
      var box = stage.getBoundingClientRect();
      ray.setFromCamera(new THREE.Vector2((e.clientX - box.left) / box.width * 2 - 1,
        -((e.clientY - box.top) / box.height * 2 - 1)), camera);
      if (ray.intersectObject(loaded[here].sign).length) travel();
    }
    pinch = 0;
  }
  stage.addEventListener('pointerup', release);
  stage.addEventListener('pointercancel', function (e) { pointers.delete(e.pointerId); pinch = 0; });
  stage.addEventListener('wheel', function (e) {
    e.preventDefault();
    if (busy) return;
    touched = true;
    walk(-Math.max(-120, Math.min(120, e.deltaY)) * 0.0012, 0);
  }, { passive: false });

  var MOVES = { KeyW: 1, ArrowUp: 1, KeyS: 1, ArrowDown: 1, KeyA: 1, KeyD: 1, ArrowLeft: 1, ArrowRight: 1 };
  function onKeyDown(e) {
    if (e.key === 'Escape') { hide(); return; }
    if (e.metaKey || e.ctrlKey || e.altKey || !MOVES[e.code]) return;
    keys[e.code] = true; touched = true;
    e.preventDefault();
  }
  function onKeyUp(e) { keys[e.code] = false; }

  function frame(time) {
    var dt = Math.min((time - last) / 1000 || 0, 0.05);
    last = time;
    if (here && !busy) {
      var f = (keys.KeyW || keys.ArrowUp ? 1 : 0) - (keys.KeyS || keys.ArrowDown ? 1 : 0);
      var s = (keys.KeyD ? 1 : 0) - (keys.KeyA ? 1 : 0);
      var blocked = (f || s) ? walk(f * SPEED * dt, s * SPEED * dt) : false;
      // Walking on into the door, past where this place ends, carries one through it.
      pushing = (blocked && f > 0 && offDoor() < 0.45) ? pushing + dt : 0;
      if (pushing > 0.45) { pushing = 0; travel(); }
      aimYaw += ((keys.ArrowLeft ? 1 : 0) - (keys.ArrowRight ? 1 : 0)) * 1.4 * dt;
      // Until the visitor takes over, pan slowly so the room behind the camera comes into view.
      if (!touched && !calm && time - openedAt > 1800) aimYaw -= 0.14 * dt;
    }
    var k = 1 - Math.exp(-dt * 9);
    yaw += (aimYaw - yaw) * k;
    pitch += (aimPitch - pitch) * k;
    pos.lerp(aimPos, k);
    camera.position.copy(pos);
    camera.rotation.set(pitch, yaw, 0);
    renderer.render(scene, camera);
  }

  var opener = null;
  function show() {
    opener = document.activeElement;
    veil.style.display = 'flex';
    fit();
    enter('studio', PLACES.studio.start);
    keys = {}; touched = false; busy = false; last = 0; pushing = 0; openedAt = performance.now();
    fade.classList.remove('on');
    renderer.setAnimationLoop(frame);
    requestAnimationFrame(function () { veil.classList.add('open'); });
    document.addEventListener('keydown', onKeyDown);
    document.addEventListener('keyup', onKeyUp);
    window.addEventListener('resize', fit);
    close.focus();
  }
  function hide() {
    veil.classList.remove('open');
    renderer.setAnimationLoop(null);
    document.removeEventListener('keydown', onKeyDown);
    document.removeEventListener('keyup', onKeyUp);
    window.removeEventListener('resize', fit);
    setTimeout(function () { veil.style.display = 'none'; }, 250);
    if (opener && opener.focus) opener.focus();
  }
  close.addEventListener('click', hide);
  veil.addEventListener('click', function (e) { if (e.target === veil) hide(); });

  load('studio').ready.then(function () {
    note.remove();
    load('moon');   // fetch the outside in the background so the door opens without a wait
  }, function () {
    note.textContent = 'Sorry, the 3D room could not be loaded.';
  });

  // The rest is for the page and for tests: place the visitor directly, and report where they are.
  return {
    show: show, hide: hide, camera: camera, travel: travel,
    ready: function (name) { return load(name).ready; },
    place: function () { return here; },
    look: function (yawDeg, pitchDeg) { touched = true; aimYaw = yaw = -yawDeg * RAD; aimPitch = pitch = pitchDeg * RAD; },
    stand: function (x, z) { touched = true; aimPos.set(x, 0, z); pos.copy(aimPos); }
  };
}

// `sceneUrl` is the studio's scene file; the other place's file sits next to it.
export function openWorld(sceneUrl) {
  if (!ui) ui = build(sceneUrl.slice(0, sceneUrl.lastIndexOf('/') + 1));
  ui.show();
  return ui;
}
