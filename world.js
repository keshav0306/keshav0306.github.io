// "Explore in 3D": two small places to look and walk around in, grown from the single profile photo.
// Only the seated portrait is real. A generative image model (FLUX.2 klein) imagined a photo studio around
// it, and a patch of the Moon outside the studio's door, each as a 360-degree panorama. Those were lifted
// to 3D Gaussian splats (SHARP), merged with the photo's own reconstruction and stored as .spz files,
// which Spark renders on three.js. This module is imported on demand: nothing loads until a visitor asks.
import * as THREE from 'three';
import { SparkRenderer, SplatMesh, dyno } from '@sparkjsdev/spark';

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
// What moves on its own. Each entry bends the splats found in a window of directions and distances (as seen
// from the place's origin) around a pivot, so parts of the still scene come alive without any extra download.
//   at / size: centre and half-size of the window (yaw, pitch); soft: how gradually its edges fade, degrees
//   reach: nearest and farthest distance (m) of the splats that take part
//   pivot: yaw, pitch, distance of the joint; toward: the same for the far end of the limb (default: straight up)
//   ramp: how far from the pivot (m) the motion starts and reaches full strength
//   swing: degrees; rate: cycles per second; wave: swing in bursts (a greeting) instead of drifting to and fro
//   green: only leaf-coloured splats move; flutter: extra shimmer, metres
//   strays: also take splats beyond `reach` that lie above this pitch (bits of a silhouette against the sky that
//   the 3D lift left far away), except those on the sphere of stars
var MOTION = {
  studio: [
    { at: [-111, 2.5], size: [8, 8.5], soft: 0, reach: [1.7, 2.6], pivot: [-109.5, -11, 2.3], ramp: [0.1, 0.9],
      swing: 1.5, rate: 0.28, phase: 0, green: true, flutter: 0.004 },                      // the plant
    { at: [-130.4, 0], size: [3.9, 9], soft: 1.2, reach: [1.8, 2.3], pivot: [-130, -8, 2.07], ramp: [0, 0.45],
      swing: 0.8, rate: 0.21, phase: 1 },                                                   // person at the desk
    { at: [180, 7], size: [4.5, 4.5], soft: 1, reach: [1.2, 2.2], pivot: [180, 3, 1.4], ramp: [0.02, 0.14],
      swing: 1.2, rate: 0.16, phase: 2.5 },                                                 // photographer's head
    { at: [-172, 2], size: [3.6, 8], soft: 1, reach: [1.35, 2.3], pivot: [-172, -6, 1.65], ramp: [0, 0.45],
      swing: 0.8, rate: 0.24, phase: 4 }                                                    // the assistant
  ],
  moon: [
    { at: [-8.85, 6.25], size: [5.35, 6.75], soft: 1.2, reach: [1.6, 3], pivot: [-13, 1.5, 2.3], toward: [-10, 10.5, 2],
      ramp: [0, 0.1], swing: 12, rate: 0.9, wave: true, strays: 1.5 },                                   // the astronaut's arm
    { at: [-21, 0], size: [15, 14], soft: 0, reach: [1.6, 3], pivot: [-21, -12, 2.3], ramp: [0, 0.5],
      swing: 0.8, rate: 0.19, phase: 0.7 }                                                  // the astronaut
  ]
};
// Lights: yaw, pitch, distance, size (m) and colour. The studio flash fires every few seconds and is seen from
// outside through the module's open door; the lander carries a blinking beacon.
var LIGHTS = {
  studio: [{ at: [-166, 7.4, 2.0], size: 1.5, color: '#ffffff', kind: 'flash' }],
  moon: [{ at: [176, -4, 6.5], size: 1.6, color: '#fff6e6', kind: 'flash' },
         { at: [10, 6.3, 11.3], size: 0.7, color: '#ff3a2a', kind: 'beacon' }]
};
var STARS = 80;        // radius (m) of the sphere that carries the Earth and the stars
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
  '.world-flash{position:absolute;inset:0;background:#fff;opacity:0;pointer-events:none;}' +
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

function glsl(v) { var t = String(Math.round(v * 1e5) / 1e5); return t.indexOf('.') < 0 ? t + '.0' : t; }
function glsl3(v) { return 'vec3(' + glsl(v.x) + ', ' + glsl(v.y) + ', ' + glsl(v.z) + ')'; }

// The splat modifier for a place: MOTION compiled to a shader step that runs for every splat, every frame.
function mover(list, clock) {
  var lines = [
    'vec3 wC = ${in}.center;',
    'float wLen = max(length(wC), 0.0001);',
    'float wYaw = atan(wC.x, -wC.z);',
    'float wPitch = asin(clamp(wC.y / wLen, -1.0, 1.0));',
    'float wT = ${t};'
  ];
  list.forEach(function (m) {
    var pivot = toward(m.pivot[0], m.pivot[1], m.pivot[2]);
    var along = m.toward ? toward(m.toward[0], m.toward[1], m.toward[2]).sub(pivot).normalize() : new THREE.Vector3(0, 1, 0);
    var axis = pivot.clone().normalize();          // seen from the origin, the part turns in the picture plane
    var soft = Math.max(m.soft || 0, 0.01) * RAD, w = 2 * Math.PI * m.rate;
    var angle = m.wave
      ? 'sin(' + glsl(w) + ' * wT) * smoothstep(0.0, 0.6, mod(wT, 7.0)) * (1.0 - smoothstep(3.4, 4.0, mod(wT, 7.0)))'
      : '(sin(' + glsl(w) + ' * wT + ' + glsl(m.phase || 0) + ') + 0.35 * sin(' + glsl(w * 2.3) + ' * wT + ' + glsl((m.phase || 0) * 1.7) + '))';
    lines.push(
      '{',
      '  float dy = abs(mod(wYaw - ' + glsl(m.at[0] * RAD) + ' + 3.14159265, 6.2831853) - 3.14159265);',
      '  float dp = abs(wPitch - ' + glsl(m.at[1] * RAD) + ');',
      '  float k = (1.0 - smoothstep(' + glsl(m.size[0] * RAD - soft) + ', ' + glsl(m.size[0] * RAD) + ', dy))',
      '    * (1.0 - smoothstep(' + glsl(m.size[1] * RAD - soft) + ', ' + glsl(m.size[1] * RAD) + ', dp))',
      '    * step(' + glsl(m.reach[0]) + ', wLen) * ' + (m.strays === undefined ? 'step(wLen, ' + glsl(m.reach[1]) + ')'
        : 'max(step(wLen, ' + glsl(m.reach[1]) + '), step(' + glsl(m.strays * RAD) + ', wPitch) * step(0.6, abs(wLen - ' + glsl(STARS) + ')))'),
      '    * smoothstep(' + glsl(m.ramp[0]) + ', ' + glsl(m.ramp[1]) + ', dot(wC - ' + glsl3(pivot) + ', ' + glsl3(along) + '));',
      m.green ? '  k *= smoothstep(1.05, 1.3, ${in}.rgba.g / max(${in}.rgba.r, 0.02));' : '',
      '  if (k > 0.0) {',
      '    float a = ' + glsl(m.swing * RAD) + ' * k * ' + angle + ';',
      '    vec4 q = vec4(' + glsl3(axis) + ' * sin(a * 0.5), cos(a * 0.5));',
      '    ${out}.center = ' + glsl3(pivot) + ' + worldTurn(q, ${out}.center - ' + glsl3(pivot) + ');',
      '    ${out}.quaternion = worldTurnQ(q, ${out}.quaternion);',
      m.flutter ? '    ${out}.center += k * ' + glsl(m.flutter) + ' * vec3(sin(wT * 2.1 + wC.x * 43.0), sin(wT * 1.7 + wC.y * 37.0), sin(wT * 1.9 + wC.z * 41.0));' : '',
      '  }',
      '}');
  });
  var helpers =
    'vec3 worldTurn(vec4 q, vec3 v) { vec3 t = 2.0 * cross(q.xyz, v); return v + q.w * t + cross(q.xyz, t); }\n' +
    'vec4 worldTurnQ(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }';
  return dyno.dynoBlock({ gsplat: dyno.Gsplat }, { gsplat: dyno.Gsplat }, function (io) {
    var step = new dyno.Dyno({
      inTypes: { gsplat: dyno.Gsplat, t: 'float' },
      outTypes: { gsplat: dyno.Gsplat },
      globals: function () { return [dyno.defineGsplat, helpers]; },
      statements: function (ctx) {
        return ['${out} = ${in};'].concat(lines).filter(Boolean).map(function (line) {
          return line.split('${in}').join(ctx.inputs.gsplat).split('${out}').join(ctx.outputs.gsplat).split('${t}').join(ctx.inputs.t);
        });
      }
    });
    return { gsplat: step.apply({ gsplat: io.gsplat, t: clock }).gsplat };
  });
}

// A soft round glow, for lights.
function glow(color, size) {
  var c = document.createElement('canvas');
  c.width = c.height = 128;
  var g = c.getContext('2d'), fill = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  fill.addColorStop(0, 'rgba(255,255,255,1)');
  fill.addColorStop(0.25, 'rgba(255,255,255,.55)');
  fill.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = fill;
  g.fillRect(0, 0, 128, 128);
  var sprite = new THREE.Sprite(new THREE.SpriteMaterial({
    map: new THREE.CanvasTexture(c), color: new THREE.Color(color), transparent: true, opacity: 0,
    blending: THREE.AdditiveBlending, depthTest: false, depthWrite: false
  }));
  sprite.scale.set(size, size, 1);
  sprite.renderOrder = 5;
  return sprite;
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
  var wash = document.createElement('div');
  wash.className = 'world-flash';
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
  stage.appendChild(wash);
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

  var clock = dyno.dynoFloat(0);   // seconds, read by the motion shader
  // A satellite that crosses the lunar sky now and then.
  var satellite = glow('#ffffff', 3.4);

  // Places are loaded when first needed: the studio at once, the Moon as soon as the studio is in.
  var loaded = {};
  function load(name) {
    if (!loaded[name]) {
      var place = PLACES[name];
      var mesh = new SplatMesh({ url: base + place.file, objectModifiers: [mover(MOTION[name], clock)] });
      var lights = LIGHTS[name].map(function (l) {
        var sprite = glow(l.color, l.size);
        sprite.position.copy(toward(l.at[0], l.at[1], l.at[2]));
        return { sprite: sprite, kind: l.kind, size: l.size, aim: sprite.position.clone().normalize() };
      });
      var sign = marker(place.door.label);
      sign.position.copy(toward(place.door.yaw, place.door.pitch + 6, place.door.distance * 0.8));
      sign.scale.set(0.9, 0.45, 1);
      loaded[name] = { mesh: mesh, sign: sign, lights: lights, ready: mesh.initialized };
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
    if (here) {
      scene.remove(loaded[here].mesh); scene.remove(loaded[here].sign); scene.remove(satellite);
      loaded[here].lights.forEach(function (l) { scene.remove(l.sprite); });
    }
    here = name;
    var place = PLACES[name], item = load(name);
    scene.add(item.mesh); scene.add(item.sign);
    item.lights.forEach(function (l) { scene.add(l.sprite); });
    if (name === 'moon') scene.add(satellite);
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
    animate(frozen === null ? (time - openedAt) / 1000 : frozen);
    var k = 1 - Math.exp(-dt * 9);
    yaw += (aimYaw - yaw) * k;
    pitch += (aimPitch - pitch) * k;
    pos.lerp(aimPos, k);
    camera.position.copy(pos);
    camera.rotation.set(pitch, yaw, 0);
    renderer.render(scene, camera);
  }

  // Everything that moves by itself: the splat motion, the flash, the beacon and the satellite.
  var frozen = null, flashAt = 2.5, flashGap = 6, moved30 = -1, ahead = new THREE.Vector3();
  function animate(t) {
    if (!here) return;
    var item = loaded[here];
    if (frozen !== null || t - moved30 > 1 / 30 || t < moved30) {   // 30 updates a second is plenty
      moved30 = t;
      clock.value = t;
      if (item.mesh.updateVersion) item.mesh.updateVersion();
    }
    // The photographers' flash: a sharp pop that dies away, sometimes followed by a second one.
    if (frozen === null && t > flashAt + flashGap) { flashAt = t; flashGap = 5 + Math.random() * 5; }
    var since = t - flashAt, pop = since < 0 ? 0 : Math.exp(-since / 0.16) + (flashGap > 8 && since > 0.45 ? Math.exp(-(since - 0.45) / 0.16) : 0);
    pop = Math.min(pop, 1);
    camera.getWorldDirection(ahead);
    var lit = 0;
    item.lights.forEach(function (l) {
      var level = l.kind === 'flash' ? pop : Math.pow(Math.max(0, Math.sin(t * 2.6)), 14);
      l.sprite.material.opacity = level;
      var size = l.size * (l.kind === 'flash' ? 0.6 + 0.8 * level : 1);
      l.sprite.scale.set(size, size, 1);
      if (l.kind === 'flash' && here === 'studio') lit = pop * (0.1 + 0.3 * Math.pow(Math.max(0, ahead.dot(l.aim)), 2));
    });
    wash.style.opacity = (calm ? Math.min(lit, 0.06) : lit).toFixed(3);
    if (here === 'moon') {
      var s = (t % 46) / 34;                      // 34 s to cross the sky, then 12 s out of sight
      satellite.position.copy(toward(110 - 190 * s, 16 + 40 * Math.sin(Math.PI * Math.min(s, 1)), 180));
      satellite.material.opacity = s < 1 ? Math.sin(Math.PI * s) * (0.75 + 0.25 * Math.sin(t * 2.3)) : 0;
    }
  }

  var opener = null;
  function show() {
    opener = document.activeElement;
    veil.style.display = 'flex';
    fit();
    enter('studio', PLACES.studio.start);
    keys = {}; touched = false; busy = false; last = 0; pushing = 0; openedAt = performance.now();
    fade.classList.remove('on');
    flashAt = 2.5 - flashGap;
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
    show: show, hide: hide, camera: camera, scene: scene, travel: travel,
    ready: function (name) { return load(name).ready; },
    place: function () { return here; },
    freeze: function (seconds, flashSeconds) { frozen = seconds; if (flashSeconds !== undefined) flashAt = seconds - flashSeconds; },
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
