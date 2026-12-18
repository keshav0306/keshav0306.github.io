// "Explore in 3D": a small journey that starts inside the profile photo.
// Around the seated portrait (the only real thing there), a generative image model (FLUX.2 klein) imagined a
// photo studio, and a patch of the Moon outside the studio's door, each as a 360-degree panorama. Those were
// lifted to 3D Gaussian splats (SHARP), merged with the photo's own reconstruction and stored as .spz files,
// which Spark renders on three.js. From the Moon one can fly to the Earth and drop in on the places of my
// journey so far; each of those opens a small album of photos.
// This module is imported on demand: nothing loads until a visitor asks.
import * as THREE from 'three';
import { SparkRenderer, SplatMesh, dyno } from '@sparkjsdev/spark';

// The places one can be in, and how they connect: studio <-> moon <-> earth <-> the stops of the journey.
//   walk:   a generated 3D scene to look and walk around in. Its origin is where its panorama was imagined
//           from; `roam` is how far (m) one can walk from it. Angles are in degrees: yaw grows to the right of
//           the starting direction, pitch grows upward. `arrive` is the view on coming in from another place.
//   globe:  the Earth seen from orbit, with a pin for every stop.
//   album:  the photos of one stop, shown flat, one at a time. Each has its own line of text.
// A link leads to another place: `at` (yaw, pitch, distance) puts a marker in a walk scene; `how` is the
// kind of transition (door, warp, dive, fade).
var PLACES = {
  studio: {
    kind: 'walk', file: 'linkedin_photo_room.spz', backdrop: '#e9e7ea', roam: 0.55,
    credit: 'Photo Credit - LinkedIn at National Intern Day',
    start: { yaw: 0, pitch: -11.3 }, arrive: { moon: { yaw: 14, pitch: -4 } },
    links: [{ to: 'moon', label: 'Step outside', how: 'door', at: [-148, -1, 3.0] }]
  },
  moon: {
    kind: 'walk', file: 'linkedin_photo_moon.spz', backdrop: '#000000', roam: 0.75,
    start: { yaw: 0, pitch: 2 }, arrive: { studio: { yaw: 0, pitch: 2 }, earth: { yaw: -1, pitch: 19 } },
    links: [{ to: 'studio', label: 'Back to the studio', how: 'door', at: [-176, -1, 3.2] },
            { to: 'earth', label: 'Fly to Earth', how: 'warp', at: [-1, 25, 60] }]
  },
  earth: {
    kind: 'globe', backdrop: '#000000', map: 'earth_2048.jpg', title: 'Earth',
    links: [{ to: 'moon', label: 'Back to the Moon', how: 'warp' }]
  },
  iiith: {
    kind: 'album', title: 'IIIT Hyderabad',
    photos: [
      { file: 'journey/iiith_graduation.jpg', text: 'Where I did my undergrad (class of 2025). At graduation, with my advisor Dr. Ravi Kiran.' },
      { file: 'journey/iiith_madhava_krishna.jpg', text: 'With Dr. Madhava Krishna of the Robotics Research Center.' },
      { file: 'journey/iiith_juice_canteen.jpg', text: 'With friends at the juice canteen.' },
      { file: 'journey/iiith_cvit.jpg', text: 'Pizza night with friends at CVIT.' }
    ],
    links: [{ to: 'earth', label: 'Back to orbit', how: 'fade' }]
  },
  ucsd: {
    kind: 'album', title: 'UC San Diego',
    photos: [
      { file: 'journey/ucsd_cse.jpg', text: 'CSE at UCSD.' },
      { file: 'journey/ucsd_neurips.jpg', text: 'Attended NeurIPS 2025.' },
      { file: 'journey/ucsd_beach.jpg', text: 'Occasional runs to the beach!' },
      { file: 'journey/ucsd_hinton.jpg', text: 'Geoffrey Hinton at NeurIPS ❤️' },
      { file: 'journey/ucsd_ramen.jpg', text: 'Ramen with friends.' },
      { file: 'journey/ucsd_bear.jpg', text: 'The CSE bear\'s birthday.' },
      { file: 'journey/ucsd_torrey_pines.jpg', text: 'With friends at Torrey Pines.' }
    ],
    links: [{ to: 'earth', label: 'Back to orbit', how: 'fade' }]
  },
  singapore: {
    kind: 'album', title: 'AAAI 2026 · Singapore',
    photos: [{ file: 'journey/aaai_singapore.jpg', text: 'Presenting SymGS with my co-authors Akshat and Shreyas.' }],
    links: [{ to: 'earth', label: 'Back to orbit', how: 'fade' }]
  },
  denver: {
    kind: 'album', title: 'CVPR 2026 · Denver',
    photos: [{ file: 'journey/cvpr_denver.jpg', text: 'NERFIFY was a Highlight here. With Ashok Elluswamy, VP of AI at Tesla.' }],
    links: [{ to: 'earth', label: 'Back to orbit', how: 'fade' }]
  },
  linkedin: {
    kind: 'album', title: 'LinkedIn',
    photos: [{ file: 'journey/linkedin_office.jpg', text: 'Summer 2026 internship on the Learning AI team. With family at the office.' }],
    links: [{ to: 'earth', label: 'Back to orbit', how: 'fade' }]
  }
};
// The stops on the globe, in the order they happened.
var STOPS = [
  { to: 'iiith', name: 'IIIT Hyderabad', where: 'Hyderabad, India', lat: 17.445, lon: 78.349, anchor: [-0.1, 0.5] },
  { to: 'ucsd', name: 'UC San Diego', where: 'San Diego, USA', lat: 32.88, lon: -117.234, anchor: [-0.1, 1.15] },
  { to: 'singapore', name: 'AAAI 2026', where: 'Singapore', lat: 1.335, lon: 103.96, anchor: [-0.1, 0.5] },
  { to: 'denver', name: 'CVPR 2026', where: 'Denver, USA', lat: 39.743, lon: -104.997, anchor: [-0.1, -0.15] },
  { to: 'linkedin', name: 'LinkedIn', where: 'Bay Area, USA', lat: 37.39, lon: -122.03, anchor: [1.1, -0.15] }
];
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
  '.world-stage canvas{position:relative;display:block;width:100%;height:100%;}' +
  '.world-fade{position:absolute;inset:0;background:#000;opacity:0;pointer-events:none;transition:opacity .55s ease;' +
  'display:flex;align-items:center;justify-content:center;color:#cfcbd6;font:14px Lato,Verdana,Helvetica,sans-serif;}' +
  '.world-fade.on{opacity:1;}' +
  '.world-flash{position:absolute;inset:0;background:#fff;opacity:0;pointer-events:none;}' +
  '.world-note{position:absolute;left:0;right:0;top:50%;transform:translateY(-50%);text-align:center;' +
  'color:#3b3740;font:14px Lato,Verdana,Helvetica,sans-serif;pointer-events:none;}' +
  '.world-stage.flat,.world-stage.flat:active{cursor:default;}' +
  '.world-album{position:absolute;inset:0;display:none;align-items:center;justify-content:center;padding:16px;' +
  'box-sizing:border-box;overflow:hidden;background:#000;}' +
  '.world-album.on{display:flex;}' +
  '.world-glow{position:absolute;inset:-12%;background:#000 center/cover no-repeat;filter:blur(26px) brightness(.5);}' +
  '.world-photo{position:relative;min-width:0;min-height:0;max-width:100%;max-height:100%;object-fit:contain;border-radius:5px;' +
  'box-shadow:0 8px 34px rgba(0,0,0,.5);opacity:0;transition:opacity .22s ease;user-select:none;-webkit-user-drag:none;}' +
  '.world-photo.on{opacity:1;}' +
  '.world-step{position:absolute;top:50%;width:38px;height:38px;margin-top:-19px;padding:0;border:0;border-radius:50%;' +
  'background:rgba(20,18,26,.6);color:#fff;font:24px/36px Lato,Verdana,sans-serif;cursor:pointer;}' +
  '.world-step:hover,.world-step:focus-visible{background:rgba(20,18,26,.92);outline:none;}' +
  '.world-step.prev{left:12px;}.world-step.next{right:12px;}' +
  '.world-thumbs{position:absolute;left:12px;bottom:12px;display:flex;gap:6px;padding:5px;border-radius:9px;background:rgba(20,18,26,.6);' +
  'max-width:calc(100% - 160px);box-sizing:border-box;overflow-x:auto;scrollbar-width:none;touch-action:pan-x;}' +
  '.world-thumbs::-webkit-scrollbar{display:none;}' +
  '.world-thumb{flex:none;width:50px;height:38px;padding:0;border:2px solid transparent;border-radius:5px;touch-action:pan-x;' +
  'background:#000 center/cover no-repeat;cursor:pointer;opacity:.6;}' +
  '.world-thumb:hover,.world-thumb:focus-visible{opacity:1;outline:none;}' +
  '.world-thumb.on{opacity:1;border-color:#ffc56b;}' +
  '.world-step[hidden],.world-thumbs[hidden]{display:none;}' +
  '.world-nav{position:absolute;right:12px;bottom:12px;display:flex;flex-wrap:wrap;gap:8px;justify-content:flex-end;max-width:90%;}' +
  '.world-stops{position:absolute;left:12px;bottom:12px;display:flex;flex-direction:column;gap:6px;align-items:flex-start;}' +
  '.world-nav[hidden],.world-stops[hidden],.world-title[hidden]{display:none;}' +
  '.world-go{padding:8px 14px;border:0;border-radius:999px;text-align:left;' +
  'background:rgba(20,18,26,.72);color:#fff;font:13px Lato,Verdana,Helvetica,sans-serif;cursor:pointer;}' +
  '.world-go:hover,.world-go:focus-visible{background:rgba(20,18,26,.94);outline:none;}' +
  '.world-go b{color:#ffc56b;margin-right:7px;}' +
  '.world-go small{color:#b9b4c2;margin-left:7px;font-size:11px;}' +
  '.world-title{position:absolute;left:12px;top:12px;max-width:min(70%,420px);padding:9px 13px;border-radius:10px;' +
  'background:rgba(20,18,26,.66);color:#fff;font:13px/1.45 Lato,Verdana,Helvetica,sans-serif;pointer-events:none;}' +
  '.world-title b{display:block;font-size:15px;}' +
  '.world-title b small{margin-left:9px;color:#b9b4c2;font-size:11px;font-weight:normal;}' +
  '.world-title span{color:#d5d1dc;}' +
  '.world-title.world-credit{padding:5px 10px;border-radius:8px;font-size:12px;}' +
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

// A name tag for a pin on the globe.
function tag(number, name) {
  var c = document.createElement('canvas'), g = c.getContext('2d');
  g.font = '600 40px Lato, Verdana, sans-serif';
  var w = Math.ceil(g.measureText(name).width) + 104;
  c.width = w; c.height = 72;
  g.font = '600 40px Lato, Verdana, sans-serif';
  g.fillStyle = 'rgba(20,18,26,.82)';
  g.beginPath(); if (g.roundRect) g.roundRect(0, 0, w, 72, 36); else g.rect(0, 0, w, 72); g.fill();
  g.fillStyle = '#ffc56b'; g.beginPath(); g.arc(36, 36, 22, 0, Math.PI * 2); g.fill();
  g.fillStyle = '#1a1820'; g.textAlign = 'center'; g.fillText(String(number), 36, 50);
  g.fillStyle = '#fff'; g.textAlign = 'left'; g.fillText(name, 70, 50);
  var sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), transparent: true, depthTest: false, depthWrite: false }));
  sprite.scale.set(0.115 * w / 72, 0.115, 1);
  sprite.renderOrder = 10;
  return sprite;
}

// A point on the unit globe, matching how three.js wraps a world map around a sphere.
function onGlobe(lat, lon, radius) {
  var phi = (90 - lat) * RAD, theta = (lon + 180) * RAD;
  return new THREE.Vector3(-Math.sin(phi) * Math.cos(theta), Math.cos(phi), Math.sin(phi) * Math.sin(theta)).multiplyScalar(radius || 1);
}

function build(base) {
  var style = document.createElement('style');
  style.textContent = CSS;
  document.head.appendChild(style);

  function el(tag, cls, parent) {
    var node = document.createElement(tag);
    node.className = cls;
    if (parent) parent.appendChild(node);
    return node;
  }
  var veil = el('div', 'world-veil');
  veil.setAttribute('role', 'dialog');
  veil.setAttribute('aria-modal', 'true');
  veil.setAttribute('aria-label', '3D places generated around the profile photo');
  var stage = el('div', 'world-stage', veil);
  var note = el('div', 'world-note', stage);
  note.textContent = 'Loading 3D room (10 MB)…';
  var wash = el('div', 'world-flash', stage);
  var fade = el('div', 'world-fade', stage);
  var title = el('div', 'world-title', stage);
  var stops = el('div', 'world-stops', stage);
  var nav = el('div', 'world-nav', stage);
  title.hidden = stops.hidden = nav.hidden = true;
  var caption = el('div', 'world-caption', veil);
  var close = el('button', 'world-close', veil);
  close.type = 'button';
  close.setAttribute('aria-label', 'Close 3D view');
  close.textContent = '×';
  document.body.appendChild(veil);
  var coarse = window.matchMedia && window.matchMedia('(pointer: coarse)').matches;
  var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var HELP = {
    walk: [coarse ? 'Drag to look around · pinch to step forward or back'
      : 'Drag to look around · W A S D or arrow keys to walk · scroll to step forward or back',
      'Turn around to find the camera, take the door to step outside, and fly on to Earth from there. Only the seated ' +
      'portrait is a real photo: the rest was imagined by a generative model and lifted to 3D Gaussian splats.'],
    globe: ['Drag to turn the globe · pick a pin or a stop', 'Earth map: NASA Blue Marble.'],
    album: [coarse ? 'Swipe, or tap a small picture, to see the other photos'
      : 'Scroll, use the arrow keys or pick a small picture to see the other photos']
  };

  var renderer = new THREE.WebGLRenderer({ antialias: false, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  stage.insertBefore(renderer.domElement, note);

  // The album of a stop: one photo at a time over a blurred copy of itself, arrows and small pictures to pick from.
  var album = el('div', 'world-album');
  stage.insertBefore(album, note);
  var ambient = el('div', 'world-glow', album);
  var photo = el('img', 'world-photo', album);
  photo.draggable = false;
  var prev = el('button', 'world-step prev', album), next = el('button', 'world-step next', album);
  var thumbs = el('div', 'world-thumbs', album);
  prev.type = next.type = 'button';
  prev.textContent = '‹'; next.textContent = '›';
  prev.setAttribute('aria-label', 'Previous photo'); next.setAttribute('aria-label', 'Next photo');
  prev.addEventListener('click', function () { step(-1); });
  next.addEventListener('click', function () { step(1); });

  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(62, 1.6, 0.05, 400);
  camera.rotation.order = 'YXZ';
  scene.add(camera);
  scene.add(new SparkRenderer({ renderer: renderer }));

  var clock = dyno.dynoFloat(0);   // seconds, read by the motion shader
  var satellite = glow('#ffffff', 3.4);   // crosses the lunar sky now and then

  // Flying between worlds widens the view, as speed does; `warp` runs from 0 (at rest) to 1 (full speed).
  var warp = 0, baseFov = 62;
  function setWarp(level) {
    warp = level;
    camera.fov = Math.min(baseFov + 34 * level, 125);
    camera.updateProjectionMatrix();
  }

  // ---- loading: everything is fetched when first needed
  var loaded = {};
  function picture(url) {
    return new Promise(function (done, fail) { var im = new Image(); im.onload = done; im.onerror = fail; im.src = url; });
  }
  function load(name) {
    if (loaded[name]) return loaded[name];
    var place = PLACES[name], item = { things: [] };
    if (place.kind === 'globe') {
      item.globe = new THREE.Group();
      item.globe.rotation.order = 'XYZ';
      var map = null;
      item.ready = new Promise(function (done, fail) {
        map = new THREE.TextureLoader().load(base + place.map, done, undefined, fail);
        map.colorSpace = THREE.SRGBColorSpace;
      });
      item.globe.add(new THREE.Mesh(new THREE.SphereGeometry(1, 72, 48), new THREE.MeshBasicMaterial({ map: map })));
      var air = glow('#4f9dff', 3.15);              // a rim of atmosphere showing around the globe
      air.material.opacity = 0.9; air.material.depthTest = true; air.renderOrder = 1;
      var sky = [];
      for (var i = 0; i < 900; i++) sky.push(new THREE.Vector3().randomDirection().multiplyScalar(60));
      var dots = new THREE.Points(new THREE.BufferGeometry().setFromPoints(sky),
        new THREE.PointsMaterial({ color: '#cfd6ea', size: 1.6, sizeAttenuation: false }));
      item.pins = STOPS.map(function (stop, k) {
        var at = onGlobe(stop.lat, stop.lon);
        var dot = new THREE.Mesh(new THREE.SphereGeometry(0.02, 16, 12), new THREE.MeshBasicMaterial({ color: '#ffc56b' }));
        dot.position.copy(at).multiplyScalar(1.004);
        var touch = new THREE.Mesh(new THREE.SphereGeometry(0.075, 12, 8), new THREE.MeshBasicMaterial({ visible: false }));
        touch.position.copy(at);
        var label = tag(k + 1, stop.name);
        label.center.set(stop.anchor[0], stop.anchor[1]);
        label.position.copy(at).multiplyScalar(1.03);
        item.globe.add(dot, touch, label);
        return { stop: stop, at: at, label: label, hit: [touch, label] };
      });
      // the route between the stops, arching over the surface
      for (var k = 1; k < STOPS.length; k++) {
        var a = item.pins[k - 1].at, b = item.pins[k].at, span = a.angleTo(b), route = [];
        for (var t = 0; t <= 64; t++) {
          var f = t / 64, lift = 1.006 + Math.min(0.22, span * 0.09) * Math.sin(Math.PI * f);
          route.push(a.clone().multiplyScalar(Math.sin((1 - f) * span)).add(b.clone().multiplyScalar(Math.sin(f * span))).normalize().multiplyScalar(lift));
        }
        item.globe.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(route),
          new THREE.LineBasicMaterial({ color: '#ffc56b', transparent: true, opacity: 0.85 })));
      }
      item.things = [item.globe, air, dots];
    } else if (place.kind === 'album') {
      // ready once the first photo is in; the others follow in the background
      item.ready = picture(base + place.photos[0].file);
      item.ready.then(function () { place.photos.slice(1).forEach(function (p) { picture(base + p.file).catch(function () {}); }); }, function () {});
    } else {
      item.mesh = new SplatMesh({ url: base + place.file, objectModifiers: [mover(MOTION[name], clock)] });
      item.ready = item.mesh.initialized;
      item.things = [item.mesh];
      item.lights = (LIGHTS[name] || []).map(function (l) {
        var sprite = glow(l.color, l.size);
        sprite.position.copy(toward(l.at[0], l.at[1], l.at[2]));
        item.things.push(sprite);
        return { sprite: sprite, kind: l.kind, size: l.size, aim: sprite.position.clone().normalize() };
      });
      // a marker floating at every link that has a position in the scene
      item.signs = place.links.filter(function (link) { return link.at; }).map(function (link) {
        var sign = marker(link.label), far = link.at[2] * 0.8;
        sign.position.copy(toward(link.at[0], link.at[1] + (link.how === 'door' ? 6 : 0), far));
        sign.scale.set(0.36 * far, 0.18 * far, 1);
        item.things.push(sign);
        return { sign: sign, link: link };
      });
      if (name === 'moon') item.things.push(satellite);
    }
    loaded[name] = item;
    return item;
  }

  // ---- state. `here` is the place shown; each kind of place keeps its own view.
  var here = null, kind = null;
  var yaw = 0, pitch = 0, aimYaw = 0, aimPitch = 0;      // walk: radians, three.js convention (yaw grows left)
  var pos = new THREE.Vector3(), aimPos = new THREE.Vector3(), boost = new THREE.Vector3();
  var spin = 0, tilt = 0, aimSpin = 0, aimTilt = 0, orbit = 3.3, aimOrbit = 3.3;   // globe
  var shot = 0, scrolled = 0, steppedAt = 0;                                      // album: the photo shown
  var keys = {}, touched = false, busy = false, openedAt = 0, last = 0, pushing = 0;
  var focus = new THREE.Vector3(), ahead = new THREE.Vector3(), toEye = new THREE.Vector3();

  function fit() {
    var w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    if (kind === 'globe') baseFov = w >= h ? 45 : 64;
    else baseFov = w >= h ? 62 : 78;
    setWarp(warp);
  }

  // The link buttons of the current place, the list of stops in orbit, the title card and the help text.
  function button(parent, html, act) {
    var b = el('button', 'world-go', parent);
    b.type = 'button';
    b.innerHTML = html;
    b.addEventListener('click', act);
  }
  function dress(name) {
    var place = PLACES[name];
    nav.textContent = stops.textContent = '';
    place.links.forEach(function (link) { button(nav, link.label, function () { travel(link); }); });
    if (place.kind === 'globe') STOPS.forEach(function (stop, k) {
      button(stops, '<b>' + (k + 1) + '</b>' + stop.name + '<small>' + stop.where + '</small>', function () { travel(visit(stop)); });
    });
    // top left: a place's name (for an album, with the line of the photo shown), or the credit for the photo
    // a scene is built around
    var many = place.photos && place.photos.length > 1, line = place.photos ? place.photos[shot].text : place.text;
    title.innerHTML = place.title
      ? '<b>' + place.title + (many ? '<small>' + (shot + 1) + ' / ' + place.photos.length + '</small>' : '') + '</b>' +
        (line ? '<span>' + line + '</span>' : '')
      : place.credit ? '<span>' + place.credit + '</span>' : '';
    title.classList.toggle('world-credit', !place.title && !!place.credit);
    title.hidden = !place.title && !place.credit;
    stops.hidden = place.kind !== 'globe';
    nav.hidden = false;
    var help = HELP[place.kind];
    caption.innerHTML = place.photos && !many ? '&nbsp;' : help[0] + (help[1] ? '<br><span>' + help[1] + '</span>' : '');
  }
  // Show one photo of the album one is in. The picture changes once it has arrived and the old one has faded.
  function pick(index) {
    var place = PLACES[here], count = place.photos.length;
    shot = (index % count + count) % count;
    var chosen = place.photos[shot], url = base + chosen.file, name = here;
    photo.classList.remove('on');
    Promise.all([picture(url), wait(photo.getAttribute('src') ? 180 : 0)]).then(function () {
      if (here !== name || PLACES[here].photos[shot] !== chosen) return;       // moved on meanwhile
      photo.src = url; photo.alt = chosen.text;
      ambient.style.backgroundImage = 'url("' + url + '")';
      photo.classList.add('on');
    }, function () {});
    Array.prototype.forEach.call(thumbs.children, function (b, k) {
      b.classList.toggle('on', k === shot);
      b.setAttribute('aria-current', k === shot ? 'true' : 'false');
      if (k === shot) {                       // keep the chosen small picture in view when the row scrolls
        var room = thumbs.clientWidth, left = b.offsetLeft - 5, right = b.offsetLeft + b.offsetWidth + 5;
        if (left < thumbs.scrollLeft) thumbs.scrollLeft = left;
        else if (right > thumbs.scrollLeft + room) thumbs.scrollLeft = right - room;
      }
    });
    if (!busy) dress(here);
  }
  function turnPage(by) { step(by); }
  function step(by) {
    if (busy || kind !== 'album' || PLACES[here].photos.length < 2) return;
    touched = true;
    pick(shot + by);
  }
  function visit(stop) { return { to: stop.to, how: 'dive', stop: stop }; }
  function stopOf(name) { return STOPS.filter(function (s) { return s.to === name; })[0]; }
  // Turn the globe so that a stop faces the viewer (the shorter way round).
  function face(stop, now) {
    var at = onGlobe(stop.lat, stop.lon), turn = -Math.atan2(at.x, at.z) - aimSpin;
    aimSpin += Math.atan2(Math.sin(turn), Math.cos(turn));
    aimTilt = stop.lat * RAD * 0.75;
    if (now) { spin = aimSpin; tilt = aimTilt; }
  }

  function enter(name, from) {
    if (here) loaded[here].things.forEach(function (o) { scene.remove(o); });
    var place = PLACES[name], item = load(name);
    here = name; kind = place.kind;
    item.things.forEach(function (o) { scene.add(o); });
    (item.signs || []).forEach(function (s) { s.sign.visible = true; });
    renderer.setClearColor(new THREE.Color(place.backdrop || '#000000'), 1);
    stage.style.background = place.backdrop || '#000';
    album.classList.toggle('on', kind === 'album');
    stage.classList.toggle('flat', kind === 'album');
    if (kind === 'walk') {
      var view = (from && place.arrive[from]) || place.start;
      yaw = aimYaw = -view.yaw * RAD; pitch = aimPitch = view.pitch * RAD;
      pos.set(0, 0, 0); aimPos.set(0, 0, 0); boost.set(0, 0, 0);
    } else if (kind === 'globe') {
      face(stopOf(from) || STOPS[0], true);
      orbit = aimOrbit = 3.3;
    } else {
      var many = place.photos.length > 1;
      prev.hidden = next.hidden = thumbs.hidden = !many;
      thumbs.textContent = '';
      place.photos.forEach(function (p, k) {
        var b = el('button', 'world-thumb', thumbs);
        b.type = 'button';
        b.style.backgroundImage = 'url("' + base + p.file + '")';
        b.setAttribute('aria-label', 'Photo ' + (k + 1) + ': ' + p.text);
        b.addEventListener('click', function () { if (k !== shot) step(k - shot); });
      });
      photo.removeAttribute('src'); photo.classList.remove('on'); photo.style.transform = '';
      scrolled = 0;
      pick(0);
    }
    dress(name);
    fit();
    if (name === 'moon') load('earth');             // have the globe ready before anyone flies to it
  }

  function walk(forward, sideways) {
    aimPos.x += -Math.sin(aimYaw) * forward + Math.cos(aimYaw) * sideways;
    aimPos.z += -Math.cos(aimYaw) * forward - Math.sin(aimYaw) * sideways;
    var limit = PLACES[here].roam, r = Math.hypot(aimPos.x, aimPos.z);
    if (r > limit) { aimPos.x *= limit / r; aimPos.z *= limit / r; }
    return r > limit;
  }
  function lookAt(yawDeg, pitchDeg) {               // turn the shorter way round
    var turn = -yawDeg * RAD - aimYaw;
    aimYaw += Math.atan2(Math.sin(turn), Math.cos(turn));
    aimPitch = pitchDeg * RAD;
  }
  // The door one is walking into, if any: pushing on past the edge of a place carries one through it.
  function doorAhead() {
    return PLACES[here].links.filter(function (link) {
      if (link.how !== 'door') return false;
      var d = -link.at[0] * RAD - aimYaw;
      return Math.abs(Math.atan2(Math.sin(d), Math.cos(d))) < 0.45;
    })[0];
  }

  function wait(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
  // Run fn(0..1) over some seconds, in step with the frames.
  var tweens = [];
  function tween(seconds, fn) {
    return new Promise(function (done) { fn(0); tweens.push({ t: 0, d: seconds, fn: fn, done: done }); });
  }
  function ease(p) { return p * p * (3 - 2 * p); }
  function dim(on, tint) {
    if (on) { fade.textContent = ''; fade.style.background = tint || '#000'; }
    fade.classList.toggle('on', on);
  }

  // ---- travelling. Each way of leaving ends with the view covered; each way of arriving uncovers it.
  var LEAVE = {
    door: function (link) {         // turn to the door and walk at it
      lookAt(link.at[0], link.at[1]);
      return wait(calm ? 0 : 450).then(function () {
        if (!calm) aimPos.add(toward(link.at[0], 0, 1.1));
        dim(true);
        return wait(600);
      });
    },
    warp: function (link) {         // rush off toward the other world
      if (kind === 'globe') {       // away from the Earth
        setTimeout(function () { dim(true, '#dfe9ff'); }, 600);
        return tween(1.2, function (p) { setWarp(p * p); aimOrbit = orbit = 3.3 + 4 * p * p; });
      }
      lookAt(link.at[0], link.at[1]);
      var course = toward(link.at[0], link.at[1], 1);
      return wait(650).then(function () {
        setTimeout(function () { dim(true, '#dfe9ff'); }, 1150);
        return tween(1.75, function (p) { setWarp(p * p); boost.copy(course).multiplyScalar(46 * p * p * p); });
      });
    },
    dive: function (link) {         // swing the stop to the front and drop toward it
      face(link.stop);
      return wait(650).then(function () {
        setTimeout(function () { dim(true); }, 450);
        return tween(1.0, function (p) { aimOrbit = orbit = 3.3 - 1.95 * ease(p); });
      });
    },
    fade: function () { dim(true); return wait(450); }
  };
  var ARRIVE = {
    door: function (link) {         // come in a step back and walk the rest
      if (!calm) pos.copy(toward(-(aimYaw / RAD) + 180, 0, 0.5));
      dim(false);
      return wait(600);
    },
    warp: function () {             // slow down on arrival
      dim(false);
      if (kind === 'globe') return tween(1.3, function (p) { setWarp((1 - p) * (1 - p)); aimOrbit = orbit = 3.3 + 5 * Math.pow(1 - p, 3); });
      var back = toward(-(aimYaw / RAD), aimPitch / RAD, 1);
      return tween(1.2, function (p) { setWarp((1 - p) * (1 - p)); boost.copy(back).multiplyScalar(30 * Math.pow(1 - p, 3)); });
    },
    dive: function () {             // the photo settles into place
      dim(false);
      return tween(0.9, function (p) { photo.style.transform = p < 1 ? 'scale(' + (1.06 - 0.06 * ease(p)).toFixed(4) + ')' : ''; });
    },
    fade: function () {
      dim(false);
      if (kind === 'globe' && !calm) return tween(0.9, function (p) { aimOrbit = orbit = 2.3 + ease(p); });
      return wait(450);
    }
  };
  function travel(link) {
    if (busy || !here || !link) return;
    busy = true; touched = true;
    nav.hidden = stops.hidden = title.hidden = true;
    (loaded[here].signs || []).forEach(function (s) { s.sign.visible = false; });
    var from = here, item = load(link.to);
    var how = link.how;       // the flights play even when the system asks for reduced motion: they are the point
    LEAVE[how](link).then(function () {
      var slow = setTimeout(function () { fade.style.color = how === 'warp' ? '#33405e' : '#cfcbd6'; fade.textContent = 'Loading…'; }, 400);
      return item.ready.then(function () { clearTimeout(slow); fade.textContent = ''; });
    }).then(function () {
      setWarp(how === 'warp' ? 1 : 0);
      enter(link.to, from);
      return ARRIVE[how](link);
    }).catch(function () {
      dim(false); setWarp(0); boost.set(0, 0, 0); dress(here);
      (loaded[here].signs || []).forEach(function (s) { s.sign.visible = true; });
    }).then(function () { setWarp(0); boost.set(0, 0, 0); busy = false; });
  }

  // ---- pointer, wheel and keys
  var pointers = new Map(), pinch = 0, moved = 0, ray = new THREE.Raycaster();
  function aimRay(e) {
    var box = stage.getBoundingClientRect();
    ray.setFromCamera(new THREE.Vector2((e.clientX - box.left) / box.width * 2 - 1, -((e.clientY - box.top) / box.height * 2 - 1)), camera);
    return box;
  }
  stage.addEventListener('pointerdown', function (e) {
    if (e.target.closest && e.target.closest('button')) return;
    stage.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY, x0: e.clientX, y0: e.clientY });
    pinch = 0; moved = 0; touched = true;
  });
  stage.addEventListener('pointermove', function (e) {
    if (busy) return;
    var p = pointers.get(e.pointerId);
    if (!p) return;
    var dx = e.clientX - p.x, dy = e.clientY - p.y;
    p.x = e.clientX; p.y = e.clientY;
    moved += Math.abs(dx) + Math.abs(dy);
    if (pointers.size === 2 && kind === 'walk') {
      var pts = Array.from(pointers.values()), gap = Math.hypot(pts[0].x - pts[1].x, pts[0].y - pts[1].y);
      if (pinch) walk((gap - pinch) * 0.004, 0);
      pinch = gap;
    } else if (pointers.size === 1) {
      var perPixel = camera.fov * RAD / stage.clientHeight;
      if (kind === 'walk') {                    // the scene moves with the pointer, as if grabbed
        aimYaw += dx * perPixel;
        aimPitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, aimPitch + dy * perPixel));
      } else if (kind === 'globe') {
        aimSpin += dx * 0.006;
        aimTilt = Math.max(-1.2, Math.min(1.2, aimTilt + dy * 0.006));
      }
    }
  });
  stage.addEventListener('pointerup', function (e) {
    var was = pointers.get(e.pointerId);
    if (was && kind === 'album') {                                      // a sideways swipe turns the page
      var across = e.clientX - was.x0;
      if (Math.abs(across) > 40 && Math.abs(across) > 1.5 * Math.abs(e.clientY - was.y0)) step(across < 0 ? 1 : -1);
    }
    if (pointers.delete(e.pointerId) && moved < 6 && here && !busy) {   // a plain click: on a marker or a pin?
      aimRay(e);
      var item = loaded[here];
      if (kind === 'walk') item.signs.forEach(function (s) { if (ray.intersectObject(s.sign).length) travel(s.link); });
      else if (kind === 'globe') {
        var best = null;
        item.pins.forEach(function (pin) {
          if (pin.label.material.opacity < 0.3) return;                 // on the far side
          var hit = ray.intersectObjects(pin.hit)[0];
          if (hit && (!best || hit.distance < best.d)) best = { d: hit.distance, stop: pin.stop };
        });
        if (best) travel(visit(best.stop));
      }
    }
    pinch = 0;
  });
  stage.addEventListener('pointercancel', function (e) { pointers.delete(e.pointerId); pinch = 0; });
  stage.addEventListener('wheel', function (e) {
    e.preventDefault();
    if (busy) return;
    touched = true;
    var step = Math.max(-120, Math.min(120, e.deltaY));
    if (kind === 'walk') walk(-step * 0.0012, 0);
    else if (kind === 'globe') aimOrbit = Math.max(2.3, Math.min(4.6, aimOrbit + step * 0.003));
    else {                                    // scrolling turns one page at a time
      var now = performance.now();
      if (now - steppedAt < 450) { scrolled = 0; return; }
      scrolled += Math.abs(e.deltaX) > Math.abs(e.deltaY) ? e.deltaX : e.deltaY;
      if (Math.abs(scrolled) > 40) { steppedAt = now; turnPage(scrolled > 0 ? 1 : -1); scrolled = 0; }
    }
  }, { passive: false });

  var MOVES = { KeyW: 1, ArrowUp: 1, KeyS: 1, ArrowDown: 1, KeyA: 1, KeyD: 1, ArrowLeft: 1, ArrowRight: 1 };
  var PAGES = { ArrowRight: 1, ArrowDown: 1, KeyD: 1, KeyS: 1, ArrowLeft: -1, ArrowUp: -1, KeyA: -1, KeyW: -1 };
  function onKeyDown(e) {
    if (e.key === 'Escape') { hide(); return; }
    if (e.metaKey || e.ctrlKey || e.altKey || !MOVES[e.code]) return;
    if (kind === 'album') { e.preventDefault(); if (!e.repeat) step(PAGES[e.code]); return; }
    keys[e.code] = true; touched = true;
    e.preventDefault();
  }
  function onKeyUp(e) { keys[e.code] = false; }

  // ---- every frame
  function frame(time) {
    var dt = Math.min((time - last) / 1000 || 0, 0.05);
    last = time;
    var t = frozen === null ? (time - openedAt) / 1000 : frozen;
    for (var i = tweens.length - 1; i >= 0; i--) {
      var tw = tweens[i];
      tw.t += dt;
      tw.fn(Math.min(1, tw.t / tw.d));
      if (tw.t >= tw.d) { tweens.splice(i, 1); tw.done(); }
    }
    var k = 1 - Math.exp(-dt * 9), slow = 1 - Math.exp(-dt * 4);
    if (kind === 'walk') {
      if (!busy) {
        var f = (keys.KeyW || keys.ArrowUp ? 1 : 0) - (keys.KeyS || keys.ArrowDown ? 1 : 0);
        var s = (keys.KeyD ? 1 : 0) - (keys.KeyA ? 1 : 0);
        var blocked = (f || s) ? walk(f * SPEED * dt, s * SPEED * dt) : false;
        pushing = (blocked && f > 0 && doorAhead()) ? pushing + dt : 0;
        if (pushing > 0.45) { pushing = 0; travel(doorAhead()); }
        aimYaw += ((keys.ArrowLeft ? 1 : 0) - (keys.ArrowRight ? 1 : 0)) * 1.4 * dt;
        // Until the visitor takes over, pan slowly so the room behind the camera comes into view.
        if (!touched && !calm && time - openedAt > 1800) aimYaw -= 0.14 * dt;
      }
      yaw += (aimYaw - yaw) * k;
      pitch += (aimPitch - pitch) * k;
      pos.lerp(aimPos, k);
      camera.position.copy(pos).add(boost);
      camera.rotation.set(pitch, yaw, 0);
    } else if (kind === 'globe') {
      var item = loaded[here];
      if (!busy && !pointers.size && !calm) aimSpin += 0.03 * dt;       // the Earth keeps turning
      spin += (aimSpin - spin) * slow;
      tilt += (aimTilt - tilt) * slow;
      orbit += (aimOrbit - orbit) * k;
      item.globe.rotation.set(tilt, spin, 0);
      camera.position.set(0, 0, orbit);
      camera.rotation.set(0, 0, 0);
      item.globe.updateMatrixWorld();
      item.pins.forEach(function (pin) {                              // name tags fade out on the far side
        focus.copy(pin.at).applyMatrix4(item.globe.matrixWorld);
        var facing = focus.dot(toEye.copy(camera.position).sub(focus).normalize());
        pin.label.material.opacity = Math.max(0, Math.min(1, (facing - 0.05) / 0.25)) * Math.max(0, Math.min(1, (orbit - 1.9) / 0.4));
      });
    }
    animate(t);
    if (kind !== 'album') renderer.render(scene, camera);      // an album is a flat picture laid over the view
  }

  // Everything that moves by itself in the walk scenes: the splat motion, the flash, the beacon, the satellite.
  var frozen = null, flashAt = 2.5, flashGap = 6, moved30 = -1;
  function animate(t) {
    var item = here && loaded[here];
    if (kind !== 'walk') { wash.style.opacity = 0; return; }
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
    tweens.length = 0;
    keys = {}; touched = false; busy = false; last = 0; pushing = 0; openedAt = performance.now();
    setWarp(0);
    enter('studio');
    dim(false);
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

  // The rest is for the page and for tests: go somewhere directly, and report where one is.
  return {
    show: show, hide: hide, camera: camera, scene: scene,
    ready: function (name) { return load(name).ready; },
    place: function () { return here; },
    busy: function () { return busy; },
    travel: function (to) {         // follow the current place's link (or stop) that leads to `to`
      var link = PLACES[here].links.filter(function (l) { return l.to === to; })[0];
      var stop = STOPS.filter(function (s) { return s.to === to; })[0];
      travel(link || (kind === 'globe' && stop ? visit(stop) : PLACES[here].links[0]));
    },
    jump: function (name, from) { return load(name).ready.then(function () { enter(name, from); }); },
    freeze: function (seconds, flashSeconds) { frozen = seconds; if (flashSeconds !== undefined) flashAt = seconds - flashSeconds; },
    warp: setWarp,
    look: function (yawDeg, pitchDeg) { touched = true; aimYaw = yaw = -yawDeg * RAD; aimPitch = pitch = pitchDeg * RAD; },
    stand: function (x, z) { touched = true; aimPos.set(x, 0, z); pos.copy(aimPos); },
    turn: function (stopIndex) { touched = true; face(STOPS[stopIndex], true); },
    photo: function (index) { if (kind === 'album' && index >= 0) pick(index); return shot; }
  };
}

// `sceneUrl` is the studio's scene file; every other file sits next to it.
export function openWorld(sceneUrl) {
  if (!ui) ui = build(sceneUrl.slice(0, sceneUrl.lastIndexOf('/') + 1));
  ui.show();
  return ui;
}
