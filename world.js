// "Explore in 3D": a small navigable scene predicted from the single profile photo.
// The photo was lifted to 3D Gaussian splats offline (SHARP), slimmed down and stored
// as an .spz file; this module renders it with Spark on three.js in a lightbox.
// It is imported on demand, so none of this loads until a visitor asks for it.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { SparkRenderer, SplatMesh } from '@sparkjsdev/spark';

// The scene was predicted for a camera at the origin looking down -z; these match it.
var ASPECT = 749 / 1048;
var FOV = 60.8;                              // vertical field of view of the source photo
var TARGET = new THREE.Vector3(0, 0, -1.45); // roughly the subject; the camera orbits this
// The prediction is only trustworthy near the original viewpoint, so the orbit is limited.
var MAX_YAW = 0.36, MAX_PITCH = 0.2, MIN_DIST = 0.95, MAX_DIST = 1.7;
var WALL = '#e4dee6';  // the lit studio wall: shows through wherever the prediction has no data
var EDGE = '#beb8c4';  // the darker vignette tone the frame fades to at its borders

var CSS =
  '.world-veil{position:fixed;inset:0;z-index:1000;display:flex;flex-direction:column;align-items:center;' +
  'justify-content:center;background:rgba(18,16,22,.86);opacity:0;transition:opacity .25s ease;}' +
  '.world-veil.open{opacity:1;}' +
  '.world-stage{position:relative;height:min(84vh,860px);max-width:92vw;aspect-ratio:749/1048;' +
  'border-radius:6px;overflow:hidden;background:' + EDGE + ';cursor:grab;touch-action:none;}' +
  '.world-stage:active{cursor:grabbing;}' +
  '.world-stage canvas{display:block;width:100%;height:100%;}' +
  // soft edge so the borders of the predicted scene fade into the backdrop colour
  '.world-stage::after{content:"";position:absolute;inset:0;pointer-events:none;' +
  'box-shadow:inset 0 0 70px 26px ' + EDGE + ';}' +
  '.world-note{position:absolute;left:0;right:0;top:50%;transform:translateY(-50%);text-align:center;' +
  'color:#3b3740;font:14px Lato,Verdana,Helvetica,sans-serif;pointer-events:none;}' +
  '.world-caption{margin-top:12px;max-width:92vw;text-align:center;color:#d9d5df;' +
  'font:13px Lato,Verdana,Helvetica,sans-serif;line-height:1.5;}' +
  '.world-caption span{color:#a49fad;}' +
  '.world-close{position:fixed;top:14px;right:18px;width:38px;height:38px;border:0;border-radius:50%;' +
  'background:rgba(255,255,255,.14);color:#fff;font:22px/38px Lato,Verdana,sans-serif;cursor:pointer;}' +
  '.world-close:hover,.world-close:focus-visible{background:rgba(255,255,255,.28);outline:none;}';

var ui = null;

function build(splatUrl) {
  var style = document.createElement('style');
  style.textContent = CSS;
  document.head.appendChild(style);

  var veil = document.createElement('div');
  veil.className = 'world-veil';
  veil.setAttribute('role', 'dialog');
  veil.setAttribute('aria-modal', 'true');
  veil.setAttribute('aria-label', '3D scene generated from the profile photo');
  var stage = document.createElement('div');
  stage.className = 'world-stage';
  var note = document.createElement('div');
  note.className = 'world-note';
  note.textContent = 'Loading 3D scene…';
  var caption = document.createElement('div');
  caption.className = 'world-caption';
  caption.innerHTML = 'Drag to look around · scroll or pinch to zoom<br>' +
    '<span>A 3D scene predicted from this one photo, rendered as Gaussian splats</span>';
  var close = document.createElement('button');
  close.className = 'world-close';
  close.type = 'button';
  close.setAttribute('aria-label', 'Close 3D view');
  close.textContent = '×';
  stage.appendChild(note);
  veil.appendChild(stage);
  veil.appendChild(caption);
  veil.appendChild(close);
  document.body.appendChild(veil);

  var renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(new THREE.Color(WALL), 1);
  stage.insertBefore(renderer.domElement, note);

  var scene = new THREE.Scene();
  var camera = new THREE.PerspectiveCamera(FOV, ASPECT, 0.05, 50);
  scene.add(new SparkRenderer({ renderer: renderer }));
  var mesh = new SplatMesh({ url: splatUrl });
  scene.add(mesh);

  var controls = new OrbitControls(camera, renderer.domElement);
  controls.target.copy(TARGET);
  controls.enablePan = false;
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.rotateSpeed = 0.45;
  controls.zoomSpeed = 0.6;
  controls.minAzimuthAngle = -MAX_YAW;
  controls.maxAzimuthAngle = MAX_YAW;
  controls.minPolarAngle = Math.PI / 2 - MAX_PITCH;
  controls.maxPolarAngle = Math.PI / 2 + MAX_PITCH;
  controls.minDistance = MIN_DIST;
  controls.maxDistance = MAX_DIST;

  function fit() {
    var w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  // Until the visitor takes over, sway gently so the scene reads as 3D at a glance.
  var calm = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  var touched = false, swayStart = 0;
  controls.addEventListener('start', function () { touched = true; });

  function frame(time) {
    if (!touched && !calm) {
      if (!swayStart) swayStart = time;
      var t = (time - swayStart) / 1000;
      var yaw = 0.2 * Math.sin(t * 0.9), dist = -TARGET.z;
      camera.position.set(TARGET.x + dist * Math.sin(yaw), TARGET.y, TARGET.z + dist * Math.cos(yaw));
    }
    controls.update();
    renderer.render(scene, camera);
  }

  var opener = null;
  function onKey(e) { if (e.key === 'Escape') hide(); }
  function show() {
    opener = document.activeElement;
    veil.style.display = 'flex';
    fit();
    camera.position.set(0, 0, 0); // start from the photo's own viewpoint
    controls.update();
    touched = false;
    swayStart = 0;
    renderer.setAnimationLoop(frame);
    requestAnimationFrame(function () { veil.classList.add('open'); });
    document.addEventListener('keydown', onKey);
    window.addEventListener('resize', fit);
    close.focus();
  }
  function hide() {
    veil.classList.remove('open');
    renderer.setAnimationLoop(null);
    document.removeEventListener('keydown', onKey);
    window.removeEventListener('resize', fit);
    setTimeout(function () { veil.style.display = 'none'; }, 250);
    if (opener && opener.focus) opener.focus();
  }
  close.addEventListener('click', hide);
  veil.addEventListener('click', function (e) { if (e.target === veil) hide(); });

  mesh.initialized.then(function () {
    note.remove();
  }, function () {
    note.textContent = 'Sorry, the 3D scene could not be loaded.';
  });

  return { show: show, hide: hide, mesh: mesh, camera: camera, controls: controls };
}

export function openWorld(splatUrl) {
  if (!ui) ui = build(splatUrl);
  ui.show();
  return ui;
}
