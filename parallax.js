// Depth parallax for the profile photo.
// The photo shifts in 3D as the pointer moves, driven by a monocular depth map
// (Depth Anything V2). Falls back to the plain <img> when WebGL is unavailable
// or on touch devices. Visitors who prefer reduced motion only get the effect
// while the pointer is over the photo itself, never from moving around the page.
(function () {
  var img = document.querySelector('img[data-depth]');
  if (!img || !window.matchMedia) return;
  if (!window.matchMedia('(hover: hover) and (pointer: fine)').matches) return;
  var photoOnly = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var MAX_SHIFT_X = 0.045; // shift of the nearest point, as a fraction of image width
  var MAX_SHIFT_Y = 0.025; // same, as a fraction of image height
  var EASE = 0.08;         // per-frame easing toward the pointer

  var VERT =
    'attribute vec2 a_pos;' +
    'varying vec2 v_uv;' +
    'void main(){ v_uv = a_pos * 0.5 + 0.5; gl_Position = vec4(a_pos, 0.0, 1.0); }';

  // For each output pixel, march from the nearest depth layer to the farthest and
  // take the first surface hit, so near objects correctly occlude far ones.
  var FRAG =
    'precision highp float;' +
    'uniform sampler2D u_img;' +
    'uniform sampler2D u_depth;' +
    'uniform vec2 u_shift;' +
    'varying vec2 v_uv;' +
    'const float FOCUS = 0.15;' + // depth of the backdrop: it stays still
    'const int STEPS = 40;' +
    'void main(){' +
    '  float prevL = 1.0;' +
    '  float prevGap = 0.0;' +
    '  float layer = 0.0;' +
    '  for (int i = 0; i < STEPS; i++) {' +
    '    float L = 1.0 - float(i) / float(STEPS - 1);' +
    '    float h = texture2D(u_depth, v_uv - u_shift * (L - FOCUS)).r;' +
    '    if (h >= L) {' +
    '      float t = prevGap / max(prevGap + (h - L), 1e-5);' +
    '      layer = i == 0 ? L : mix(prevL, L, t);' +
    '      break;' +
    '    }' +
    '    prevL = L;' +
    '    prevGap = L - h;' +
    '  }' +
    '  gl_FragColor = texture2D(u_img, v_uv - u_shift * (layer - FOCUS));' +
    '}';

  function whenLoaded(image, cb) {
    if (image.complete && image.naturalWidth) cb();
    else image.addEventListener('load', cb, { once: true });
  }

  var depth = new Image();
  depth.src = img.getAttribute('data-depth');
  whenLoaded(img, function () { whenLoaded(depth, start); });

  function start() {
    var canvas = document.createElement('canvas');
    var gl = canvas.getContext('webgl', { antialias: false, alpha: false });
    if (!gl) return;

    function compile(type, src) {
      var s = gl.createShader(type);
      gl.shaderSource(s, src);
      gl.compileShader(s);
      return gl.getShaderParameter(s, gl.COMPILE_STATUS) ? s : null;
    }
    var vs = compile(gl.VERTEX_SHADER, VERT);
    var fs = compile(gl.FRAGMENT_SHADER, FRAG);
    if (!vs || !fs) return;
    var prog = gl.createProgram();
    gl.attachShader(prog, vs);
    gl.attachShader(prog, fs);
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) return;
    gl.useProgram(prog);

    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW);
    var aPos = gl.getAttribLocation(prog, 'a_pos');
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 2, gl.FLOAT, false, 0, 0);

    gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, true);
    function makeTexture(unit) {
      var tex = gl.createTexture();
      gl.activeTexture(gl.TEXTURE0 + unit);
      gl.bindTexture(gl.TEXTURE_2D, tex);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
      return tex;
    }
    makeTexture(0);
    makeTexture(1);
    gl.activeTexture(gl.TEXTURE1);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, depth);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_img'), 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_depth'), 1);
    var uShift = gl.getUniformLocation(prog, 'u_shift');

    // Overlay the canvas exactly on top of the <img>, which stays as the fallback.
    var holder = img.parentNode;
    holder.style.position = 'relative';
    holder.style.display = 'block';
    img.style.display = 'block';
    canvas.setAttribute('aria-hidden', 'true');
    canvas.style.cssText = 'position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none;';
    holder.appendChild(canvas);

    // Upload the photo pre-scaled to the canvas size so it stays as sharp as the <img>.
    var scratch = document.createElement('canvas');
    function resize() {
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      var w = Math.min(Math.round(img.clientWidth * dpr), img.naturalWidth);
      var h = Math.round(w * img.naturalHeight / img.naturalWidth);
      if (!w || !h || (w === canvas.width && h === canvas.height)) return;
      canvas.width = scratch.width = w;
      canvas.height = scratch.height = h;
      var ctx = scratch.getContext('2d');
      ctx.imageSmoothingQuality = 'high';
      ctx.drawImage(img, 0, 0, w, h);
      gl.activeTexture(gl.TEXTURE0);
      gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, scratch);
      gl.viewport(0, 0, w, h);
      draw();
    }

    var cur = [0, 0], target = [0, 0], running = false;
    function draw() {
      gl.uniform2f(uShift, -cur[0] * MAX_SHIFT_X, cur[1] * MAX_SHIFT_Y);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    function tick() {
      cur[0] += (target[0] - cur[0]) * EASE;
      cur[1] += (target[1] - cur[1]) * EASE;
      draw();
      if (Math.abs(target[0] - cur[0]) + Math.abs(target[1] - cur[1]) > 0.001) {
        requestAnimationFrame(tick);
      } else {
        running = false;
      }
    }
    function aim(x, y) {
      target[0] = x;
      target[1] = y;
      if (!running) { running = true; requestAnimationFrame(tick); }
    }

    // Pointer position mapped to [-1, 1]: across the whole window by default,
    // across the photo only for visitors who prefer reduced motion.
    if (photoOnly) {
      holder.addEventListener('mousemove', function (e) {
        var r = holder.getBoundingClientRect();
        aim((e.clientX - r.left) / r.width * 2 - 1, (e.clientY - r.top) / r.height * 2 - 1);
      }, { passive: true });
      holder.addEventListener('mouseleave', function () { aim(0, 0); });
    } else {
      window.addEventListener('mousemove', function (e) {
        aim(e.clientX / window.innerWidth * 2 - 1, e.clientY / window.innerHeight * 2 - 1);
      }, { passive: true });
      document.documentElement.addEventListener('mouseleave', function () { aim(0, 0); });
    }
    canvas.addEventListener('webglcontextlost', function () { canvas.style.display = 'none'; });

    if (window.ResizeObserver) new ResizeObserver(resize).observe(img);
    else window.addEventListener('resize', resize);
    resize();
  }
})();
