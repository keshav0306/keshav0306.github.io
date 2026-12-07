// Interactive profile photo: depth parallax and relighting.
// The photo shifts in 3D as the pointer moves, driven by a monocular depth map
// (Depth Anything V2), and the pointer acts as a small lamp held in front of it:
// surfaces are shaded with estimated normals (Marigold) and cast soft shadows traced
// over the depth map (red channel: edges grown for the parallax; green: the true
// surface, for lighting). Falls back to the plain <img>
// when WebGL is unavailable or on touch devices. Visitors who prefer reduced
// motion only get the effects while the pointer is over the photo itself.
(function () {
  var img = document.querySelector('img[data-depth]');
  if (!img || !window.matchMedia) return;
  if (!window.matchMedia('(hover: hover) and (pointer: fine)').matches) return;
  var photoOnly = window.matchMedia('(prefers-reduced-motion: reduce)').matches;

  var MAX_SHIFT_X = 0.045; // shift of the nearest point, as a fraction of image width
  var MAX_SHIFT_Y = 0.025; // same, as a fraction of image height
  var EASE = 0.08;         // per-frame easing toward the pointer
  var LIGHT_REACH = 1.5;   // lamp fades out this many photo-widths away from the photo

  var VERT =
    'attribute vec2 a_pos;' +
    'varying vec2 v_uv;' +
    'void main(){ v_uv = a_pos * 0.5 + 0.5; gl_Position = vec4(a_pos, 0.0, 1.0); }';

  // For each output pixel, march from the nearest depth layer to the farthest and
  // take the first surface hit, so near objects correctly occlude far ones. The
  // surface found is then lit by a point light at the pointer.
  // Depth reads name their mip level explicitly (DEPTH), which needs a widely supported
  // WebGL extension; without it the shader is built with shadows switched off.
  var FRAG_HEAD_LOD =
    '#extension GL_EXT_shader_texture_lod : enable\n' +
    '#define DEPTH(uv, lod) texture2DLodEXT(u_depth, uv, lod)\n' +
    '#define SHADOWS 1\n';
  var FRAG_HEAD_PLAIN =
    '#define DEPTH(uv, lod) texture2D(u_depth, uv)\n';
  var FRAG =
    'precision highp float;' +
    'uniform sampler2D u_img;' +
    'uniform sampler2D u_depth;' +
    'uniform sampler2D u_normal;' +
    'uniform vec2 u_shift;' +
    'uniform vec3 u_light;' +   // xy: lamp position in image coordinates, z: strength 0..1
    'uniform float u_aspect;' + // image width / height
    'varying vec2 v_uv;' +
    'const float FOCUS = 0.15;' + // depth of the backdrop: it stays still
    'const int STEPS = 40;' +
    'const float RELIEF = 0.35;' +     // how far the nearest point stands out from the farthest, in image heights
    'const int SHADOW_STEPS = 72;' +
    'const float SHADOW_BLUR = 16.0;' +  // how quickly a shadow edge softens with distance from what casts it
    'const float SHADOW_RELIEF = 0.16;' + // relief used for shadows only: smaller keeps them short and close to the subject
    'const float SHADOW_DEPTH = 0.7;' +  // how much of the lamp light a full shadow removes
    'void main(){' +
    '  float prevL = 1.0;' +
    '  float prevGap = 0.0;' +
    '  float layer = 0.0;' +
    '  for (int i = 0; i < STEPS; i++) {' +
    '    float L = 1.0 - float(i) / float(STEPS - 1);' +
    '    float h = DEPTH(v_uv - u_shift * (L - FOCUS), 0.0).r;' +
    '    if (h >= L) {' +
    '      float t = prevGap / max(prevGap + (h - L), 1e-5);' +
    '      layer = i == 0 ? L : mix(prevL, L, t);' +
    '      break;' +
    '    }' +
    '    prevL = L;' +
    '    prevGap = L - h;' +
    '  }' +
    '  vec2 src = v_uv - u_shift * (layer - FOCUS);' +
    '  vec3 col = texture2D(u_img, src).rgb;' +
    '  if (u_light.z > 0.002) {' +
    '    vec3 n = normalize(texture2D(u_normal, src).rgb * 2.0 - 1.0);' +
    '    vec3 p = vec3((v_uv.x - 0.5) * u_aspect, v_uv.y - 0.5, DEPTH(src, 0.0).g * RELIEF);' +
    '    vec3 toLight = vec3((u_light.x - 0.5) * u_aspect, u_light.y - 0.5, 0.6) - p;' +
    '    float fall = 1.0 / (1.0 + 2.2 * dot(toLight, toLight));' +
    '    vec3 l = normalize(toLight);' +
    // Cast shadows: walk from the surface toward the lamp across the depth map; anything
    // that rises above that line blocks the light. The depth map is read from blurrier
    // mip levels the farther the walk gets, so shadow edges soften with distance.
    '    float lit = 1.0;\n' +
    '#ifdef SHADOWS\n' +
    '    float base = p.z * SHADOW_RELIEF / RELIEF;' +
    '    float rise = 0.6 - base;' +
    '    float reach = clamp((0.9 * SHADOW_RELIEF - base) / rise, 0.0, 1.0);' +
    '    vec2 stride = vec2(toLight.x / u_aspect, toLight.y) * reach / float(SHADOW_STEPS);' +
    '    for (int i = 0; i < SHADOW_STEPS; i++) {' +
    '      float f = float(i) + 0.5;' +
    '      float t = reach * f / float(SHADOW_STEPS);' +
    '      float h = DEPTH(src + stride * f, t * SHADOW_BLUR).g * SHADOW_RELIEF;' +
    '      float clearance = base + rise * t + 0.003 - h;' +
    '      lit = min(lit, clamp(1.0 + clearance / 0.016, 0.0, 1.0));' +
    '    }' +
    '    lit = mix(1.0, lit, SHADOW_DEPTH);\n' +
    '#endif\n' +
    '    float wrap = dot(n, l) * 0.5 + 0.5;' + // soft "half-Lambert" shading: nothing goes fully black
    '    float diffuse = wrap * wrap * fall * lit;' +
    '    float spec = pow(max(dot(n, normalize(l + vec3(0.0, 0.0, 1.0))), 0.0), 36.0) * fall * lit;' +
    '    vec3 relit = col * (0.62 + 0.95 * diffuse) + 0.04 * spec;' +
    '    col = mix(col, relit, u_light.z);' +
    '  }' +
    '  gl_FragColor = vec4(col, 1.0);' +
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
    var hasLod = !!gl.getExtension('EXT_shader_texture_lod');
    var vs = compile(gl.VERTEX_SHADER, VERT);
    var fs = compile(gl.FRAGMENT_SHADER, (hasLod ? FRAG_HEAD_LOD : FRAG_HEAD_PLAIN) + FRAG);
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
    // The depth map is resampled to a square power-of-two size so it can carry mip levels,
    // which the shadow tracing reads for soft edges.
    makeTexture(1);
    var square = document.createElement('canvas');
    square.width = square.height = 512;
    square.getContext('2d').drawImage(depth, 0, 0, 512, 512);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, square);
    if (hasLod) {
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    }
    // Normals arrive later; until then a flat placeholder keeps the lamp switched off.
    makeTexture(2);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE,
      new Uint8Array([128, 128, 255, 255]));
    gl.uniform1i(gl.getUniformLocation(prog, 'u_img'), 0);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_depth'), 1);
    gl.uniform1i(gl.getUniformLocation(prog, 'u_normal'), 2);
    gl.uniform1f(gl.getUniformLocation(prog, 'u_aspect'), img.naturalWidth / img.naturalHeight);
    var uShift = gl.getUniformLocation(prog, 'u_shift');
    var uLight = gl.getUniformLocation(prog, 'u_light');

    var canRelight = false;
    var normalsUrl = img.getAttribute('data-normals');
    if (normalsUrl) {
      var normals = new Image();
      normals.onload = function () {
        gl.activeTexture(gl.TEXTURE2);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, normals);
        canRelight = true;
      };
      normals.src = normalsUrl;
    }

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

    // Eased state: [shift x, shift y, lamp x, lamp y, lamp strength].
    var cur = [0, 0, 0.5, 0.5, 0], target = [0, 0, 0.5, 0.5, 0], running = false;
    function draw() {
      gl.uniform2f(uShift, -cur[0] * MAX_SHIFT_X, cur[1] * MAX_SHIFT_Y);
      gl.uniform3f(uLight, cur[2], 1 - cur[3], canRelight ? cur[4] : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
    }
    function tick() {
      var rest = 0;
      for (var i = 0; i < 5; i++) {
        cur[i] += (target[i] - cur[i]) * EASE;
        rest += Math.abs(target[i] - cur[i]);
      }
      draw();
      if (rest > 0.002) requestAnimationFrame(tick);
      else running = false;
    }
    function aim(shiftX, shiftY, lampX, lampY, lampStrength) {
      target[0] = shiftX;
      target[1] = shiftY;
      target[4] = lampStrength;
      if (lampStrength > 0) {
        target[2] = lampX;
        target[3] = lampY;
        // A lamp that was off appears at the pointer instead of sliding in from its old spot.
        if (cur[4] < 0.02) { cur[2] = lampX; cur[3] = lampY; }
      }
      if (!running) { running = true; requestAnimationFrame(tick); }
    }
    function rest() { aim(0, 0, 0, 0, 0); }

    // The parallax follows the pointer across the whole window, and the lamp sits at
    // the pointer, fading as it moves away from the photo. Visitors who prefer
    // reduced motion get both only while the pointer is over the photo.
    if (photoOnly) {
      holder.addEventListener('mousemove', function (e) {
        var r = holder.getBoundingClientRect();
        var x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
        aim(x * 2 - 1, y * 2 - 1, x, y, 1);
      }, { passive: true });
      holder.addEventListener('mouseleave', rest);
    } else {
      window.addEventListener('mousemove', function (e) {
        var r = holder.getBoundingClientRect();
        var x = (e.clientX - r.left) / r.width, y = (e.clientY - r.top) / r.height;
        var dx = Math.max(-x, 0, x - 1), dy = Math.max(-y, 0, y - 1) * r.height / r.width;
        var strength = Math.max(0, 1 - Math.sqrt(dx * dx + dy * dy) / LIGHT_REACH);
        aim(e.clientX / window.innerWidth * 2 - 1, e.clientY / window.innerHeight * 2 - 1, x, y, strength);
      }, { passive: true });
      document.documentElement.addEventListener('mouseleave', rest);
    }
    canvas.addEventListener('webglcontextlost', function () { canvas.style.display = 'none'; });

    if (window.ResizeObserver) new ResizeObserver(resize).observe(img);
    else window.addEventListener('resize', resize);
    resize();
  }
})();
