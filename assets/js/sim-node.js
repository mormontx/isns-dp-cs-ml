/**
 * sim-node.js — Simulation 1 of 4: the computational node.
 *
 * Classic script (no ES modules, no dependencies). Load it AFTER mlkit.js and
 * interact.js:
 *   <script src="assets/js/mlkit.js"></script>
 *   <script src="assets/js/interact.js"></script>
 *   <script src="assets/js/sim-node.js"></script>
 *
 * It exposes a single global `window.SimNode` whose pure functions (z, a,
 * prediction, centroid, nearest point, equation, line geometry) run with no DOM
 * present, so a Node self-test can `require()` the same file. All randomness
 * comes from ML.datasets.twoClusters({ seed: 7 }) — there is no Math.random()
 * anywhere.
 *
 * DOM wiring lives only inside `init()`, which is called on DOMContentLoaded and
 * no-ops if the expected elements are absent. The direct-manipulation layer is
 * driven through the contracted `window.Interact` API (classic global, loaded by
 * interact.js): Interact.enableDrag / Interact.redraw / Interact.announce. Every
 * coordinate Interact hands us is already in data space (via our `toData`).
 */
(function (ML) {
  "use strict";

  var ACTIVATIONS = { Sigmoid: "sigmoid", ReLU: "relu", Tanh: "tanh", Step: "step" };
  var ACT_DISPLAY = { sigmoid: "sigmoid", relu: "ReLU", tanh: "tanh", step: "step" };

  var DEFAULTS = { w1: 0.80, w2: -0.60, b: 0.00, act: "sigmoid", showBoundary: true };
  var DATASET_SEED = 7;
  var HOVER_RADIUS = 0.45;

  // Grab radii in CSS pixels, converted to data units at hit-test time so they
  // feel identical at every canvas size. "~14px" for the boundary, "~10px" for
  // a dot (as specified).
  var BOUNDARY_GRAB_PX = 14;
  var POINT_GRAB_PX = 10;

  // Keyboard nudge steps (data units / radians). Shift = fine step.
  var COARSE_ANGLE = 0.04;   // ~2.3 degrees per arrow press
  var FINE_ANGLE = 0.01;
  var COARSE_TRANS = 0.10;   // data units
  var FINE_TRANS = 0.02;
  var COARSE_POINT = 0.10;
  var FINE_POINT = 0.02;

  // Plot ranges for the small activation-curve canvas (z axis and a axis).
  var ACT_RANGE = {
    sigmoid: { zMin: -3, zMax: 3, yMin: 0, yMax: 1 },
    relu:    { zMin: -3, zMax: 3, yMin: 0, yMax: 3 },
    tanh:    { zMin: -3, zMax: 3, yMin: -1, yMax: 1 },
    step:    { zMin: -3, zMax: 3, yMin: -0.2, yMax: 1.2 },
  };

  /* ====================================================================== */
  /* Pure logic (no DOM)                                                    */
  /* ====================================================================== */

  function normalizeState(o) {
    var s = o || {};
    var st = {
      w1: s.w1 != null ? Number(s.w1) : DEFAULTS.w1,
      w2: s.w2 != null ? Number(s.w2) : DEFAULTS.w2,
      b:  s.b  != null ? Number(s.b)  : DEFAULTS.b,
      act: s.act || DEFAULTS.act,
    };
    if (!ACT_DISPLAY[st.act]) st.act = DEFAULTS.act;
    return st;
  }

  /** z = w1·x1 + w2·x2 + b */
  function zOf(st, x, y) {
    return st.w1 * x + st.w2 * y + st.b;
  }

  /** Activation output a = act(z). */
  function actOf(st, z) {
    return ML.act[st.act](z);
  }

  /** Activation output for a point. */
  function aOf(st, x, y) {
    return actOf(st, zOf(st, x, y));
  }

  /** Predicted class: a >= 0.5 ? 1 : 0. */
  function predictOf(st, x, y) {
    return aOf(st, x, y) >= 0.5 ? 1 : 0;
  }

  /** Convenience: prediction with the page's default weights. */
  function predict(x, y) {
    return predictOf(DEFAULTS, x, y);
  }

  /** Mean of all points carrying the given label. */
  function centroid(points, label) {
    var sx = 0, sy = 0, n = 0;
    for (var i = 0; i < points.length; i++) {
      if (points[i].label === label) { sx += points[i].x; sy += points[i].y; n++; }
    }
    return n ? { x: sx / n, y: sy / n } : { x: 0, y: 0 };
  }

  /** The fixed probe point: the centroid of the class-1 blob. */
  function probe(points) {
    return centroid(points, 1);
  }

  function fmtTerm(v, name) {
    var mag = ML.fmt(Math.abs(v), 2);
    return (v < 0 ? "(−" + mag + ")" : mag) + "·" + name;
  }

  /** Live equation, e.g. "z = 0.80·x₁ + (−0.60)·x₂ + 0.00". */
  function equation(st) {
    return "z = " + fmtTerm(st.w1, "x₁") + " + " + fmtTerm(st.w2, "x₂") + " + " + ML.fmt(st.b, 2);
  }

  /** Nearest point within `radius` (data units), or null. */
  function nearestPoint(points, x, y, radius) {
    var r = radius != null ? radius : HOVER_RADIUS;
    var best = null, bestD = Infinity;
    for (var i = 0; i < points.length; i++) {
      var dx = points[i].x - x;
      var dy = points[i].y - y;
      var d = Math.sqrt(dx * dx + dy * dy);
      if (d <= r && d < bestD) { bestD = d; best = { index: i, point: points[i], dist: d }; }
    }
    return best;
  }

  /** Inverse of ML.plot's square transform: canvas pixel -> data coords. */
  function dataFromBox(extent, w, h, px, py) {
    var lo = extent[0], hi = extent[1];
    var span = (hi - lo) || 1;
    var size = Math.min(w, h);
    var ox = (w - size) / 2;
    var oy = (h - size) / 2;
    var scale = size / span;
    return { x: lo + (px - ox) / scale, y: hi - (py - oy) / scale };
  }

  /** Clamp a data point into the square extent [lo, hi]². */
  function clampToExtent(x, y, extent) {
    var lo = extent[0], hi = extent[1];
    return { x: ML.clamp(x, lo, hi), y: ML.clamp(y, lo, hi) };
  }

  /**
   * The two points where the decision line (z = 0) crosses the square extent.
   * Returns [], [A] (line through a corner) or [A, B].
   */
  function lineAnchors(st, extent) {
    var lo = extent[0], hi = extent[1];
    var w1 = st.w1, w2 = st.w2, b = st.b;
    var pts = [];
    function push(x, y) {
      for (var i = 0; i < pts.length; i++) {
        var dx = pts[i].x - x, dy = pts[i].y - y;
        if (dx * dx + dy * dy < 1e-10) return; // duplicate (line through a corner)
      }
      pts.push({ x: x, y: y });
    }
    if (Math.abs(w2) > 1e-9) {
      var yl = -(w1 * lo + b) / w2;
      var yr = -(w1 * hi + b) / w2;
      if (yl >= lo && yl <= hi) push(lo, yl);
      if (yr >= lo && yr <= hi) push(hi, yr);
    }
    if (Math.abs(w1) > 1e-9) {
      var xb = -(w2 * lo + b) / w1;
      var xt = -(w2 * hi + b) / w1;
      if (xb >= lo && xb <= hi) push(xb, lo);
      if (xt >= lo && xt <= hi) push(xt, hi);
    }
    return pts;
  }

  /** Parametric position of `(x, y)` projected onto the segment A→B, in [0,1]. */
  function projectionT(st, x, y, extent) {
    var anchors = lineAnchors(st, extent);
    if (anchors.length < 2) return 0.5;
    var ax = anchors[0].x, ay = anchors[0].y;
    var dx = anchors[1].x - ax, dy = anchors[1].y - ay;
    var L2 = dx * dx + dy * dy;
    if (L2 < 1e-12) return 0.5;
    return ML.clamp(((x - ax) * dx + (y - ay) * dy) / L2, 0, 1);
  }

  /**
   * Recompute { w1, w2, b } so z = 0 passes through A and B, keeping the weight
   * vector at `magnitude` (the line's steepness is preserved while dragging).
   * `prefer` ({w1,w2}) fixes the sign so the class-1 side does not flip.
   */
  function weightsFromAnchors(A, B, magnitude, prefer) {
    var dx = B.x - A.x, dy = B.y - A.y;
    var len = Math.sqrt(dx * dx + dy * dy);
    if (len < 1e-9) return null;
    var mag = magnitude > 0 ? magnitude : 1;
    var w1 = (dy / len) * mag;
    var w2 = (-dx / len) * mag;
    if (prefer && w1 * prefer.w1 + w2 * prefer.w2 < 0) { w1 = -w1; w2 = -w2; }
    return { w1: w1, w2: w2, b: -(w1 * A.x + w2 * A.y) };
  }

  /* ====================================================================== */
  /* DOM wiring (browser only, no-ops if elements are missing)              */
  /* ====================================================================== */

  function init() {
    var canvas = document.getElementById("node-canvas");
    var actCanvas = document.getElementById("node-act-canvas");
    var readout = document.getElementById("node-readout");
    var sourceLabel = document.getElementById("node-point-source");
    var actName = document.getElementById("node-act-name");
    var w1 = document.getElementById("node-w1");
    var w2 = document.getElementById("node-w2");
    var bias = document.getElementById("node-b");
    var w1Val = document.getElementById("node-w1-value");
    var w2Val = document.getElementById("node-w2-value");
    var biasVal = document.getElementById("node-b-value");
    var actSelect = document.getElementById("node-act");
    var showBoundary = document.getElementById("node-show-boundary");
    var resetBtn = document.getElementById("node-reset");
    var addABtn = document.querySelector('.bench-toolbar .seg-toggle .seg[data-class="0"]');
    var addBBtn = document.querySelector('.bench-toolbar .seg-toggle .seg[data-class="1"]');
    var removeBtn = document.getElementById("node-remove-point");

    if (!canvas || !actCanvas || !readout || !w1 || !w2 || !bias || !actSelect || !showBoundary || !resetBtn) {
      return; // headless / different page: nothing to wire
    }

    var dataset = ML.datasets.twoClusters({ seed: DATASET_SEED });
    var points = dataset.points;
    var originalPoints = points.map(function (p) { return { x: p.x, y: p.y, label: p.label }; });
    var extent = dataset.extent;

    var state = normalizeState(null);
    var hover = null;       // { index, point, dist } — the dot being read/highlighted
    var lineHover = false;  // true while the pointer rests on the decision line
    var dragState = null;   // the in-flight drag, if any
    var selectedHandle = null; // last grabbed handle, kept for arrow-key nudges
    var addClass = 0;       // 0 => class A, 1 => class B
    var renderQueued = false;

    var MAX = 2; // slider range is [-2, 2]

    function announce(text) {
      if (typeof Interact !== "undefined" && Interact.announce) Interact.announce(text);
    }

    // Read the theme colours at draw time so a dark/light switch is honoured.
    function palette() {
      var style = null;
      try {
        if (typeof getComputedStyle === "function") style = getComputedStyle(document.documentElement);
      } catch (e) { /* fall through */ }
      function v(name, fallback) {
        var val = style ? style.getPropertyValue(name) : "";
        return (val && val.trim()) ? val.trim() : fallback;
      }
      return {
        classA: v("--class-a", "#1f5fa8"),
        classB: v("--class-b", "#a8341f"),
        ink: v("--ink", "#14181c"),
        line: v("--line", "#dcd8cf"),
        accent: v("--accent", "#0f6f66"),
        accent2: v("--accent-2", "#a8541b"),
        surface: v("--surface", "#ffffff"),
      };
    }

    function squareTransform(s) {
      var lo = extent[0], hi = extent[1];
      var span = (hi - lo) || 1;
      var size = Math.min(s.w, s.h);
      var ox = (s.w - size) / 2;
      var oy = (s.h - size) / 2;
      var scale = size / span;
      return {
        X: function (x) { return ox + (x - lo) * scale; },
        Y: function (y) { return oy + (hi - y) * scale; },
      };
    }

    function dataPerPx() {
      var rect = canvas.getBoundingClientRect();
      var size = Math.min(rect.width, rect.height);
      if (size <= 0) return 1;
      return (extent[1] - extent[0]) / size;
    }

    function activePoint() {
      if (dragState && dragState.type === "point" && points[dragState.index]) return points[dragState.index];
      if (hover && hover.point) return hover.point;
      return null;
    }

    function currentPoint() {
      return activePoint() || probe(points);
    }

    function renderActivation() {
      var s = ML.plot.stage(actCanvas);
      if (s.empty) return;
      var ctx = s.ctx;
      ML.plot.clear(ctx);
      var pal = palette();
      var w = s.w, h = s.h;
      var range = ACT_RANGE[state.act] || ACT_RANGE.sigmoid;
      var zMin = range.zMin, zMax = range.zMax, yMin = range.yMin, yMax = range.yMax;
      var padL = 30, padR = 8, padT = 8, padB = 20;
      var pw = w - padL - padR;
      var ph = h - padT - padB;
      if (pw <= 0 || ph <= 0) return;
      var X = function (z) { return padL + (z - zMin) / (zMax - zMin) * pw; };
      var Y = function (y) { return padT + ph - (y - yMin) / (yMax - yMin) * ph; };

      // frame and zero lines
      ctx.strokeStyle = pal.line;
      ctx.lineWidth = 1;
      ctx.strokeRect(padL, padT, pw, ph);
      var x0 = X(0);
      ctx.beginPath(); ctx.moveTo(x0, padT); ctx.lineTo(x0, padT + ph); ctx.stroke();
      if (yMin < 0 && yMax > 0) {
        var y0 = Y(0);
        ctx.beginPath(); ctx.moveTo(padL, y0); ctx.lineTo(padL + pw, y0); ctx.stroke();
      }

      // zero labels
      ctx.font = "11px -apple-system, system-ui, 'Segoe UI', sans-serif";
      ctx.fillStyle = pal.ink;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("0", x0, padT + ph + 4);
      if (yMin < 0 && yMax > 0) {
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText("0", padL - 5, Y(0));
      }

      // the activation curve
      var fn = ML.act[state.act];
      ctx.beginPath();
      var N = 160;
      for (var i = 0; i <= N; i++) {
        var z = zMin + (zMax - zMin) * i / N;
        var a = fn(z);
        var av = Math.max(yMin, Math.min(yMax, a));
        var px = X(z), py = Y(av);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = pal.accent;
      ctx.lineWidth = 2;
      ctx.stroke();

      // mark the current z of the probe/hovered point
      var zc = zOf(state, currentPoint().x, currentPoint().y);
      var zcClamped = Math.max(zMin, Math.min(zMax, zc));
      var ac = Math.max(yMin, Math.min(yMax, fn(zcClamped)));
      var cx = X(zcClamped), cy = Y(ac);
      ctx.strokeStyle = pal.accent2;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(cx, padT); ctx.lineTo(cx, padT + ph); ctx.stroke();
      ctx.setLineDash([]);
      ctx.beginPath(); ctx.arc(cx, cy, 3.5, 0, Math.PI * 2); ctx.fillStyle = pal.accent2; ctx.fill();
    }

    function updateReadout() {
      var pt = currentPoint();
      var z = zOf(state, pt.x, pt.y);
      var a = aOf(state, pt.x, pt.y);
      var p = predictOf(state, pt.x, pt.y);
      readout.textContent =
        equation(state) + " = " + ML.fmt(z, 2) + "\n" +
        "a = " + ML.fmt(a, 3) + "\n" +
        "prediction = " + p;
      if (sourceLabel) {
        sourceLabel.textContent = activePoint()
          ? "Reading the hovered point at (" + ML.fmt(pt.x, 2) + ", " + ML.fmt(pt.y, 2) + ")."
          : "Reading the class-1 centroid as the probe point.";
      }
      if (actName) actName.textContent = ACT_DISPLAY[state.act];
    }

    function drawHandle(ctx, pal, x, y, r) {
      ctx.beginPath();
      ctx.arc(x, y, r, 0, Math.PI * 2);
      ctx.fillStyle = pal.surface;
      ctx.fill();
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = pal.accent;
      ctx.stroke();
    }

    function render() {
      var pal = palette();
      var s = ML.plot.stage(canvas);
      if (!s.empty) {
        ML.plot.clear(s.ctx);
        var fn = function (x, y) { return predictOf(state, x, y); };
        if (showBoundary.checked) {
          s.boundary(fn, { extent: extent, resolution: 110, colorA: pal.classB, colorB: pal.classA, alpha: 0.16 });
        }
        s.scatter(points, { extent: extent, colorA: pal.classA, colorB: pal.classB, radius: 4 });
        s.axes({ extent: extent, xLabel: "x₁", yLabel: "x₂" });

        // A crisp, grabbable decision line with three handles. The midpoint
        // translates; either end rotates (hit-tested from the line itself, not
        // from these dots). The dots stay visible at rest so the line reads as
        // something you can grab.
        if (showBoundary.checked) {
          var T = squareTransform(s);
          var anchors = lineAnchors(state, extent);
          if (anchors.length === 2) {
            s.ctx.beginPath();
            s.ctx.moveTo(T.X(anchors[0].x), T.Y(anchors[0].y));
            s.ctx.lineTo(T.X(anchors[1].x), T.Y(anchors[1].y));
            s.ctx.strokeStyle = pal.accent2;
            s.ctx.lineWidth = 2.5;
            s.ctx.lineCap = "round";
            s.ctx.stroke();
            // Three always-visible grab dots (midpoint + two interior points):
            // ~5px diameter in --surface with a 1.5px --accent ring, slightly
            // enlarged while the pointer rests on the line.
            var handleR = lineHover ? 3.5 : 2.5;
            var handleTs = [0.3, 0.5, 0.7];
            for (var hi = 0; hi < handleTs.length; hi++) {
              var hx = anchors[0].x + (anchors[1].x - anchors[0].x) * handleTs[hi];
              var hy = anchors[0].y + (anchors[1].y - anchors[0].y) * handleTs[hi];
              drawHandle(s.ctx, pal, T.X(hx), T.Y(hy), handleR);
            }
          }
        }

        var ap = activePoint();
        if (ap) {
          var Ta = squareTransform(s);
          var pxx = Ta.X(ap.x);
          var pyy = Ta.Y(ap.y);
          s.ctx.beginPath();
          s.ctx.arc(pxx, pyy, 8, 0, Math.PI * 2);
          s.ctx.strokeStyle = pal.ink;
          s.ctx.lineWidth = 2;
          s.ctx.stroke();
          s.ctx.beginPath();
          s.ctx.arc(pxx, pyy, 2.5, 0, Math.PI * 2);
          s.ctx.fillStyle = pal.ink;
          s.ctx.fill();
        }
      }
      renderActivation();
      updateReadout();
    }

    function requestRender() {
      if (renderQueued) return;
      renderQueued = true;
      if (typeof requestAnimationFrame === "function") {
        requestAnimationFrame(function () { renderQueued = false; render(); });
      } else {
        renderQueued = false;
        render();
      }
    }

    function updateValueLabels() {
      if (w1Val) w1Val.textContent = ML.fmt(state.w1, 2);
      if (w2Val) w2Val.textContent = (state.w2 < 0 ? "−" : "") + ML.fmt(Math.abs(state.w2), 2);
      if (biasVal) biasVal.textContent = (state.b < 0 ? "−" : "") + ML.fmt(Math.abs(state.b), 2);
    }

    function syncFromControls() {
      state.w1 = parseFloat(w1.value);
      state.w2 = parseFloat(w2.value);
      state.b = parseFloat(bias.value);
      state.act = actSelect.value;
      updateValueLabels();
    }

    /** Push state into the sliders (clamped + quantised to the 0.01 step). */
    function syncSliders() {
      state.w1 = Math.round(ML.clamp(state.w1, -MAX, MAX) * 100) / 100;
      state.w2 = Math.round(ML.clamp(state.w2, -MAX, MAX) * 100) / 100;
      state.b = Math.round(ML.clamp(state.b, -MAX, MAX) * 100) / 100;
      w1.value = String(state.w1);
      w2.value = String(state.w2);
      bias.value = String(state.b);
      updateValueLabels();
    }

    function setWeights(nw1, nw2, nb) {
      state.w1 = nw1; state.w2 = nw2; state.b = nb;
      syncSliders();
    }

    function setAddClass(cls) {
      addClass = cls === 1 ? 1 : 0;
      if (addABtn) {
        addABtn.setAttribute("aria-checked", String(addClass === 0));
        addABtn.classList.toggle("is-on", addClass === 0);
      }
      if (addBBtn) {
        addBBtn.setAttribute("aria-checked", String(addClass === 1));
        addBBtn.classList.toggle("is-on", addClass === 1);
      }
    }

    function addPoint(x, y) {
      var c = clampToExtent(x, y, extent);
      points.push({ x: c.x, y: c.y, label: addClass });
      announce("Point added to class " + (addClass === 1 ? "B" : "A") + ", now " + points.length + " points.");
      requestRender();
    }

    function removeLastPoint() {
      if (points.length > originalPoints.length) {
        points.pop();
        announce("Removed the most recently added point, now " + points.length + " points.");
        if (hover && hover.index >= points.length) hover = null;
        requestRender();
      }
    }

    /* ------------------------------------------------------------------ */
    /* Interact integration                                               */
    /* ------------------------------------------------------------------ */

    function toData(clientX, clientY) {
      var rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return { x: 0, y: 0 };
      return dataFromBox(extent, rect.width, rect.height, clientX - rect.left, clientY - rect.top);
    }

    function hitTest(x, y) {
      // The line wins over dots (you can always grab the boundary even where a
      // dot sits close to it). Points and the line only exist inside the plot
      // square; the letterboxed margin returns null (nothing to hit).
      var lo = extent[0], hi = extent[1];
      if (x < lo || x > hi || y < lo || y > hi) return null;

      if (showBoundary.checked) {
        var denom = Math.sqrt(state.w1 * state.w1 + state.w2 * state.w2);
        if (denom > 1e-9) {
          var dist = Math.abs(state.w1 * x + state.w2 * y + state.b) / denom;
          if (dist <= BOUNDARY_GRAB_PX * dataPerPx()) {
            return { type: "boundary", t: projectionT(state, x, y, extent) };
          }
        }
      }

      var near = nearestPoint(points, x, y, POINT_GRAB_PX * dataPerPx());
      if (near) return { type: "point", index: near.index };

      return { type: "add" };
    }

    function cursorFor(handle) {
      if (!handle) return "default";
      if (handle.type === "boundary") return "grab";
      if (handle.type === "point") return "pointer";
      return "crosshair"; // "add" => crosshair over empty space
    }

    function rotateTo(px, py) {
      var F = dragState.fixed;
      var dx = px - F.x, dy = py - F.y;
      var len = Math.sqrt(dx * dx + dy * dy);
      if (len < 1e-6) return;
      var ux = dx / len, uy = dy / len;
      var nw1 = uy * dragState.mag;
      var nw2 = -ux * dragState.mag;
      if (nw1 * dragState.nx + nw2 * dragState.ny < 0) { nw1 = -nw1; nw2 = -nw2; }
      setWeights(nw1, nw2, -(nw1 * F.x + nw2 * F.y));
    }

    function onStart(handle, pt) {
      if (!handle) return;
      if (handle.type === "boundary") {
        var anchors = lineAnchors(state, extent);
        var mag = Math.sqrt(state.w1 * state.w1 + state.w2 * state.w2) || 1;
        var mode = "translate";
        var fixed = null;
        if (anchors.length >= 2 && (handle.t < 0.25 || handle.t > 0.75)) {
          mode = "rotate";
          fixed = handle.t < 0.5 ? anchors[1] : anchors[0]; // grab an end → pivot on the far end
        }
        dragState = {
          type: "boundary",
          mode: mode,
          offset: zOf(state, pt.x, pt.y),
          fixed: fixed,
          nx: state.w1 / mag,
          ny: state.w2 / mag,
          mag: mag,
        };
        selectedHandle = { type: "boundary" };
        canvas.style.cursor = "grabbing";
      } else if (handle.type === "point") {
        dragState = { type: "point", index: handle.index };
        selectedHandle = { type: "point", index: handle.index };
        canvas.style.cursor = "grabbing";
      } else if (handle.type === "add") {
        addPoint(pt.x, pt.y);
      }
      requestRender();
    }

    function onMove(handle, pt, ev) {
      if (!dragState) return;
      if (dragState.type === "boundary") {
        var c = clampToExtent(pt.x, pt.y, extent);
        if (dragState.mode === "rotate") {
          rotateTo(c.x, c.y);
        } else {
          // Translate: keep the grabbed point's z fixed while the pointer moves,
          // so the line follows the pointer without a jump.
          setWeights(state.w1, state.w2, dragState.offset - (state.w1 * c.x + state.w2 * c.y));
        }
        requestRender();
      } else if (dragState.type === "point") {
        var idx = dragState.index;
        if (points[idx]) {
          var pc = clampToExtent(pt.x, pt.y, extent);
          points[idx].x = pc.x;
          points[idx].y = pc.y;
          requestRender();
        }
      }
    }

    function onEnd(handle, pt) {
      if (!dragState) return;
      var d = dragState;
      dragState = null;
      canvas.style.cursor = cursorFor(handle);
      if (d.type === "boundary") {
        announce((d.mode === "rotate" ? "Boundary rotated: " : "Boundary translated: ") +
          "w1 " + ML.fmt(state.w1, 2) + ", w2 " + ML.fmt(state.w2, 2) + ", bias " + ML.fmt(state.b, 2));
      } else if (d.type === "point") {
        var p = points[d.index];
        if (p) announce("Point moved to (" + ML.fmt(p.x, 2) + ", " + ML.fmt(p.y, 2) + ")");
      }
      requestRender();
    }

    function onNudge(handle, dx, dy, shift) {
      var h = handle;
      if (!h || (h.type !== "boundary" && h.type !== "point")) h = selectedHandle;
      if (!h) return;

      if (h.type === "boundary") {
        if (dx) {
          var angle = (shift ? FINE_ANGLE : COARSE_ANGLE) * (dx > 0 ? 1 : -1);
          var mag = Math.sqrt(state.w1 * state.w1 + state.w2 * state.w2) || 1;
          var ca = Math.cos(angle), sa = Math.sin(angle);
          var rw1 = state.w1 * ca - state.w2 * sa;
          var rw2 = state.w1 * sa + state.w2 * ca;
          var cur = Math.sqrt(rw1 * rw1 + rw2 * rw2) || 1;
          setWeights(rw1 * mag / cur, rw2 * mag / cur, state.b);
        }
        if (dy) {
          var step = shift ? FINE_TRANS : COARSE_TRANS;
          // Move the line `step` data-units in the pointer's y-direction:
          // b_new = b - w2·Δy.
          setWeights(state.w1, state.w2, state.b - state.w2 * (dy > 0 ? step : -step));
        }
        syncSliders();
        announce("Boundary adjusted: w1 " + ML.fmt(state.w1, 2) + ", w2 " + ML.fmt(state.w2, 2) + ", bias " + ML.fmt(state.b, 2));
        requestRender();
      } else if (h.type === "point") {
        var idx = h.index;
        if (points[idx]) {
          var ps = shift ? FINE_POINT : COARSE_POINT;
          var sx = dx ? (dx > 0 ? ps : -ps) : 0;
          var sy = dy ? (dy > 0 ? ps : -ps) : 0;
          var nc = clampToExtent(points[idx].x + sx, points[idx].y + sy, extent);
          points[idx].x = nc.x;
          points[idx].y = nc.y;
          hover = { index: idx, point: points[idx], dist: 0 };
          announce("Point moved to (" + ML.fmt(nc.x, 2) + ", " + ML.fmt(nc.y, 2) + ")");
          requestRender();
        }
      }
    }

    if (typeof Interact !== "undefined" && Interact.enableDrag) {
      Interact.enableDrag(canvas, {
        hitTest: hitTest,
        onStart: onStart,
        onMove: onMove,
        onEnd: onEnd,
        toData: toData,
        cursor: cursorFor,
        keyboard: { onNudge: onNudge },
      });
      if (Interact.redraw) Interact.redraw(function () { render(); });
    }

    /* ------------------------------------------------------------------ */
    /* Existing controls                                                  */
    /* ------------------------------------------------------------------ */

    w1.addEventListener("input", function () { syncFromControls(); requestRender(); });
    w2.addEventListener("input", function () { syncFromControls(); requestRender(); });
    bias.addEventListener("input", function () { syncFromControls(); requestRender(); });
    actSelect.addEventListener("change", function () { syncFromControls(); requestRender(); });
    showBoundary.addEventListener("change", function () { requestRender(); });

    if (addABtn) addABtn.addEventListener("click", function () { setAddClass(0); });
    if (addBBtn) addBBtn.addEventListener("click", function () { setAddClass(1); });
    if (removeBtn) removeBtn.addEventListener("click", removeLastPoint);

    resetBtn.addEventListener("click", function () {
      state = normalizeState(null);
      w1.value = String(DEFAULTS.w1);
      w2.value = String(DEFAULTS.w2);
      bias.value = String(DEFAULTS.b);
      actSelect.value = DEFAULTS.act;
      showBoundary.checked = DEFAULTS.showBoundary;
      points = originalPoints.map(function (p) { return { x: p.x, y: p.y, label: p.label }; });
      hover = null;
      lineHover = false;
      dragState = null;
      selectedHandle = null;
      setAddClass(0);
      syncFromControls();
      announce("Reset weights and restored the original dataset.");
      render();
    });

    canvas.addEventListener("mousemove", function (ev) {
      if (dragState) return; // a drag is in progress: Interact owns the pointer
      var rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      var d = dataFromBox(extent, rect.width, rect.height, ev.clientX - rect.left, ev.clientY - rect.top);
      var handle = hitTest(d.x, d.y);
      canvas.style.cursor = cursorFor(handle);
      var nextHover = (handle && handle.type === "point") ? { index: handle.index, point: points[handle.index], dist: 0 } : null;
      var nextLineHover = !!(handle && handle.type === "boundary");
      if ((nextHover ? nextHover.index : null) !== (hover ? hover.index : null) || nextLineHover !== lineHover) {
        hover = nextHover;
        lineHover = nextLineHover;
        requestRender();
      }
    });
    canvas.addEventListener("mouseleave", function () {
      canvas.style.cursor = "default";
      if (hover || lineHover) { hover = null; lineHover = false; requestRender(); }
    });

    var notesDetails = document.querySelector(".bench-notes");
    if (notesDetails) {
      notesDetails.addEventListener("toggle", function () { requestRender(); });
    }

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(requestRender, 120);
    });

    // initial draw
    setAddClass(0);
    syncFromControls();
    render();
  }

  var Sim = {
    DEFAULTS: DEFAULTS,
    ACTIVATIONS: ACTIVATIONS,
    DATASET_SEED: DATASET_SEED,
    HOVER_RADIUS: HOVER_RADIUS,
    BOUNDARY_GRAB_PX: BOUNDARY_GRAB_PX,
    POINT_GRAB_PX: POINT_GRAB_PX,
    normalizeState: normalizeState,
    zOf: zOf,
    actOf: actOf,
    aOf: aOf,
    predictOf: predictOf,
    predict: predict,
    centroid: centroid,
    probe: probe,
    equation: equation,
    nearestPoint: nearestPoint,
    dataFromBox: dataFromBox,
    clampToExtent: clampToExtent,
    lineAnchors: lineAnchors,
    projectionT: projectionT,
    weightsFromAnchors: weightsFromAnchors,
    init: init,
  };

  if (typeof window !== "undefined") {
    window.SimNode = Sim;
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", Sim.init);
    } else {
      Sim.init();
    }
  }
  if (typeof module !== "undefined" && module.exports) module.exports = Sim;
})(typeof ML !== "undefined" ? ML : require("./mlkit.js"));
