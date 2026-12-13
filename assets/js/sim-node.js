/**
 * sim-node.js — Simulation 1 of 4: the computational node.
 *
 * Classic script (no ES modules, no dependencies). Load it AFTER mlkit.js:
 *   <script src="assets/js/mlkit.js"></script>
 *   <script src="assets/js/sim-node.js"></script>
 *
 * It exposes a single global `window.SimNode` whose pure functions (z, a,
 * prediction, centroid, nearest point, equation) run with no DOM present, so a
 * Node self-test can `require()` the same file. All randomness comes from
 * ML.datasets.twoClusters({ seed: 7 }) — there is no Math.random() anywhere.
 *
 * DOM wiring lives only inside `init()`, which is called on DOMContentLoaded and
 * no-ops if the expected elements are absent.
 */
(function (ML) {
  "use strict";

  var ACTIVATIONS = { Sigmoid: "sigmoid", ReLU: "relu", Tanh: "tanh", Step: "step" };
  var ACT_DISPLAY = { sigmoid: "sigmoid", relu: "ReLU", tanh: "tanh", step: "step" };

  var DEFAULTS = { w1: 0.80, w2: -0.60, b: 0.00, act: "sigmoid", showBoundary: true };
  var DATASET_SEED = 7;
  var HOVER_RADIUS = 0.45;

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

    if (!canvas || !actCanvas || !readout || !w1 || !w2 || !bias || !actSelect || !showBoundary || !resetBtn) {
      return; // headless / different page: nothing to wire
    }

    var dataset = ML.datasets.twoClusters({ seed: DATASET_SEED });
    var points = dataset.points;
    var extent = dataset.extent;
    var probePoint = probe(points);

    var state = normalizeState(null);
    var hover = null; // { index, point, dist } | null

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

    function currentPoint() {
      return hover ? hover.point : probePoint;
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
        sourceLabel.textContent = hover
          ? "Reading the hovered point at (" + ML.fmt(pt.x, 2) + ", " + ML.fmt(pt.y, 2) + ")."
          : "Reading the class-1 centroid as the probe point.";
      }
      if (actName) actName.textContent = ACT_DISPLAY[state.act];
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
        if (hover) {
          var T = squareTransform(s);
          var px = T.X(hover.point.x);
          var py = T.Y(hover.point.y);
          s.ctx.beginPath();
          s.ctx.arc(px, py, 8, 0, Math.PI * 2);
          s.ctx.strokeStyle = pal.ink;
          s.ctx.lineWidth = 2;
          s.ctx.stroke();
          s.ctx.beginPath();
          s.ctx.arc(px, py, 2.5, 0, Math.PI * 2);
          s.ctx.fillStyle = pal.ink;
          s.ctx.fill();
        }
      }
      renderActivation();
      updateReadout();
    }

    function syncFromControls() {
      state.w1 = parseFloat(w1.value);
      state.w2 = parseFloat(w2.value);
      state.b = parseFloat(bias.value);
      state.act = actSelect.value;
      if (w1Val) w1Val.textContent = ML.fmt(state.w1, 2);
      if (w2Val) w2Val.textContent = (state.w2 < 0 ? "−" : "") + ML.fmt(Math.abs(state.w2), 2);
      if (biasVal) biasVal.textContent = (state.b < 0 ? "−" : "") + ML.fmt(Math.abs(state.b), 2);
    }

    w1.addEventListener("input", function () { syncFromControls(); render(); });
    w2.addEventListener("input", function () { syncFromControls(); render(); });
    bias.addEventListener("input", function () { syncFromControls(); render(); });
    actSelect.addEventListener("change", function () { syncFromControls(); render(); });
    showBoundary.addEventListener("change", render);

    resetBtn.addEventListener("click", function () {
      state = normalizeState(null);
      w1.value = String(DEFAULTS.w1);
      w2.value = String(DEFAULTS.w2);
      bias.value = String(DEFAULTS.b);
      actSelect.value = DEFAULTS.act;
      showBoundary.checked = DEFAULTS.showBoundary;
      syncFromControls();
      render();
    });

    canvas.addEventListener("mousemove", function (ev) {
      var rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;
      var d = dataFromBox(extent, rect.width, rect.height, ev.clientX - rect.left, ev.clientY - rect.top);
      var near = nearestPoint(points, d.x, d.y, HOVER_RADIUS);
      var nextIndex = near ? near.index : null;
      if (nextIndex !== (hover ? hover.index : null)) {
        hover = near;
        render();
      }
    });
    canvas.addEventListener("mouseleave", function () {
      if (hover) { hover = null; render(); }
    });

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(render, 120);
    });

    // initial draw
    syncFromControls();
    render();
  }

  var Sim = {
    DEFAULTS: DEFAULTS,
    ACTIVATIONS: ACTIVATIONS,
    DATASET_SEED: DATASET_SEED,
    HOVER_RADIUS: HOVER_RADIUS,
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
