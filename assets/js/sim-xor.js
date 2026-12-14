/**
 * sim-xor.js — Simulation 3 of 4: "The falsification".
 *
 * Classic script, no modules, no dependencies, no Math.random(). It is an IIFE
 * that exposes a single namespace `window.SimXor`. All of the maths lives in
 * pure functions that never touch the DOM; the only DOM code is inside init(),
 * which is bound to DOMContentLoaded and no-ops when the elements are missing.
 *
 * The one scientific fact this page exists to teach: a single sigmoid node can
 * draw exactly one straight line, so on XOR it must plateau at chance — no
 * amount of training fixes a representational limit. Adding a hidden layer
 * changes the model class, and the same training then succeeds.
 */

"use strict";

(function () {
  // Resolve the shared ML kit: a browser global, or a Node require for the
  // headless self-test.
  var ML = null;
  if (typeof window !== "undefined" && window.ML) {
    ML = window.ML;
  } else if (typeof require === "function") {
    ML = require("./mlkit.js");
  }

  var CONFIG = {
    datasetSeed: 11,
    n: 320,
    noise: 0.18,
    extent: [-1.6, 1.6],

    singleSeed: 11,
    hiddenBaseSeed: 11,
    lrSingle: 0.20, // perceptron: plateaus at exactly the class prior (50%)
    lrHidden: 0.05, // MLP: safe below the "always output 0.5" saddle at lr >= 0.1
    singleAct: "sigmoid",
    hiddenAct: "tanh",
    outAct: "sigmoid",

    hiddenNodesDefault: 4,
    hiddenNodesMin: 1,
    hiddenNodesMax: 8,

    // The page auto-stops the hidden model at 0.99 for a clean "success" look;
    // the *requirement* threshold is 0.95 and is used by the self-test.
    threshold: 0.95,
    convergedAcc: 0.99,
    maxEpochsSingle: 3000, // matches the "train for 3000 epochs" note
    maxEpochsHidden: 1500,

    // Epochs per animation frame, chosen so the demo converges in a couple of
    // seconds on a laptop without ever exposing a raw epoch slider.
    epochsPerFrameSingle: 24,
    epochsPerFrameHidden: 4,

    // Hand-drag: how close (in CSS px) the pointer must be to grab the line,
    // and the base keyboard-nudge step. interact.js passes dx/dy already scaled
    // (±1 coarse, ±0.1 fine with Shift), so this is the coarse step.
    grabPx: 14,
    nudge: { translate: 0.08, rotate: Math.PI / 90 },
  };

  /** A fixed, deterministic model seed derived from the base seed + width. */
  function hiddenSeed(hiddenNodes) {
    return CONFIG.hiddenBaseSeed * 1000 + hiddenNodes;
  }

  function makeDataset() {
    return ML.datasets.xor({ seed: CONFIG.datasetSeed, n: CONFIG.n, noise: CONFIG.noise });
  }

  /**
   * kind: "single" | "mlp". For "mlp", opts.hiddenNodes and opts.seed are
   * honoured, defaulting to the page defaults (width 4, derived seed).
   */
  function makeModel(kind, opts) {
    opts = opts || {};
    if (kind === "single") {
      return ML.Perceptron({ nIn: 2, act: CONFIG.singleAct, seed: opts.seed != null ? opts.seed : CONFIG.singleSeed });
    }
    var h = opts.hiddenNodes != null ? opts.hiddenNodes : CONFIG.hiddenNodesDefault;
    var seed = opts.seed != null ? opts.seed : hiddenSeed(h);
    return ML.MLP({ sizes: [2, h, 1], act: CONFIG.hiddenAct, outAct: CONFIG.outAct, seed: seed });
  }

  /**
   * Two anchor points on the boundary line w1*x + w2*y + b = 0, clipped to the
   * visible square `extent` and ordered so that anchorsToWeights(...) returns a
   * normal with the SAME direction as (w1, w2) — i.e. the class-1 side is
   * preserved. Pure and DOM-free, so the self-test can exercise it.
   */
  function boundaryAnchors(w1, w2, b, extent) {
    var lo = extent[0];
    var hi = extent[1];
    var eps = 1e-9;
    var pts = [];
    function add(x, y) {
      if (!isFinite(x) || !isFinite(y)) return;
      if (x < lo - 1e-6 || x > hi + 1e-6 || y < lo - 1e-6 || y > hi + 1e-6) return;
      var px = Math.min(hi, Math.max(lo, x));
      var py = Math.min(hi, Math.max(lo, y));
      for (var i = 0; i < pts.length; i++) {
        if (Math.abs(pts[i].x - px) < 1e-6 && Math.abs(pts[i].y - py) < 1e-6) return;
      }
      pts.push({ x: px, y: py });
    }
    // Intersect the infinite line with the four edges of the square.
    if (Math.abs(w1) > eps) {
      add(-(w2 * lo + b) / w1, lo);
      add(-(w2 * hi + b) / w1, hi);
    }
    if (Math.abs(w2) > eps) {
      add(lo, -(w1 * lo + b) / w2);
      add(hi, -(w1 * hi + b) / w2);
    }
    var a, c;
    if (pts.length >= 2) {
      var best = [pts[0], pts[1]];
      var bestD = -1;
      for (var i = 0; i < pts.length; i++) {
        for (var j = i + 1; j < pts.length; j++) {
          var d = (pts[i].x - pts[j].x) * (pts[i].x - pts[j].x) +
                  (pts[i].y - pts[j].y) * (pts[i].y - pts[j].y);
          if (d > bestD) { bestD = d; best = [pts[i], pts[j]]; }
        }
      }
      a = best[0];
      c = best[1];
    } else {
      // Degenerate fallback (a line that never crosses the visible square).
      a = { x: lo, y: 0 };
      c = { x: hi, y: 0 };
    }
    // anchorsToWeights uses the normal (-(by-ay), (bx-ax)); order the two ends
    // so that normal agrees with the model's (w1, w2) direction.
    var nx = -(c.y - a.y);
    var ny = (c.x - a.x);
    if (nx * w1 + ny * w2 < 0) {
      var t = a; a = c; c = t;
    }
    return { ax: a.x, ay: a.y, bx: c.x, by: c.y };
  }

  /**
   * The unique unit-normal weights/bias of the line through two points. A unit
   * normal keeps the BCE loss meaningful (and in the page's 0.69–0.75 band)
   * while leaving the decision boundary — and therefore the accuracy — exactly
   * where the pointer put it.
   */
  function anchorsToWeights(ax, ay, bx, by) {
    var w1 = -(by - ay);
    var w2 = (bx - ax);
    var b = -(w1 * ax + w2 * ay);
    var len = Math.sqrt(w1 * w1 + w2 * w2);
    if (len < 1e-9) return { w1: 0, w2: 0, b: 0 };
    return { w1: w1 / len, w2: w2 / len, b: b / len };
  }

  /** Train a fixed number of epochs; returns { epochs, loss, accuracy }. */
  function trainEpochs(model, points, lr, epochs) {
    var loss = 0;
    var acc = 0;
    for (var e = 0; e < epochs; e++) {
      var r = model.trainEpoch(points, lr);
      loss = r.loss;
      acc = r.acc;
    }
    return { epochs: epochs, loss: loss, accuracy: acc };
  }

  /** Per-epoch loss series, for the determinism check. */
  function lossSequence(model, points, lr, epochs) {
    var out = new Array(epochs);
    for (var e = 0; e < epochs; e++) {
      out[e] = model.trainEpoch(points, lr).loss;
    }
    return out;
  }

  /**
   * Train until accuracy reaches `target` (or maxEpochs), timing the run.
   * Returns { epochs, accuracy, loss, reached, ms }.
   */
  function trainToAccuracy(model, points, lr, target, maxEpochs) {
    var t0 = Date.now();
    var epochs = 0;
    var loss = 0;
    var acc = 0;
    var reached = false;
    for (var e = 0; e < maxEpochs; e++) {
      var r = model.trainEpoch(points, lr);
      epochs = e + 1;
      loss = r.loss;
      acc = r.acc;
      if (acc >= target) {
        reached = true;
        break;
      }
    }
    return { epochs: epochs, accuracy: acc, loss: loss, reached: reached, ms: Date.now() - t0 };
  }

  var Sim = {
    CONFIG: CONFIG,
    hiddenSeed: hiddenSeed,
    makeDataset: makeDataset,
    makeModel: makeModel,
    boundaryAnchors: boundaryAnchors,
    anchorsToWeights: anchorsToWeights,
    trainEpochs: trainEpochs,
    lossSequence: lossSequence,
    trainToAccuracy: trainToAccuracy,
    init: init,
  };

  /* ---------------------------------------------------------------------- */
  /* Rendering (browser only; called exclusively from init)                 */
  /* ---------------------------------------------------------------------- */

  function readColor(name, fallback) {
    if (typeof getComputedStyle !== "function") return fallback;
    try {
      var v = getComputedStyle(document.documentElement).getPropertyValue(name);
      if (v && v.trim()) return v.trim();
    } catch (e) {
      /* headless */
    }
    return fallback;
  }

  function reducedMotion() {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    try {
      return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    } catch (e) {
      return false;
    }
  }

  /** Draw points in data space, matching the squareTransform used by mlkit. */
  function drawPoints(s, points, extent, classA, classB) {
    if (!s || s.empty || !s.ctx) return;
    var lo = extent[0];
    var hi = extent[1];
    var span = hi - lo || 1;
    var size = Math.min(s.w, s.h);
    var ox = (s.w - size) / 2;
    var oy = (s.h - size) / 2;
    var scale = size / span;
    var ctx = s.ctx;
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      ctx.fillStyle = p.label === 1 ? classB : classA;
      ctx.beginPath();
      ctx.arc(ox + (p.x - lo) * scale, oy + (hi - p.y) * scale, 2.4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawModel(canvas, model, points, extent) {
    var s = ML.plot.stage(canvas);
    if (s.empty) return 0;
    var classA = readColor("--class-a", "#1f5fa8");
    var classB = readColor("--class-b", "#a8341f");
    s.clear();
    ML.plot.boundary(
      s,
      function (x, y) { return model.predict([x, y]); },
      { extent: extent, color: classB, colorB: classA, alpha: 0.13, line: true, resolution: 100 }
    );
    ML.plot.axes(s, { extent: extent, xLabel: "x\u2081", yLabel: "x\u2082" });
    drawPoints(s, points, extent, classA, classB);
    // CSS pixels per data-space unit — used to size the grab radius.
    return Math.min(s.w, s.h) / (extent[1] - extent[0] || 1);
  }

  var els = {};
  var state = {
    dataset: null,
    points: null,
    singleModel: null, // { model, epochs, loss, acc }
    hiddenModel: null,
    active: "single",
    training: false,
    rafId: null,
    // The hand-dragged boundary is two anchor points in data space.
    hand: { ax: -1.6, ay: 0, bx: 1.6, by: 0 },
    bestByHand: 0, // highest accuracy reached while dragging this session
    singleScale: 0, // CSS px per data unit, from the last single-canvas draw
    dragHandle: null,
    dragLast: null,
  };

  function currentHiddenNodes() {
    return els.hiddenRange ? parseInt(els.hiddenRange.value, 10) : CONFIG.hiddenNodesDefault;
  }

  function rebuildSingle() {
    state.singleModel.model = makeModel("single");
    // The random init's boundary lies off-canvas (all predictions are 1), which
    // would leave nothing to grab. Start on a visible, honest line instead: a
    // horizontal line through the middle has accuracy 50% — the same chance
    // value the random init reports — so "best by hand" still begins at chance.
    state.singleModel.model.w = [0, 1];
    state.singleModel.model.b = 0;
    state.singleModel.epochs = 0;
    state.singleModel.loss = state.singleModel.model.lossOn(state.points);
    state.singleModel.acc = state.singleModel.model.accuracy(state.points);
    state.bestByHand = state.singleModel.acc;
    syncHandFromModel();
  }

  function rebuildHidden(h) {
    state.hiddenModel.model = makeModel("mlp", { hiddenNodes: h });
    state.hiddenModel.epochs = 0;
    state.hiddenModel.loss = state.hiddenModel.model.lossOn(state.points);
    state.hiddenModel.acc = state.hiddenModel.model.accuracy(state.points);
  }

  /** Put the hand anchors on the single model's current boundary. */
  function syncHandFromModel() {
    var m = state.singleModel.model;
    var a = boundaryAnchors(m.w[0], m.w[1], m.b, CONFIG.extent);
    state.hand.ax = a.ax;
    state.hand.ay = a.ay;
    state.hand.bx = a.bx;
    state.hand.by = a.by;
  }

  /**
   * Recompute the single node's w1, w2, b from the hand anchors, then read the
   * REAL loss/accuracy from the model — never a fabricated number.
   */
  function applyHandLine() {
    var v = anchorsToWeights(state.hand.ax, state.hand.ay, state.hand.bx, state.hand.by);
    var m = state.singleModel.model;
    m.w = [v.w1, v.w2];
    m.b = v.b;
    state.singleModel.loss = m.lossOn(state.points);
    state.singleModel.acc = m.accuracy(state.points);
    if (state.singleModel.acc > state.bestByHand) state.bestByHand = state.singleModel.acc;
    updateReadouts();
    redrawSingle();
  }

  function redrawSingle() {
    if (typeof window !== "undefined" && window.Interact && typeof window.Interact.redraw === "function") {
      window.Interact.redraw(drawSingle);
    } else {
      drawSingle();
    }
  }

  function readoutText(ms, bestByHand) {
    var out = "loss      " + ML.fmt(ms.loss, 4) + "\n" +
              "accuracy  " + ML.fmt(ms.acc, 4) + "\n";
    if (bestByHand != null) out += "best by hand " + ML.fmt(bestByHand, 4) + "\n";
    out += "epoch     " + ms.epochs;
    return out;
  }

  function updateReadouts() {
    if (els.readoutSingle) els.readoutSingle.textContent = readoutText(state.singleModel, state.bestByHand);
    if (els.readoutHidden) els.readoutHidden.textContent = readoutText(state.hiddenModel, null);
  }

  function updateActiveTag() {
    if (els.tagSingle) els.tagSingle.style.visibility = state.active === "single" ? "visible" : "hidden";
    if (els.tagHidden) els.tagHidden.style.visibility = state.active === "mlp" ? "visible" : "hidden";
  }

  function drawSingle() {
    state.singleScale = drawModel(els.singleCanvas, state.singleModel.model, state.points, CONFIG.extent);
  }

  function drawHidden() {
    drawModel(els.hiddenCanvas, state.hiddenModel.model, state.points, CONFIG.extent);
  }

  function drawActive() {
    if (state.active === "single") drawSingle();
    else drawHidden();
  }

  function drawAll() {
    drawSingle();
    drawHidden();
  }

  /** Run one batch of epochs for the active model. Returns true when done. */
  function stepBatch() {
    var ms, lr, perFrame, maxEpochs, converge;
    if (state.active === "single") {
      ms = state.singleModel;
      lr = CONFIG.lrSingle;
      perFrame = CONFIG.epochsPerFrameSingle;
      maxEpochs = CONFIG.maxEpochsSingle;
      converge = null; // the single node never reaches 0.95; it runs to its cap
    } else {
      ms = state.hiddenModel;
      lr = CONFIG.lrHidden;
      perFrame = CONFIG.epochsPerFrameHidden;
      maxEpochs = CONFIG.maxEpochsHidden;
      converge = CONFIG.convergedAcc;
    }

    var stop = false;
    for (var i = 0; i < perFrame; i++) {
      if (ms.epochs >= maxEpochs) { stop = true; break; }
      var r = ms.model.trainEpoch(state.points, lr);
      ms.epochs++;
      ms.loss = r.loss;
      ms.acc = r.acc;
      if (converge != null && r.acc >= converge) { stop = true; break; }
    }

    // Keep the draggable anchors glued to the boundary the training just moved.
    if (state.active === "single") syncHandFromModel();

    updateReadouts();
    drawActive();
    return stop;
  }

  function trainFrame() {
    if (stepBatch()) { stopTraining(); return; }
    state.rafId = requestAnimationFrame(trainFrame);
  }

  function stopTraining() {
    state.training = false;
    if (state.rafId) cancelAnimationFrame(state.rafId);
    state.rafId = null;
    if (els.trainButton) {
      els.trainButton.textContent = "Train";
      els.trainButton.setAttribute("aria-pressed", "false");
    }
  }

  function startTraining() {
    if (state.training) return;
    state.training = true;
    if (els.trainButton) {
      els.trainButton.textContent = "Stop";
      els.trainButton.setAttribute("aria-pressed", "true");
    }
    state.rafId = requestAnimationFrame(trainFrame);
  }

  function reset() {
    stopTraining();
    rebuildSingle();
    rebuildHidden(currentHiddenNodes());
    updateReadouts();
    drawAll();
  }

  /* ---------------------------------------------------------------------- */
  /* Hand-dragging the single node's boundary (browser only)                */
  /* ---------------------------------------------------------------------- */

  function currentScale() {
    return state.singleScale > 0 ? state.singleScale : 90; // 90 ≈ 300px / 3.2 units
  }

  /** Convert a pointer's client coords into data space (inverse of squareTransform). */
  function toData(clientX, clientY) {
    var rect = els.singleCanvas.getBoundingClientRect();
    var lo = CONFIG.extent[0];
    var hi = CONFIG.extent[1];
    var span = hi - lo || 1;
    var size = Math.min(rect.width, rect.height);
    var ox = (rect.width - size) / 2;
    var oy = (rect.height - size) / 2;
    var scale = size / span;
    return {
      x: lo + (clientX - rect.left - ox) / scale,
      y: hi - (clientY - rect.top - oy) / scale,
    };
  }

  /**
   * Return a handle ("mid", "a", "b") when the data-space point is within the
   * grab radius of the line, else null. Near the midpoint we translate; near
   * either end we rotate about the opposite end.
   */
  function hitTest(x, y) {
    if (!state.singleModel || !state.singleModel.model) return null;
    var m = state.singleModel.model;
    var w1 = m.w[0];
    var w2 = m.w[1];
    var b = m.b;
    var len = Math.sqrt(w1 * w1 + w2 * w2);
    if (len < 1e-9) return null;
    var dist = Math.abs(w1 * x + w2 * y + b) / len;
    if (dist > CONFIG.grabPx / currentScale()) return null;

    var dx = state.hand.bx - state.hand.ax;
    var dy = state.hand.by - state.hand.ay;
    var len2 = dx * dx + dy * dy;
    var t = len2 > 1e-12 ? ((x - state.hand.ax) * dx + (y - state.hand.ay) * dy) / len2 : 0.5;
    if (t < 0) t = 0; else if (t > 1) t = 1;
    if (t < 0.25) return "a";
    if (t > 0.75) return "b";
    return "mid";
  }

  function cursor(handle) {
    return handle ? "grab" : "default";
  }

  function onStart(handle, pt) {
    // Dragging redefines the single model by hand; pause a live single-node run.
    if (state.active === "single" && state.training) stopTraining();
    state.dragHandle = handle;
    state.dragLast = { x: pt.x, y: pt.y };
  }

  function onMove(handle, pt) {
    if (!state.dragLast) return;
    var dx = pt.x - state.dragLast.x;
    var dy = pt.y - state.dragLast.y;
    if (handle === "mid") {
      state.hand.ax += dx; state.hand.ay += dy;
      state.hand.bx += dx; state.hand.by += dy;
    } else if (handle === "a") {
      state.hand.ax = pt.x; state.hand.ay = pt.y;
    } else if (handle === "b") {
      state.hand.bx = pt.x; state.hand.by = pt.y;
    }
    state.dragLast = { x: pt.x, y: pt.y };
    applyHandLine();
  }

  function onEnd() {
    state.dragHandle = null;
    state.dragLast = null;
  }

  /** Arrow keys: left/right rotate about the midpoint, up/down translate along the normal. */
  function onNudge(handle, dx, dy, shift) {
    // interact.js has already scaled dx/dy (±1 coarse, ±0.1 fine with Shift),
    // so just multiply by the base step; `shift` is ignored here.
    if (dy !== 0) {
      var m = state.singleModel.model;
      var w1 = m.w[0];
      var w2 = m.w[1];
      var len = Math.sqrt(w1 * w1 + w2 * w2) || 1;
      var nx = w1 / len;
      var ny = w2 / len;
      var t = dy * CONFIG.nudge.translate;
      state.hand.ax += nx * t; state.hand.ay += ny * t;
      state.hand.bx += nx * t; state.hand.by += ny * t;
    }
    if (dx !== 0) {
      var mx = (state.hand.ax + state.hand.bx) / 2;
      var my = (state.hand.ay + state.hand.by) / 2;
      var ang = dx * CONFIG.nudge.rotate;
      var ca = Math.cos(ang);
      var sa = Math.sin(ang);
      function rot(px, py) {
        var rx = px - mx;
        var ry = py - my;
        return { x: mx + rx * ca - ry * sa, y: my + rx * sa + ry * ca };
      }
      var a2 = rot(state.hand.ax, state.hand.ay);
      var b2 = rot(state.hand.bx, state.hand.by);
      state.hand.ax = a2.x; state.hand.ay = a2.y;
      state.hand.bx = b2.x; state.hand.by = b2.y;
    }
    applyHandLine();
  }

  var resizeTimer = null;

  function init() {
    if (typeof document === "undefined") return;

    els.modelSelect = document.getElementById("xor-model");
    els.hiddenRange = document.getElementById("xor-hidden");
    els.hiddenValue = document.getElementById("xor-hidden-value");
    els.trainButton = document.getElementById("xor-train");
    els.resetButton = document.getElementById("xor-reset");
    els.singleCanvas = document.getElementById("xor-canvas-single");
    els.hiddenCanvas = document.getElementById("xor-canvas-hidden");
    els.readoutSingle = document.getElementById("xor-readout-single");
    els.readoutHidden = document.getElementById("xor-readout-hidden");
    els.tagSingle = document.getElementById("xor-tag-single");
    els.tagHidden = document.getElementById("xor-tag-hidden");

    if (!els.modelSelect || !els.hiddenRange || !els.trainButton || !els.resetButton ||
        !els.singleCanvas || !els.hiddenCanvas) {
      return;
    }

    state.dataset = makeDataset();
    state.points = state.dataset.points;
    state.singleModel = { model: makeModel("single"), epochs: 0, loss: 0, acc: 0 };
    state.hiddenModel = { model: makeModel("mlp", { hiddenNodes: CONFIG.hiddenNodesDefault }), epochs: 0, loss: 0, acc: 0 };
    state.active = "single";

    els.modelSelect.value = "single";
    els.hiddenRange.value = String(CONFIG.hiddenNodesDefault);
    if (els.hiddenValue) els.hiddenValue.textContent = String(CONFIG.hiddenNodesDefault);

    els.modelSelect.addEventListener("change", function () {
      stopTraining();
      state.active = els.modelSelect.value;
      updateActiveTag();
    });

    els.hiddenRange.addEventListener("input", function () {
      var v = parseInt(els.hiddenRange.value, 10);
      if (els.hiddenValue) els.hiddenValue.textContent = String(v);
      // The hidden width never affects the single node, so stop any live run
      // before swapping the model out from under a running animation frame.
      stopTraining();
      rebuildHidden(v);
      updateReadouts();
      drawHidden();
      if (window.Interact && typeof window.Interact.announce === "function") {
        window.Interact.announce("Hidden layer rebuilt with " + v + (v === 1 ? " node" : " nodes"));
      }
    });

    els.trainButton.addEventListener("click", function () {
      if (state.training) {
        stopTraining();
        return;
      }
      // Reduced motion: never auto-animate. Each press is one stepped batch.
      if (reducedMotion()) {
        stepBatch();
        return;
      }
      startTraining();
    });

    els.resetButton.addEventListener("click", reset);

    // Hand-dragging: make the single node's boundary physically manipulable.
    // interact.js owns pointer/touch/keyboard handling and converts everything
    // into data-space coordinates via our toData().
    if (window.Interact && typeof window.Interact.enableDrag === "function") {
      window.Interact.enableDrag(els.singleCanvas, {
        hitTest: hitTest,
        onStart: onStart,
        onMove: onMove,
        onEnd: onEnd,
        toData: toData,
        cursor: cursor,
        keyboard: { onNudge: onNudge },
      });
    }

    window.addEventListener("resize", function () {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(drawAll, 120);
    });

    rebuildSingle();
    rebuildHidden(CONFIG.hiddenNodesDefault);
    updateActiveTag();
    updateReadouts();
    drawAll();
  }

  if (typeof window !== "undefined") window.SimXor = Sim;
  if (typeof module !== "undefined" && module.exports) module.exports = Sim;

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", init);
    } else {
      init();
    }
  }
})();
