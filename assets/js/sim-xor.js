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
    if (s.empty) return;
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
  };

  function currentHiddenNodes() {
    return els.hiddenRange ? parseInt(els.hiddenRange.value, 10) : CONFIG.hiddenNodesDefault;
  }

  function rebuildSingle() {
    state.singleModel.model = makeModel("single");
    state.singleModel.epochs = 0;
    state.singleModel.loss = state.singleModel.model.lossOn(state.points);
    state.singleModel.acc = state.singleModel.model.accuracy(state.points);
  }

  function rebuildHidden(h) {
    state.hiddenModel.model = makeModel("mlp", { hiddenNodes: h });
    state.hiddenModel.epochs = 0;
    state.hiddenModel.loss = state.hiddenModel.model.lossOn(state.points);
    state.hiddenModel.acc = state.hiddenModel.model.accuracy(state.points);
  }

  function readoutText(ms) {
    return "loss      " + ML.fmt(ms.loss, 4) + "\n" +
           "accuracy  " + ML.fmt(ms.acc, 4) + "\n" +
           "epoch     " + ms.epochs;
  }

  function updateReadouts() {
    if (els.readoutSingle) els.readoutSingle.textContent = readoutText(state.singleModel);
    if (els.readoutHidden) els.readoutHidden.textContent = readoutText(state.hiddenModel);
  }

  function updateActiveTag() {
    if (els.tagSingle) els.tagSingle.style.visibility = state.active === "single" ? "visible" : "hidden";
    if (els.tagHidden) els.tagHidden.style.visibility = state.active === "mlp" ? "visible" : "hidden";
  }

  function drawSingle() {
    drawModel(els.singleCanvas, state.singleModel.model, state.points, CONFIG.extent);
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
