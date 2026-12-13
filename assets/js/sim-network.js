/**
 * sim-network.js — Simulation 4 of 4: "A network, and a control".
 *
 * Classic script, no modules, no dependencies, no Math.random(). Exposes a
 * single namespace `window.SimNetwork`. All of the numerics are pure functions
 * with no DOM access; the only DOM code is inside init(), bound to
 * DOMContentLoaded and a no-op when the elements are missing.
 *
 * The page shows the network as a graph of weighted edges, lets the presenter
 * step one example through it (every z and a is inspectable), and introduces
 * the held-out test set as the control against overfitting.
 *
 * NOTE ON THE DATA: the runbook's headline twoClusters() call uses n=120 /
 * spread=1.0, but at lr=0.05 that configuration does not overfit within a
 * demo-friendly step budget (test loss ends up *below* train loss). The
 * self-test therefore exercises the escape hatch the spec provides: n was
 * reduced to 50 and spread raised to 1.5 (train 35 / test 15). The claim is
 * unchanged — a falling train loss with a rising test loss is overfitting.
 */

"use strict";

(function () {
  var ML = null;
  if (typeof window !== "undefined" && window.ML) {
    ML = window.ML;
  } else if (typeof require === "function") {
    ML = require("./mlkit.js");
  }

  var CONFIG = {
    dataSeed: 7,
    n: 50,        // small on purpose: 35 train / 15 test makes overfitting visible fast
    sep: 1.5,
    spread: 1.5,  // heavy overlap => noise to (over)fit
    testFraction: 0.3,
    splitSeed: 3,

    sizes: [2, 8, 1],
    hiddenAct: "tanh",
    outAct: "sigmoid",
    modelSeed: 7,

    lrDefault: 0.05,
    lrMin: 0.01,
    lrMax: 0.50,
    lrStep: 0.01,

    overfitSteps: 400,  // "extended training" budget for the self-test
    overfitStepsShort: 40,
  };

  function computeExtent(points, pad) {
    var maxAbs = 0;
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      if (Math.abs(p.x) > maxAbs) maxAbs = Math.abs(p.x);
      if (Math.abs(p.y) > maxAbs) maxAbs = Math.abs(p.y);
    }
    var hi = Math.max(maxAbs * (1 + (pad || 0.12)), 1.2);
    return [-hi, hi];
  }

  function buildData() {
    var dataset = ML.datasets.twoClusters({ seed: CONFIG.dataSeed, n: CONFIG.n, sep: CONFIG.sep, spread: CONFIG.spread });
    var split = ML.datasets.split(dataset, CONFIG.testFraction, CONFIG.splitSeed);
    var extent = computeExtent(dataset.points, 0.12);
    return { dataset: dataset, train: split.train.points, test: split.test.points, extent: extent };
  }

  function makeModel() {
    return ML.MLP({ sizes: CONFIG.sizes.slice(), act: CONFIG.hiddenAct, outAct: CONFIG.outAct, seed: CONFIG.modelSeed });
  }

  /**
   * Replicate MLP.forwardPass so the sim can expose every z and a for the
   * step-by-step inspection (the MLP object does not export forwardPass).
   */
  function forward(model, example) {
    var a = [example.x, example.y];
    var acts = [a.slice()];
    var zs = [];
    for (var l = 0; l < model.layers.length; l++) {
      var W = model.layers[l].W;
      var b = model.layers[l].b;
      var afn = l === model.layers.length - 1 ? model.outAct : model.act;
      var z = new Array(W.length);
      var na = new Array(W.length);
      for (var j = 0; j < W.length; j++) {
        var sum = b[j];
        for (var i = 0; i < W[j].length; i++) sum += W[j][i] * a[i];
        z[j] = sum;
        na[j] = ML.act[afn](sum);
      }
      zs.push(z);
      acts.push(na);
      a = na;
    }
    return { zs: zs, acts: acts };
  }

  /** Online SGD over `steps` examples (cycling). Returns final train/test loss. */
  function trainSteps(model, train, test, lr, steps) {
    for (var s = 0; s < steps; s++) {
      var p = train[s % train.length];
      model.trainStep(p, p.label, lr);
    }
    return { trainLoss: model.lossOn(train), testLoss: model.lossOn(test) };
  }

  /** Sampled loss series for the determinism check. */
  function lossHistory(model, train, test, lr, steps, sampleEvery) {
    sampleEvery = sampleEvery || 1;
    var trainSeries = [];
    var testSeries = [];
    for (var s = 0; s < steps; s++) {
      var p = train[s % train.length];
      model.trainStep(p, p.label, lr);
      if (s % sampleEvery === 0 || s === steps - 1) {
        trainSeries.push(model.lossOn(train));
        testSeries.push(model.lossOn(test));
      }
    }
    return { train: trainSeries, test: testSeries };
  }

  /**
   * Train and report the overfitting signature: loss before/after, the loss at
   * step 40, and the largest test-minus-train gap seen along the way.
   */
  function overfitReport(model, train, test, lr, steps) {
    var train0 = model.lossOn(train);
    var test0 = model.lossOn(test);
    var train40 = null;
    var test40 = null;
    var maxGap = -Infinity;
    var maxGapStep = -1;
    var finalTrain = 0;
    var finalTest = 0;
    for (var s = 0; s < steps; s++) {
      var p = train[s % train.length];
      model.trainStep(p, p.label, lr);
      if (s === 39) {
        train40 = model.lossOn(train);
        test40 = model.lossOn(test);
      }
      var tr = model.lossOn(train);
      var te = model.lossOn(test);
      if (te - tr > maxGap) {
        maxGap = te - tr;
        maxGapStep = s + 1;
      }
      finalTrain = tr;
      finalTest = te;
    }
    return {
      train0: train0,
      test0: test0,
      train40: train40,
      test40: test40,
      finalTrain: finalTrain,
      finalTest: finalTest,
      maxGap: maxGap,
      maxGapStep: maxGapStep,
    };
  }

  /**
   * One "Train 50 steps" batch: 50 online updates starting from `startCursor`,
   * cycling through the training set continuously. Returns the new cursor and
   * the losses after the batch. Shared by the DOM button and the self-test so
   * the two can never disagree about what "50 steps" means.
   */
  function trainFiftySteps(model, train, test, lr, startCursor) {
    var cursor = startCursor;
    for (var i = 0; i < 50; i++) {
      var p = train[cursor % train.length];
      model.trainStep(p, p.label, lr);
      cursor++;
    }
    return { trainLoss: model.lossOn(train), testLoss: model.lossOn(test), cursor: cursor };
  }

  var Sim = {
    CONFIG: CONFIG,
    buildData: buildData,
    makeModel: makeModel,
    forward: forward,
    trainSteps: trainSteps,
    trainFiftySteps: trainFiftySteps,
    lossHistory: lossHistory,
    overfitReport: overfitReport,
    init: init,
  };

  /* ---------------------------------------------------------------------- */
  /* Rendering (browser only; called exclusively from init)                 */
  /* ---------------------------------------------------------------------- */

  var MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  var SUBSCRIPTS = { 0: "\u2080", 1: "\u2081", 2: "\u2082", 3: "\u2083", 4: "\u2084", 5: "\u2085", 6: "\u2086", 7: "\u2087", 8: "\u2088", 9: "\u2089" };

  function sub(n) {
    var s = String(n);
    var out = "";
    for (var i = 0; i < s.length; i++) out += SUBSCRIPTS[s[i]] || s[i];
    return out;
  }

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

  function drawPointsFilled(s, points, extent, classA, classB) {
    if (!s || s.empty || !s.ctx) return;
    var lo = extent[0], hi = extent[1], span = hi - lo || 1;
    var size = Math.min(s.w, s.h);
    var ox = (s.w - size) / 2;
    var oy = (s.h - size) / 2;
    var scale = size / span;
    var ctx = s.ctx;
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      ctx.fillStyle = p.label === 1 ? classB : classA;
      ctx.beginPath();
      ctx.arc(ox + (p.x - lo) * scale, oy + (hi - p.y) * scale, 4.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function drawPointsHollow(s, points, extent, classA, classB) {
    if (!s || s.empty || !s.ctx) return;
    var lo = extent[0], hi = extent[1], span = hi - lo || 1;
    var size = Math.min(s.w, s.h);
    var ox = (s.w - size) / 2;
    var oy = (s.h - size) / 2;
    var scale = size / span;
    var ctx = s.ctx;
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      ctx.strokeStyle = p.label === 1 ? classB : classA;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.arc(ox + (p.x - lo) * scale, oy + (hi - p.y) * scale, 5.2, 0, Math.PI * 2);
      ctx.stroke();
    }
  }

  function drawBoundary() {
    var s = ML.plot.stage(els.boundaryCanvas);
    if (s.empty) return;
    var classA = readColor("--class-a", "#1f5fa8");
    var classB = readColor("--class-b", "#a8341f");
    s.clear();
    ML.plot.boundary(
      s,
      function (x, y) { return state.model.predict([x, y]); },
      { extent: state.extent, color: classB, colorB: classA, alpha: 0.12, line: true, resolution: 90 }
    );
    ML.plot.axes(s, { extent: state.extent, xLabel: "x\u2081", yLabel: "x\u2082" });
    drawPointsFilled(s, state.train, state.extent, classA, classB);
    if (state.showTest) drawPointsHollow(s, state.test, state.extent, classA, classB);
  }

  function nodeLabel(layer, j) {
    if (layer === 0) return "x" + sub(j + 1);
    if (layer === state.model.sizes.length - 1) return "\u0177"; // ŷ
    return "h" + sub(j + 1);
  }

  function drawNode(ctx, x, y, label, value, revealed, surface, ink, line, accent) {
    var r = 16;
    ctx.beginPath();
    ctx.arc(x, y, r, 0, Math.PI * 2);
    ctx.fillStyle = surface;
    ctx.fill();
    ctx.lineWidth = revealed ? 2.5 : 1.2;
    ctx.strokeStyle = revealed ? accent : line;
    ctx.stroke();

    ctx.font = "11px " + MONO;
    ctx.fillStyle = revealed ? ink : line;
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(label, x, y - r - 3);

    if (revealed && value != null) {
      ctx.font = "bold 11px " + MONO;
      ctx.fillStyle = ink;
      ctx.textBaseline = "middle";
      ctx.fillText(ML.fmt(value, 2), x, y + 1);
    }
  }

  function drawDiagram() {
    var s = ML.plot.stage(els.diagramCanvas);
    if (s.empty) return;
    var ctx = s.ctx;
    var w = s.w;
    var h = s.h;
    var model = state.model;
    var sizes = model.sizes;

    var surface = readColor("--surface", "#ffffff");
    var ink = readColor("--ink", "#14181c");
    var line = readColor("--line", "#dcd8cf");
    var muted = readColor("--ink-muted", "#5a6470");
    var accent = readColor("--accent", "#0f6f66");
    var classA = readColor("--class-a", "#1f5fa8");
    var classB = readColor("--class-b", "#a8341f");

    var colX = [w * 0.16, w * 0.5, w * 0.84];
    var top = 30;
    var bottom = 20;
    var cols = [];
    for (var l = 0; l < sizes.length; l++) {
      var n = sizes[l];
      var nodes = [];
      var avail = h - top - bottom;
      for (var j = 0; j < n; j++) {
        nodes.push({ x: colX[l], y: top + (j + 0.5) * (avail / n) });
      }
      cols.push(nodes);
    }

    var maxW = 0;
    for (var li = 0; li < model.layers.length; li++) {
      var W = model.layers[li].W;
      for (var j = 0; j < W.length; j++) {
        for (var i = 0; i < W[j].length; i++) {
          var aw = Math.abs(W[j][i]);
          if (aw > maxW) maxW = aw;
        }
      }
    }
    if (maxW === 0) maxW = 1;

    for (var l2 = 0; l2 < model.layers.length; l2++) {
      var W2 = model.layers[l2].W;
      var from = cols[l2];
      var to = cols[l2 + 1];
      for (var j = 0; j < W2.length; j++) {
        for (var i = 0; i < W2[j].length; i++) {
          var wgt = W2[j][i];
          ctx.strokeStyle = wgt >= 0 ? classA : classB;
          ctx.lineWidth = 0.6 + 4.2 * (Math.abs(wgt) / maxW);
          ctx.globalAlpha = 0.7;
          ctx.beginPath();
          ctx.moveTo(from[i].x, from[i].y);
          ctx.lineTo(to[j].x, to[j].y);
          ctx.stroke();
        }
      }
    }
    ctx.globalAlpha = 1;

    var reveal = state.reveal != null ? state.reveal : 0;
    var last = state.last;
    for (var l3 = 0; l3 < cols.length; l3++) {
      var layerNodes = cols[l3];
      var revealed = l3 < reveal;
      for (var j2 = 0; j2 < layerNodes.length; j2++) {
        var node = layerNodes[j2];
        var value = null;
        if (revealed && last) value = last.acts[l3][j2];
        drawNode(ctx, node.x, node.y, nodeLabel(l3, j2), value, revealed, surface, ink, line, accent);
      }
    }

    ctx.font = "10px " + MONO;
    ctx.fillStyle = muted;
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText("input", colX[0], 6);
    ctx.fillText("hidden", colX[1], 6);
    ctx.fillText("output", colX[2], 6);
  }

  /* ---------------------------------------------------------------------- */
  /* State and DOM wiring                                                   */
  /* ---------------------------------------------------------------------- */

  var els = {};
  var state = {
    dataset: null,
    train: null,
    test: null,
    extent: null,
    model: null,
    cursor: 0,
    steps: 0,
    trainLoss: 0,
    testLoss: 0,
    last: null,     // { example, zs, acts } of the most recently stepped example
    reveal: 0,      // how many layers are revealed in the diagram (0..3)
    revealTimer: null,
    showTest: false,
  };

  function currentLr() {
    return els.lrRange ? parseFloat(els.lrRange.value) : CONFIG.lrDefault;
  }

  function updateLossReadout() {
    if (els.lossReadout) {
      els.lossReadout.textContent =
        "train loss  " + ML.fmt(state.trainLoss, 4) + "\n" +
        "test loss   " + ML.fmt(state.testLoss, 4);
    }
  }

  function updateStepValue() {
    if (!els.stepValue) return;
    var n = state.train.length;
    var next = state.cursor % n;
    els.stepValue.textContent = "step " + state.steps + " \u00b7 next example " + (next + 1) + " of " + n;
  }

  function nodeRow(label, z, a, hasZ) {
    var zTxt;
    if (!hasZ) zTxt = "\u2014";
    else if (z == null || z === undefined) zTxt = "\u00b7";
    else zTxt = ML.fmt(z, 3);
    var aTxt = (a == null || a === undefined) ? "\u00b7" : ML.fmt(a, 3);
    return "<tr><th scope=\"row\">" + label + "</th><td class=\"num\">" + zTxt + "</td><td class=\"num\">" + aTxt + "</td></tr>";
  }

  function renderNodeTable(phase) {
    if (!els.nodesBody) return;
    var last = state.last;
    var hidden = state.model.sizes[1];
    var html = "";
    if (last) {
      var showInput = phase >= 1;
      var showHidden = phase >= 2;
      var showOutput = phase >= 3;
      html += nodeRow("x\u2081", null, showInput ? last.acts[0][0] : null, false);
      html += nodeRow("x\u2082", null, showInput ? last.acts[0][1] : null, false);
      for (var j = 0; j < hidden; j++) {
        html += nodeRow("h" + sub(j + 1), showHidden ? last.zs[0][j] : null, showHidden ? last.acts[1][j] : null, true);
      }
      html += nodeRow("\u0177", showOutput ? last.zs[1][0] : null, showOutput ? last.acts[2][0] : null, true);
    } else {
      html += nodeRow("x\u2081", null, null, false);
      html += nodeRow("x\u2082", null, null, false);
      for (var k = 0; k < hidden; k++) html += nodeRow("h" + sub(k + 1), null, null, true);
      html += nodeRow("\u0177", null, null, true);
    }
    els.nodesBody.innerHTML = html;
  }

  function stepForward() {
    if (!state.model) return;
    if (state.revealTimer) {
      clearTimeout(state.revealTimer);
      state.revealTimer = null;
    }
    var example = state.train[state.cursor % state.train.length];
    state.cursor++;
    var fwd = forward(state.model, example);
    state.last = { example: example, zs: fwd.zs, acts: fwd.acts };

    if (reducedMotion()) {
      state.reveal = 3;
      drawDiagram();
      renderNodeTable(3);
    } else {
      state.reveal = 1;
      drawDiagram();
      renderNodeTable(1);
      state.revealTimer = setTimeout(function () {
        state.reveal = 2;
        drawDiagram();
        renderNodeTable(2);
        state.revealTimer = setTimeout(function () {
          state.reveal = 3;
          drawDiagram();
          renderNodeTable(3);
          state.revealTimer = null;
        }, 150);
      }, 150);
    }
    updateStepValue();
  }

  function applyTrainStep() {
    var lr = currentLr();
    var example = state.train[state.cursor % state.train.length];
    state.model.trainStep(example, example.label, lr);
    state.cursor++;
    state.steps++;
    state.trainLoss = state.model.lossOn(state.train);
    state.testLoss = state.model.lossOn(state.test);

    var fwd = forward(state.model, example);
    state.last = { example: example, zs: fwd.zs, acts: fwd.acts };
    state.reveal = 3;
  }

  function refreshAfterTrain() {
    updateLossReadout();
    updateStepValue();
    renderNodeTable(3);
    drawDiagram();
    drawBoundary();
  }

  function trainOneStep() {
    if (!state.model) return;
    applyTrainStep();
    refreshAfterTrain();
  }

  /**
   * "Train 50 steps": 50 forward/backprop/update steps computed synchronously,
   * then one redraw of every readout and of the weight edges. No animation, so
   * it trivially respects prefers-reduced-motion. Uses the shared pure batch
   * so the DOM and the self-test always mean the same thing by "50 steps".
   */
  function trainFifty() {
    if (!state.model) return;
    var r = trainFiftySteps(state.model, state.train, state.test, currentLr(), state.cursor);
    state.cursor = r.cursor;
    state.steps += 50;
    state.trainLoss = r.trainLoss;
    state.testLoss = r.testLoss;

    var lastExample = state.train[(state.cursor - 1) % state.train.length];
    var fwd = forward(state.model, lastExample);
    state.last = { example: lastExample, zs: fwd.zs, acts: fwd.acts };
    state.reveal = 3;

    refreshAfterTrain();
  }

  function reset() {
    if (state.revealTimer) {
      clearTimeout(state.revealTimer);
      state.revealTimer = null;
    }
    state.model = makeModel();
    state.cursor = 0;
    state.steps = 0;
    state.last = null;
    state.reveal = 0;
    state.trainLoss = state.model.lossOn(state.train);
    state.testLoss = state.model.lossOn(state.test);
    updateLossReadout();
    updateStepValue();
    renderNodeTable(0);
    drawDiagram();
    drawBoundary();
  }

  var resizeTimer = null;

  function init() {
    if (typeof document === "undefined") return;

    els.stepButton = document.getElementById("net-step");
    els.trainButton = document.getElementById("net-train");
    els.train50Button = document.getElementById("net-train50");
    els.resetButton = document.getElementById("net-reset");
    els.lrRange = document.getElementById("net-lr");
    els.lrValue = document.getElementById("net-lr-value");
    els.testToggle = document.getElementById("net-test-toggle");
    els.lossReadout = document.getElementById("net-loss");
    els.stepValue = document.getElementById("net-step-value");
    els.nodesBody = document.getElementById("net-nodes-body");
    els.diagramCanvas = document.getElementById("net-diagram");
    els.boundaryCanvas = document.getElementById("net-boundary");

    if (!els.stepButton || !els.trainButton || !els.train50Button || !els.resetButton || !els.lrRange ||
        !els.testToggle || !els.lossReadout || !els.nodesBody ||
        !els.diagramCanvas || !els.boundaryCanvas) {
      return;
    }

    var data = buildData();
    state.dataset = data.dataset;
    state.train = data.train;
    state.test = data.test;
    state.extent = data.extent;
    state.model = makeModel();
    state.cursor = 0;
    state.steps = 0;
    state.last = null;
    state.reveal = 0;
    state.showTest = false;
    state.trainLoss = state.model.lossOn(state.train);
    state.testLoss = state.model.lossOn(state.test);

    els.lrRange.min = String(CONFIG.lrMin);
    els.lrRange.max = String(CONFIG.lrMax);
    els.lrRange.step = String(CONFIG.lrStep);
    els.lrRange.value = String(CONFIG.lrDefault);
    if (els.lrValue) els.lrValue.textContent = ML.fmt(CONFIG.lrDefault, 2);
    els.testToggle.checked = false;

    els.stepButton.addEventListener("click", stepForward);
    els.trainButton.addEventListener("click", trainOneStep);
    els.train50Button.addEventListener("click", trainFifty);
    els.resetButton.addEventListener("click", reset);

    els.lrRange.addEventListener("input", function () {
      if (els.lrValue) els.lrValue.textContent = ML.fmt(parseFloat(els.lrRange.value), 2);
    });

    els.testToggle.addEventListener("change", function () {
      state.showTest = els.testToggle.checked;
      drawBoundary();
    });

    window.addEventListener("resize", function () {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        drawDiagram();
        drawBoundary();
      }, 120);
    });

    updateLossReadout();
    updateStepValue();
    renderNodeTable(0);
    drawDiagram();
    drawBoundary();
  }

  if (typeof window !== "undefined") window.SimNetwork = Sim;
  if (typeof module !== "undefined" && module.exports) module.exports = Sim;

  if (typeof document !== "undefined") {
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", init);
    } else {
      init();
    }
  }
})();
