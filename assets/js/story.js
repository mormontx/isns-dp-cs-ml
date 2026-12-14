/**
 * story.js — scroll-driven storytelling engine for story.html.
 *
 * Classic script: no ES modules, no dependencies, no fetch, no Math.random(),
 * works straight from file://. It is loaded after mlkit.js and exposes a single
 * global `window.Story`.
 *
 * Design:
 *   - The visual pins with CSS `position: sticky`; this file never touches the
 *     wheel, never calls preventDefault on a scroll/touchmove event, and never
 *     animates window.scrollTo. Native scrolling stays native.
 *   - Scroll progress is read inside a requestAnimationFrame-throttled handler
 *     attached with `{ passive: true }`; the canvas redraws only when progress
 *     actually changes.
 *   - An IntersectionObserver (with a graceful fallback) marks the active step
 *     for the visible counter and dims the inactive steps.
 *   - Everything numeric is computed once, at load, from the real model
 *     (ML.Perceptron / ML.MLP / lossOn / accuracy). Nothing is hard-coded:
 *     the training runs, the XOR straight-line ceiling, the trained MLP and the
 *     network overfitting run all execute here, synchronously, before the first
 *     frame. The trained MLP boundary is rendered once to an offscreen canvas.
 *   - Boundary layers and the two scatters are cached in offscreen canvases and
 *     re-rendered only on resize, so per-frame work is compositing plus at most
 *     one straight line or one loss polyline.
 *   - prefers-reduced-motion: no rAF loop, no interpolation — each step renders
 *     its final state as a single static frame.
 */
(function (window, document) {
  "use strict";

  var ML = (typeof window !== "undefined" && window.ML) ? window.ML : null;
  if (!ML) return;

  var DEG = Math.PI / 180;
  var TWO_PI = Math.PI * 2;
  var MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";

  /* ====================================================================== */
  /* Fixed configuration — these are the exact settings of the live pages    */
  /* (sim-learning.js, sim-xor.js, sim-network.js), re-run through ML so the */
  /* story can never disagree with the numbers the simulations show.         */
  /* ====================================================================== */
  var CONFIG = {
    learn: { datasetSeed: 7, n: 240, sep: 0.16, spread: 0.09, extent: [-0.5, 0.5], seed: 1, lr: 0.10, epochs: 300 },
    fail: { lr: 1.50 },
    xor: { seed: 11, n: 320, noise: 0.18, extent: [-1.6, 1.6] },
    mlp: { sizes: [2, 4, 1], act: "tanh", outAct: "sigmoid", seed: 11004, lr: 0.05, maxEpochs: 1500 },
    net: { dataSeed: 7, n: 50, sep: 1.5, spread: 1.5, testFraction: 0.3, splitSeed: 3, sizes: [2, 8, 1], act: "tanh", outAct: "sigmoid", modelSeed: 7, lr: 0.05, steps: 400 },
  };

  /* ====================================================================== */
  /* Precomputed state                                                       */
  /* ====================================================================== */
  var learnData = null, learnExtent = null;
  var learnRun = null, failRun = null, failMri = 0;
  var xorData = null, xorExtent = null, best = null;
  var mlpModel = null, mlpEpochAt95 = -1, mlpAccAt95 = 0;
  var net = null;

  var READOUTS = [];

  /* DOM references */
  var canvas = null, visualEl = null, stepsEl = null, counterEl = null, readoutEl = null;
  var stepEls = [];

  var state = {
    g: 0,               // continuous progress over the whole story, 0..~7
    active: 0,          // active step index (0-based), set by IntersectionObserver
    reduced: false,
    ticking: false,
    rafActive: false,
    scrollThrottle: false,
    w: 0,
    h: 0,
    deltas: [],         // rolling per-frame draw cost samples
    plot: { size: 0, ox: 0, oy: 0 },
    off: {},            // offscreen layer cache
  };

  var hasIO = false;

  /* ====================================================================== */
  /* Small helpers                                                           */
  /* ====================================================================== */
  function clamp(x, lo, hi) { return x < lo ? lo : (x > hi ? hi : x); }
  function ease(t) { t = clamp(t, 0, 1); return t * t * (3 - 2 * t); }

  function matchMediaReduce() {
    if (typeof window.matchMedia !== "function") return false;
    try { return window.matchMedia("(prefers-reduced-motion: reduce)").matches; } catch (e) { return false; }
  }

  function readColor(name, fallback) {
    if (typeof getComputedStyle !== "function") return fallback;
    try {
      var v = getComputedStyle(document.documentElement).getPropertyValue(name);
      if (v && v.trim()) return v.trim();
    } catch (e) { /* headless */ }
    return fallback;
  }

  var PAL = {};
  function readPalette() {
    PAL = {
      classA: readColor("--class-a", "#6C3FB0"),
      classB: readColor("--class-b", "#6E9A00"),
      accent: readColor("--accent", "#5A2A8C"),
      accent2: readColor("--accent-2", "#7C5E12"),
      lime: readColor("--lime", "#C8F22B"),
      gold: readColor("--gold", "#C9A227"),
      ink: readColor("--ink", "#151020"),
      inkMuted: readColor("--ink-muted", "#564F68"),
      line: readColor("--line", "#D6D0E0"),
      surface: readColor("--surface", "#FFFFFF"),
    };
  }

  /* ====================================================================== */
  /* Model precomputation — every number in the story comes from here        */
  /* ====================================================================== */
  function runPerceptron(points, lr, epochs) {
    var p = ML.Perceptron({ nIn: 2, act: "sigmoid", seed: CONFIG.learn.seed });
    var losses = [p.lossOn(points)];
    var accs = [p.accuracy(points)];
    var snaps = [p.weightsArray()]; // [w0, w1, b]
    for (var e = 0; e < epochs; e++) {
      var r = p.trainEpoch(points, lr);
      losses.push(r.loss);
      accs.push(r.acc);
      snaps.push(p.weightsArray());
    }
    return {
      losses: losses,
      accs: accs,
      snaps: snaps,
      loss0: losses[0],
      finalLoss: losses[losses.length - 1],
      finalAcc: accs[accs.length - 1],
    };
  }

  function maxRelIncrease(losses) {
    var runMin = Infinity;
    var max = 0;
    for (var i = 0; i < losses.length; i++) {
      if (losses[i] < runMin) runMin = losses[i];
      if (runMin > 0) {
        var inc = (losses[i] - runMin) / runMin;
        if (inc > max) max = inc;
      }
    }
    return max;
  }

  /** Grid search for the best straight-line accuracy on the XOR data. */
  function findBestLine(points) {
    var probe = ML.Perceptron({ nIn: 2, act: "sigmoid", seed: 1 });
    var bestLine = { acc: -1, th: 0, d: 0, wx: 0, wy: 0, b: 0 };

    // Coarse sweep, then a fine sweep around the winner.
    var th, d, acc;
    for (th = 0; th < 360; th += 2) {
      var wx = Math.cos(th * DEG), wy = Math.sin(th * DEG);
      for (d = -1.6; d <= 1.6; d += 0.02) {
        probe.w = [wx, wy];
        probe.b = -d;
        acc = probe.accuracy(points);
        if (acc > bestLine.acc) bestLine = { acc: acc, th: th * DEG, d: d, wx: wx, wy: wy, b: -d };
      }
    }
    var th0 = bestLine.th - 3 * DEG, th1 = bestLine.th + 3 * DEG;
    var d0 = bestLine.d - 0.06, d1 = bestLine.d + 0.06;
    for (th = th0; th <= th1; th += 0.25 * DEG) {
      var wx2 = Math.cos(th), wy2 = Math.sin(th);
      for (d = d0; d <= d1; d += 0.002) {
        probe.w = [wx2, wy2];
        probe.b = -d;
        acc = probe.accuracy(points);
        if (acc > bestLine.acc) bestLine = { acc: acc, th: th, d: d, wx: wx2, wy: wy2, b: -d };
      }
    }
    bestLine.count = Math.round(bestLine.acc * points.length);
    return bestLine;
  }

  /** Train the one-hidden-layer MLP until it first reaches 0.95 accuracy. */
  function trainMLP(points) {
    var m = ML.MLP({ sizes: CONFIG.mlp.sizes.slice(), act: CONFIG.mlp.act, outAct: CONFIG.mlp.outAct, seed: CONFIG.mlp.seed });
    var epochAt95 = -1, accAt95 = 0;
    for (var e = 1; e <= CONFIG.mlp.maxEpochs; e++) {
      var r = m.trainEpoch(points, CONFIG.mlp.lr);
      if (r.acc >= 0.95) { epochAt95 = e; accAt95 = r.acc; break; }
    }
    return { model: m, epochAt95: epochAt95, accAt95: accAt95 };
  }

  /** The network page's overfitting run: 400 online steps, train vs test. */
  function runNetwork() {
    var dataset = ML.datasets.twoClusters({ seed: CONFIG.net.dataSeed, n: CONFIG.net.n, sep: CONFIG.net.sep, spread: CONFIG.net.spread });
    var split = ML.datasets.split(dataset, CONFIG.net.testFraction, CONFIG.net.splitSeed);
    var train = split.train.points, test = split.test.points;
    var m = ML.MLP({ sizes: CONFIG.net.sizes.slice(), act: CONFIG.net.act, outAct: CONFIG.net.outAct, seed: CONFIG.net.modelSeed });
    var trainSeries = [{ x: 0, y: m.lossOn(train) }];
    var testSeries = [{ x: 0, y: m.lossOn(test) }];
    for (var s = 0; s < CONFIG.net.steps; s++) {
      var pt = train[s % train.length];
      m.trainStep(pt, pt.label, CONFIG.net.lr);
      if ((s + 1) % 5 === 0) {
        trainSeries.push({ x: s + 1, y: m.lossOn(train) });
        testSeries.push({ x: s + 1, y: m.lossOn(test) });
      }
    }
    return {
      train: trainSeries,
      test: testSeries,
      finalTrain: m.lossOn(train),
      finalTest: m.lossOn(test),
    };
  }

  function precompute() {
    learnData = ML.datasets.twoClusters({ seed: CONFIG.learn.datasetSeed, n: CONFIG.learn.n, sep: CONFIG.learn.sep, spread: CONFIG.learn.spread });
    learnExtent = CONFIG.learn.extent.slice();

    learnRun = runPerceptron(learnData.points, CONFIG.learn.lr, CONFIG.learn.epochs);
    failRun = runPerceptron(learnData.points, CONFIG.fail.lr, CONFIG.learn.epochs);
    failMri = maxRelIncrease(failRun.losses);

    xorData = ML.datasets.xor({ seed: CONFIG.xor.seed, n: CONFIG.xor.n, noise: CONFIG.xor.noise });
    xorExtent = CONFIG.xor.extent.slice();
    best = findBestLine(xorData.points);

    var mlpResult = trainMLP(xorData.points);
    mlpModel = mlpResult.model;
    mlpEpochAt95 = mlpResult.epochAt95;
    mlpAccAt95 = mlpResult.accAt95;

    net = runNetwork();

    READOUTS = [
      "hypothesis — one straight line",
      "loss " + ML.fmt(learnRun.loss0, 2) + " → " + ML.fmt(learnRun.finalLoss, 2) + " · accuracy " + ML.fmt(learnRun.finalAcc, 2),
      "loss +" + Math.round(failMri * 100) + "% above running minimum · accuracy " + ML.fmt(failRun.finalAcc, 2),
      "best straight line " + Math.round(best.acc * 100) + "% (" + best.count + "/" + xorData.points.length + ")",
      "accuracy " + ML.fmt(mlpAccAt95, 4) + " at epoch " + mlpEpochAt95,
      "train " + ML.fmt(net.finalTrain, 2) + " · test " + ML.fmt(net.finalTest, 2) + " after 400 steps",
      "",
    ];
  }

  /* ====================================================================== */
  /* Geometry + offscreen layer cache                                       */
  /* ====================================================================== */
  function makeLayer(w, h) {
    var c = document.createElement("canvas");
    var dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
    c.width = Math.max(1, Math.round(w * dpr));
    c.height = Math.max(1, Math.round(h * dpr));
    var ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { canvas: c, ctx: ctx, w: w, h: h };
  }

  function plotT(ox, oy, size, extent) {
    var lo = extent[0], hi = extent[1], span = (hi - lo) || 1, scale = size / span;
    return {
      X: function (x) { return ox + (x - lo) * scale; },
      Y: function (y) { return oy + (hi - y) * scale; },
    };
  }

  function lineSegment(extent, wx, wy, b) {
    var lo = extent[0], hi = extent[1], eps = 1e-9;
    var pts = [];
    function add(x, y) {
      if (!isFinite(x) || !isFinite(y)) return;
      if (x < lo - 1e-6 || x > hi + 1e-6 || y < lo - 1e-6 || y > hi + 1e-6) return;
      var px = Math.min(hi, Math.max(lo, x)), py = Math.min(hi, Math.max(lo, y));
      for (var i = 0; i < pts.length; i++) {
        if (Math.abs(pts[i].x - px) < 1e-6 && Math.abs(pts[i].y - py) < 1e-6) return;
      }
      pts.push({ x: px, y: py });
    }
    if (Math.abs(wx) > eps) { add(-(wy * lo + b) / wx, lo); add(-(wy * hi + b) / wx, hi); }
    if (Math.abs(wy) > eps) { add(lo, -(wx * lo + b) / wy); add(hi, -(wx * hi + b) / wy); }
    if (pts.length >= 2) {
      var a = pts[0], c = pts[1], bd = -1;
      for (var i = 0; i < pts.length; i++) {
        for (var j = i + 1; j < pts.length; j++) {
          var dx = pts[i].x - pts[j].x, dy = pts[i].y - pts[j].y, dd = dx * dx + dy * dy;
          if (dd > bd) { bd = dd; a = pts[i]; c = pts[j]; }
        }
      }
      return { ax: a.x, ay: a.y, bx: c.x, by: c.y };
    }
    return { ax: lo, ay: 0, bx: hi, by: 0 };
  }

  function lineEdgeIntersection(x0, y0, x1, y1, wx, wy, b) {
    var dx = x1 - x0, dy = y1 - y0;
    var denom = wx * dx + wy * dy;
    if (Math.abs(denom) < 1e-12) return null;
    var u = -(wx * x0 + wy * y0 + b) / denom;
    if (u < -1e-9 || u > 1 + 1e-9) return null;
    return { x: x0 + u * dx, y: y0 + u * dy };
  }

  function halfPlanePoly(extent, wx, wy, b, which) {
    var lo = extent[0], hi = extent[1];
    var corners = [[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
    function side(x, y) {
      var v = wx * x + wy * y + b;
      return which === 1 ? (v >= 0) : (v < 0);
    }
    var pts = [];
    for (var i = 0; i < 4; i++) {
      var p0 = corners[i], p1 = corners[(i + 1) % 4];
      var s0 = side(p0[0], p0[1]), s1 = side(p1[0], p1[1]);
      if (s0) pts.push(p0);
      if (s0 !== s1) {
        var ix = lineEdgeIntersection(p0[0], p0[1], p1[0], p1[1], wx, wy, b);
        if (ix) pts.push([ix.x, ix.y]);
      }
    }
    return pts;
  }

  function fillHalf(ctx, ox, oy, size, extent, wx, wy, b, which, color, alpha) {
    var poly = halfPlanePoly(extent, wx, wy, b, which);
    if (poly.length < 3) return;
    var T = plotT(ox, oy, size, extent);
    ctx.beginPath();
    ctx.moveTo(T.X(poly[0][0]), T.Y(poly[0][1]));
    for (var i = 1; i < poly.length; i++) ctx.lineTo(T.X(poly[i][0]), T.Y(poly[i][1]));
    ctx.closePath();
    ctx.globalAlpha = alpha;
    ctx.fillStyle = color;
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  function drawLinearBoundary(ctx, ox, oy, size, extent, wx, wy, b) {
    fillHalf(ctx, ox, oy, size, extent, wx, wy, b, 1, PAL.classB, 0.13);
    fillHalf(ctx, ox, oy, size, extent, wx, wy, b, 0, PAL.classA, 0.10);
    var seg = lineSegment(extent, wx, wy, b);
    var T = plotT(ox, oy, size, extent);
    ctx.strokeStyle = PAL.accent;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(T.X(seg.ax), T.Y(seg.ay));
    ctx.lineTo(T.X(seg.bx), T.Y(seg.by));
    ctx.stroke();
  }

  function drawLineOnly(ctx, ox, oy, size, extent, wx, wy, b) {
    var seg = lineSegment(extent, wx, wy, b);
    var T = plotT(ox, oy, size, extent);
    ctx.strokeStyle = PAL.accent;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    ctx.moveTo(T.X(seg.ax), T.Y(seg.ay));
    ctx.lineTo(T.X(seg.bx), T.Y(seg.by));
    ctx.stroke();
  }

  function drawScatterLayer(L, points, extent, radius) {
    var ctx = L.ctx;
    ctx.clearRect(0, 0, L.w, L.h);
    var T = plotT(0, 0, L.w, extent);
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      ctx.fillStyle = p.label === 1 ? PAL.classB : PAL.classA;
      ctx.beginPath();
      ctx.arc(T.X(p.x), T.Y(p.y), radius, 0, TWO_PI);
      ctx.fill();
    }
  }

  function buildLayers(w, h) {
    var margin = Math.max(10, Math.round(Math.min(w, h) * 0.035));
    var plotSize = Math.max(120, Math.min(w, h) - 2 * margin);
    var ox = Math.round((w - plotSize) / 2);
    var oy = Math.round((h - plotSize) / 2);
    state.plot = { size: plotSize, ox: ox, oy: oy, margin: margin };

    state.off.clusters = makeLayer(plotSize, plotSize);
    drawScatterLayer(state.off.clusters, learnData.points, learnExtent, 3.2);

    state.off.xor = makeLayer(plotSize, plotSize);
    drawScatterLayer(state.off.xor, xorData.points, xorExtent, 3.0);

    state.off.linear = makeLayer(plotSize, plotSize);
    drawLinearBoundary(state.off.linear.ctx, 0, 0, plotSize, xorExtent, best.wx, best.wy, best.b);

    state.off.mlp = makeLayer(plotSize, plotSize);
    var s = { ctx: state.off.mlp.ctx, w: plotSize, h: plotSize, empty: false };
    ML.plot.boundary(s, function (x, y) { return mlpModel.predict([x, y]); }, {
      extent: xorExtent,
      color: PAL.classB,
      colorB: PAL.classA,
      alpha: 0.14,
      line: true,
      resolution: 88,
    });
  }

  function ensureLayers() {
    if (!canvas) return null;
    var rect = canvas.getBoundingClientRect();
    var w = Math.max(1, Math.round(rect.width));
    var h = Math.max(1, Math.round(rect.height));
    var dpr = (typeof window !== "undefined" && window.devicePixelRatio) || 1;
    if (w !== state.w || h !== state.h) {
      state.w = w;
      state.h = h;
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      buildLayers(w, h);
    }
    var ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx: ctx, w: w, h: h };
  }

  function clearCtx(ctx) {
    ctx.save();
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
    ctx.restore();
  }

  /* ====================================================================== */
  /* Per-step drawing                                                        */
  /* ====================================================================== */
  function snapAt(snaps, f) {
    var n = snaps.length;
    var x = clamp(f, 0, 1) * (n - 1);
    var i = Math.floor(x);
    var j = Math.min(n - 1, i + 1);
    var frac = x - i;
    var a = snaps[i], b = snaps[j];
    return [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac, a[2] + (b[2] - a[2]) * frac];
  }

  function lerp3(a, b, f) {
    return [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f];
  }

  function drawLossInset(ctx, plot, losses, prog, color) {
    var iw = Math.min(150, plot.size * 0.42);
    var ih = Math.min(110, plot.size * 0.32);
    var ix = plot.ox + plot.size - iw - 8;
    var iy = plot.oy + 8;
    ctx.save();
    ctx.fillStyle = PAL.surface;
    ctx.fillRect(ix, iy, iw, ih);
    ctx.strokeStyle = PAL.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(ix, iy, iw, ih);
    var yMin = Infinity, yMax = -Infinity;
    for (var i = 0; i < losses.length; i++) {
      if (losses[i] < yMin) yMin = losses[i];
      if (losses[i] > yMax) yMax = losses[i];
    }
    var pad = (yMax - yMin) * 0.08 || 0.01;
    yMin -= pad;
    yMax += pad;
    var n = Math.max(2, Math.round(prog * (losses.length - 1)) + 1);
    ctx.beginPath();
    for (var k = 0; k < n; k++) {
      var px = ix + 3 + (k / (losses.length - 1)) * (iw - 6);
      var py = iy + ih - 3 - ((losses[k] - yMin) / (yMax - yMin)) * (ih - 6);
      if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.font = "9px " + MONO;
    ctx.fillStyle = PAL.inkMuted;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("loss", ix + 4, iy + 3);
    ctx.restore();
  }

  function polyline(ctx, pts, X, Y, color, width, dashed) {
    ctx.beginPath();
    for (var i = 0; i < pts.length; i++) {
      var px = X(pts[i].x), py = Y(pts[i].y);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    if (dashed) ctx.setLineDash([5, 4]); else ctx.setLineDash([]);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  function drawNetChart(ctx, w, h, prog) {
    var mL = 46, mR = 14, mT = 16, mB = 34;
    var pw = w - mL - mR, ph = h - mT - mB;
    if (pw <= 4 || ph <= 4) return;
    ctx.save();
    ctx.strokeStyle = PAL.line;
    ctx.lineWidth = 1;
    ctx.strokeRect(mL, mT, pw, ph);

    var yMin = Infinity, yMax = -Infinity;
    var i;
    for (i = 0; i < net.train.length; i++) { if (net.train[i].y < yMin) yMin = net.train[i].y; if (net.train[i].y > yMax) yMax = net.train[i].y; }
    for (i = 0; i < net.test.length; i++) { if (net.test[i].y < yMin) yMin = net.test[i].y; if (net.test[i].y > yMax) yMax = net.test[i].y; }
    var pad = (yMax - yMin) * 0.08 || 0.05;
    yMin -= pad;
    yMax += pad;
    var xMax = CONFIG.net.steps;
    function X(x) { return mL + (x / xMax) * pw; }
    function Y(y) { return mT + ph - ((y - yMin) / (yMax - yMin)) * ph; }

    ctx.save();
    ctx.beginPath();
    ctx.rect(mL, mT, pw * clamp(prog, 0, 1), ph);
    ctx.clip();
    polyline(ctx, net.train, X, Y, PAL.classB, 1.8, false);
    polyline(ctx, net.test, X, Y, PAL.accent2, 1.8, true);
    ctx.restore();

    ctx.font = "9px " + MONO;
    ctx.fillStyle = PAL.inkMuted;
    ctx.textAlign = "left";
    ctx.textBaseline = "top";
    ctx.fillText("loss", mL, 2);
    ctx.textAlign = "center";
    ctx.fillText("step", mL + pw / 2, h - 8);

    // Legend.
    var ly = mT + ph - 12;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.strokeStyle = PAL.classB;
    ctx.lineWidth = 1.8;
    ctx.beginPath(); ctx.moveTo(mL + 4, ly); ctx.lineTo(mL + 18, ly); ctx.stroke();
    ctx.fillStyle = PAL.classB;
    ctx.fillText("train", mL + 22, ly);
    ctx.strokeStyle = PAL.accent2;
    ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(mL + 74, ly); ctx.lineTo(mL + 88, ly); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = PAL.accent2;
    ctx.fillText("test", mL + 92, ly);
    ctx.restore();
  }

  function drawLoop(ctx, w, h, prog) {
    var terms = ["hypothesis", "experiment", "instrument", "falsification", "revised model", "control"];
    var n = terms.length;
    var chipW = Math.min(190, w * 0.62);
    var chipH = 34;
    var gap = 14;
    var totalH = n * chipH + (n - 1) * gap;
    var startY = Math.max(12, (h - totalH) / 2);
    var cx = w / 2;
    ctx.save();
    ctx.globalAlpha = clamp(prog, 0, 1);
    ctx.font = "600 12px " + MONO;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    for (var i = 0; i < n; i++) {
      var cy = startY + i * (chipH + gap) + chipH / 2;
      var highlighted = (i === 3);
      ctx.fillStyle = PAL.surface;
      ctx.strokeStyle = highlighted ? PAL.lime : PAL.line;
      ctx.lineWidth = highlighted ? 2 : 1;
      ctx.fillRect(cx - chipW / 2, cy - chipH / 2, chipW, chipH);
      ctx.strokeRect(cx - chipW / 2, cy - chipH / 2, chipW, chipH);
      ctx.fillStyle = PAL.ink;
      ctx.fillText(terms[i], cx, cy + 0.5);
      if (i < n - 1) {
        ctx.strokeStyle = PAL.gold;
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.moveTo(cx, cy + chipH / 2 + 3);
        ctx.lineTo(cx, cy + chipH / 2 + gap - 4);
        ctx.stroke();
        ctx.beginPath();
        ctx.moveTo(cx - 3, cy + chipH / 2 + gap - 7);
        ctx.lineTo(cx, cy + chipH / 2 + gap - 1);
        ctx.lineTo(cx + 3, cy + chipH / 2 + gap - 7);
        ctx.stroke();
      }
    }
    // Loop-back arrow on the right, from control back up to hypothesis.
    var yTop = startY + chipH / 2;
    var yBot = startY + totalH - chipH / 2;
    var xRight = cx + chipW / 2 + 26;
    ctx.strokeStyle = PAL.gold;
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(xRight, yBot);
    ctx.lineTo(xRight, yTop);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(xRight - 3, yTop + 6);
    ctx.lineTo(xRight, yTop);
    ctx.lineTo(xRight + 3, yTop + 6);
    ctx.stroke();
    ctx.font = "9px " + MONO;
    ctx.fillStyle = PAL.inkMuted;
    ctx.textAlign = "left";
    ctx.textBaseline = "middle";
    ctx.fillText("repeat", xRight + 6, (yTop + yBot) / 2);
    ctx.restore();
  }

  function drawScene(ctx, stepIdx, t) {
    var plot = state.plot;
    var e = ease(t);
    switch (stepIdx) {
      case 0: {
        ctx.drawImage(state.off.clusters.canvas, plot.ox, plot.oy, plot.size, plot.size);
        if (e > 0.002) {
          var w0 = learnRun.snaps[0];
          ctx.globalAlpha = e;
          drawLinearBoundary(ctx, plot.ox, plot.oy, plot.size, learnExtent, w0[0], w0[1], w0[2]);
          ctx.globalAlpha = 1;
        }
        break;
      }
      case 1: {
        var w1 = snapAt(learnRun.snaps, e);
        drawLinearBoundary(ctx, plot.ox, plot.oy, plot.size, learnExtent, w1[0], w1[1], w1[2]);
        ctx.drawImage(state.off.clusters.canvas, plot.ox, plot.oy, plot.size, plot.size);
        drawLossInset(ctx, plot, learnRun.losses, e, PAL.accent);
        break;
      }
      case 2: {
        var w2 = snapAt(failRun.snaps, e);
        drawLinearBoundary(ctx, plot.ox, plot.oy, plot.size, learnExtent, w2[0], w2[1], w2[2]);
        ctx.drawImage(state.off.clusters.canvas, plot.ox, plot.oy, plot.size, plot.size);
        drawLossInset(ctx, plot, failRun.losses, e, PAL.accent2);
        break;
      }
      case 3: {
        ctx.globalAlpha = 1 - e;
        ctx.drawImage(state.off.clusters.canvas, plot.ox, plot.oy, plot.size, plot.size);
        ctx.globalAlpha = e;
        ctx.drawImage(state.off.xor.canvas, plot.ox, plot.oy, plot.size, plot.size);
        ctx.globalAlpha = 1;
        var th0 = 45 * DEG, d0 = 0;
        var th = th0 + (best.th - th0) * e;
        var d = d0 + (best.d - d0) * e;
        drawLineOnly(ctx, plot.ox, plot.oy, plot.size, xorExtent, Math.cos(th), Math.sin(th), -d);
        break;
      }
      case 4: {
        ctx.globalAlpha = 1 - e;
        ctx.drawImage(state.off.linear.canvas, plot.ox, plot.oy, plot.size, plot.size);
        ctx.globalAlpha = e;
        ctx.drawImage(state.off.mlp.canvas, plot.ox, plot.oy, plot.size, plot.size);
        ctx.globalAlpha = 1;
        ctx.drawImage(state.off.xor.canvas, plot.ox, plot.oy, plot.size, plot.size);
        break;
      }
      case 5: {
        drawNetChart(ctx, state.w, state.h, e);
        break;
      }
      case 6: {
        drawLoop(ctx, state.w, state.h, e);
        break;
      }
    }
  }

  function render() {
    var fit = ensureLayers();
    if (!fit) return;
    var t0 = (typeof performance !== "undefined") ? performance.now() : Date.now();
    clearCtx(fit.ctx);
    var stepIdx = Math.min(6, Math.floor(state.g));
    var t = Math.min(1, state.g - stepIdx);
    drawScene(fit.ctx, stepIdx, t);
    var dt = ((typeof performance !== "undefined") ? performance.now() : Date.now()) - t0;
    state.deltas.push(dt);
    if (state.deltas.length > 60) state.deltas.shift();
  }

  function renderStatic() {
    var fit = ensureLayers();
    if (!fit) return;
    var t0 = (typeof performance !== "undefined") ? performance.now() : Date.now();
    clearCtx(fit.ctx);
    drawScene(fit.ctx, state.active, 1);
    var dt = ((typeof performance !== "undefined") ? performance.now() : Date.now()) - t0;
    state.deltas.push(dt);
    if (state.deltas.length > 60) state.deltas.shift();
  }

  /* ====================================================================== */
  /* Scroll progress + active-step tracking                                  */
  /* ====================================================================== */
  function computeG() {
    if (!stepsEl) return 0;
    var r = stepsEl.getBoundingClientRect();
    var viewH = window.innerHeight || 1;
    var total = r.height - viewH;
    if (total <= 0) return 0;
    var scrolled = clamp(-r.top, 0, total);
    return Math.min(6.9999, (scrolled / total) * 7);
  }

  function setActive(idx) {
    idx = clamp(idx, 0, stepEls.length - 1);
    if (idx === state.active) {
      // still refresh the readout (harmless; keeps the DOM consistent)
    } else {
      state.active = idx;
    }
    updateActiveDom();
    if (state.reduced) renderStatic();
  }

  function updateActiveDom() {
    for (var i = 0; i < stepEls.length; i++) {
      stepEls[i].classList.toggle("is-active", i === state.active);
    }
    if (counterEl) counterEl.textContent = (state.active + 1) + " / " + stepEls.length;
    if (readoutEl) readoutEl.textContent = READOUTS[state.active] || "";
  }

  function updateFromScroll() {
    var g = computeG();
    if (Math.abs(g - state.g) < 1e-4) return;
    state.g = g;
    if (!hasIO) setActive(Math.min(6, Math.floor(g)));
    render();
  }

  function onScroll() {
    if (state.reduced) return;
    if (state.ticking) return;
    state.ticking = true;
    state.rafActive = true;
    requestAnimationFrame(function () {
      state.rafActive = false;
      state.ticking = false;
      updateFromScroll();
    });
  }

  function setupIO() {
    if (typeof window.IntersectionObserver !== "function") { hasIO = false; return; }
    hasIO = true;
    var io = new window.IntersectionObserver(function (entries) {
      var bestIdx = -1, bestDist = Infinity;
      for (var i = 0; i < entries.length; i++) {
        var en = entries[i];
        if (!en.isIntersecting) continue;
        var r = en.target.getBoundingClientRect();
        var center = r.top + r.height / 2;
        var d = Math.abs(center - window.innerHeight / 2);
        if (d < bestDist) {
          bestDist = d;
          bestIdx = stepEls.indexOf(en.target);
        }
      }
      if (bestIdx >= 0) setActive(bestIdx);
    }, { rootMargin: "-45% 0px -45% 0px", threshold: 0 });
    for (var i = 0; i < stepEls.length; i++) io.observe(stepEls[i]);
  }

  function measureHeader() {
    var h = document.querySelector(".site-header");
    if (!h) return 0;
    return Math.round(h.getBoundingClientRect().height);
  }

  function layout() {
    var headerH = measureHeader();
    document.documentElement.style.setProperty("--header-h", headerH + "px");
    if (visualEl) visualEl.style.top = headerH + "px";
    ensureLayers();
    if (state.reduced) {
      renderStatic();
    } else {
      state.g = computeG();
      render();
    }
  }

  var resizeTimer = null;
  function onResize() {
    if (resizeTimer) clearTimeout(resizeTimer);
    resizeTimer = setTimeout(function () {
      resizeTimer = null;
      readPalette();
      layout();
    }, 120);
  }

  function setupColorScheme() {
    if (typeof window.matchMedia !== "function") return;
    try {
      var mq = window.matchMedia("(prefers-color-scheme: dark)");
      var on = function () { readPalette(); layout(); };
      if (mq.addEventListener) mq.addEventListener("change", on);
      else if (mq.addListener) mq.addListener(on);
    } catch (e) { /* ignore */ }
  }

  function init() {
    canvas = document.getElementById("story-canvas");
    visualEl = document.getElementById("story-visual");
    stepsEl = document.getElementById("story-steps");
    counterEl = document.getElementById("story-counter");
    readoutEl = document.getElementById("story-readout");
    stepEls = Array.prototype.slice.call(document.querySelectorAll(".story-step"));
    if (!canvas || !stepsEl || !stepEls.length) return;

    readPalette();
    precompute();
    state.reduced = matchMediaReduce();

    setupIO();

    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onResize);
    setupColorScheme();

    layout();
    updateActiveDom();
  }

  /* Expose a small debug/verification handle. */
  window.__storyState = function () {
    var sum = 0;
    for (var i = 0; i < state.deltas.length; i++) sum += state.deltas[i];
    return {
      version: "1.0.0",
      active: state.active + 1,
      stepCount: stepEls.length,
      g: state.g,
      reduced: state.reduced,
      reducedMotion: matchMediaReduce(),
      rafActive: state.rafActive,
      frameCostAvgMs: state.deltas.length ? sum / state.deltas.length : 0,
      frames: state.deltas.length,
      scrollWidth: document.documentElement.scrollWidth,
      clientWidth: document.documentElement.clientWidth,
      visualTop: visualEl ? Math.round(visualEl.getBoundingClientRect().top) : null,
      visualHeight: visualEl ? Math.round(visualEl.getBoundingClientRect().height) : null,
      readout: readoutEl ? readoutEl.textContent : "",
      counter: counterEl ? counterEl.textContent : "",
    };
  };

  window.Story = {
    init: init,
    render: render,
    renderStatic: renderStatic,
    computeG: computeG,
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})(window, document);
