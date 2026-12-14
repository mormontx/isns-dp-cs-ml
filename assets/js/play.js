/**
 * play.js — live thumbnail previews for the ISNS DP CS (A4 Machine Learning)
 * landing page. Classic script, no modules, no dependencies, no network, no
 * Math.random(): every random-looking value comes from ML.rng with a fixed
 * seed, so all four previews are identical on every load and work from file://.
 *
 * One shared requestAnimationFrame loop (capped to ~30fps) drives every canvas
 * on the page. Any canvas scrolled out of view is paused via IntersectionObserver
 * (with a graceful fallback), everything pauses while the tab is hidden, and
 * prefers-reduced-motion renders a single static frame per canvas with no loop
 * at all. Canvases are sized to their CSS box x devicePixelRatio and re-fit on
 * a debounced resize.
 *
 * The four previews use only ML's public API:
 *   play-node     — a decision boundary over two clusters rotating slowly.
 *   play-learning — a loss curve drawing left-to-right then fading, with the
 *                   boundary settling in an inset.
 *   play-xor      — a straight line sweeping and failing (~50%), then a curved
 *                   two-layer boundary morphing in to separate the clusters.
 *   play-network  — a 2-3-1 network whose edge widths track real weight
 *                   updates from live training steps.
 */
"use strict";

(function () {
  var ML = (typeof window !== "undefined" && window.ML) ? window.ML : null;
  if (!ML) return;

  var MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace";
  var TWO_PI = Math.PI * 2;

  /* ------------------------------------------------------------------ */
  /* Palette — read once, refreshed when the color scheme flips.         */
  /* ------------------------------------------------------------------ */
  var PAL = {};
  function readPalette() {
    var cs = (typeof getComputedStyle === "function" && document.documentElement)
      ? getComputedStyle(document.documentElement) : null;
    function v(name, fb) {
      var x = cs ? cs.getPropertyValue(name) : "";
      x = (x && x.trim) ? x.trim() : "";
      return x || fb;
    }
    PAL = {
      accent: v("--accent", "#5A2A8C"),
      accent2: v("--accent-2", "#7C5E12"),
      lime: v("--lime", "#C8F22B"),
      gold: v("--gold", "#C9A227"),
      classA: v("--class-a", "#6C3FB0"),
      classB: v("--class-b", "#6E9A00"),
      ink: v("--ink", "#151020"),
      inkMuted: v("--ink-muted", "#564F68"),
      line: v("--line", "#D6D0E0"),
      surface: v("--surface", "#FFFFFF"),
      bg: v("--bg", "#F1EEF5"),
    };
  }

  function reducedMotion() {
    if (typeof window === "undefined" || !window.matchMedia) return false;
    try { return window.matchMedia("(prefers-reduced-motion: reduce)").matches; } catch (e) { return false; }
  }

  /* ------------------------------------------------------------------ */
  /* Drawing helpers                                                     */
  /* ------------------------------------------------------------------ */

  /* Map a data square [lo,hi]x[lo,hi] onto a screen square centred at cx,cy. */
  function squareT(cx, cy, size, extent) {
    var lo = extent[0], hi = extent[1], span = (hi - lo) || 1, scale = size / span;
    var ox = cx - size / 2, oy = cy - size / 2;
    return {
      X: function (x) { return ox + (x - lo) * scale; },
      Y: function (y) { return oy + (hi - y) * scale; },
      ox: ox, oy: oy, size: size, scale: scale,
    };
  }

  /* Map a data square [lo,hi]x[lo,hi] onto a w x h screen rect centred at cx,cy,
     scaling each axis independently so the plot fills the box (no letterbox). */
  function rectT(cx, cy, w, h, extent) {
    var lo = extent[0], hi = extent[1], span = (hi - lo) || 1;
    var ox = cx - w / 2, oy = cy - h / 2;
    var scaleX = w / span, scaleY = h / span;
    return {
      X: function (x) { return ox + (x - lo) * scaleX; },
      Y: function (y) { return oy + (hi - y) * scaleY; },
      ox: ox, oy: oy, w: w, h: h, scaleX: scaleX, scaleY: scaleY,
    };
  }

  /* Shade the two predicted regions and draw the contour between them.
     classify(x, y) -> 0|1. Cheap: one fill path per region. */
  function drawRegion(ctx, T, extent, res, classify, opts) {
    var o = opts || {};
    var grid = ML.plot.gridPredict(classify, res, extent);
    var lo = extent[0], hi = extent[1], step = (hi - lo) / res;
    var colorA = o.colorA, colorB = o.colorB;
    var alphaA = o.alphaA != null ? o.alphaA : 0.15;
    var alphaB = o.alphaB != null ? o.alphaB : 0.15;
    var lineColor = o.lineColor;
    var lineAlpha = o.lineAlpha != null ? o.lineAlpha : 0.6;
    var lineWidth = o.lineWidth != null ? o.lineWidth : 1;

    function fillCells(val, fillStyle, alpha) {
      if (!fillStyle || alpha <= 0.003) return;
      ctx.beginPath();
      for (var iy = 0; iy < res; iy++) {
        for (var ix = 0; ix < res; ix++) {
          if (grid[iy * res + ix] === val) {
            var x0 = lo + ix * step, y0 = lo + iy * step;
            ctx.rect(T.X(x0), T.Y(y0 + step), T.X(x0 + step) - T.X(x0), T.Y(y0) - T.Y(y0 + step));
          }
        }
      }
      ctx.globalAlpha = alpha;
      ctx.fillStyle = fillStyle;
      ctx.fill();
    }
    fillCells(1, colorA, alphaA);
    fillCells(0, colorB, alphaB);
    ctx.globalAlpha = 1;

    if (lineColor && lineAlpha > 0.003) {
      function get(ix, iy) {
        if (ix < 0 || iy < 0 || ix >= res || iy >= res) return -1;
        return grid[iy * res + ix];
      }
      ctx.beginPath();
      for (var iy2 = 0; iy2 < res; iy2++) {
        for (var ix2 = 0; ix2 < res; ix2++) {
          var c = grid[iy2 * res + ix2];
          if (c !== 1) continue;
          var x0 = lo + ix2 * step, x1 = x0 + step, y0 = lo + iy2 * step, y1 = y0 + step;
          if (get(ix2 - 1, iy2) !== 1) { ctx.moveTo(T.X(x0), T.Y(y1)); ctx.lineTo(T.X(x0), T.Y(y0)); }
          if (get(ix2 + 1, iy2) !== 1) { ctx.moveTo(T.X(x1), T.Y(y1)); ctx.lineTo(T.X(x1), T.Y(y0)); }
          if (get(ix2, iy2 - 1) !== 1) { ctx.moveTo(T.X(x0), T.Y(y0)); ctx.lineTo(T.X(x1), T.Y(y0)); }
          if (get(ix2, iy2 + 1) !== 1) { ctx.moveTo(T.X(x0), T.Y(y1)); ctx.lineTo(T.X(x1), T.Y(y1)); }
        }
      }
      ctx.globalAlpha = lineAlpha;
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = lineWidth;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }

  function drawPoints(ctx, T, points, r, colorA, colorB, stroke) {
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      ctx.beginPath();
      ctx.arc(T.X(p.x), T.Y(p.y), r, 0, TWO_PI);
      ctx.fillStyle = p.label === 1 ? colorB : colorA;
      ctx.fill();
      if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
    }
  }

  /* ------------------------------------------------------------------ */
  /* Scene 1 — the node: a slowly rotating decision boundary             */
  /* ------------------------------------------------------------------ */
  function makeNodeScene() {
    var ds = ML.datasets.twoClusters({ seed: 7, n: 90, sep: 1.6, spread: 0.85 });
    var ext = ds.extent;

    function draw(ctx, w, h, t) {
      ctx.clearRect(0, 0, w, h);
      var T = rectT(w / 2, h / 2, Math.max(2, w - 2), Math.max(2, h - 2), ext);
      var angle = t * 0.0006; // 0.6 rad/s => one full turn in ~10.5 s
      var wx = Math.cos(angle), wy = Math.sin(angle);
      drawRegion(ctx, T, ext, 42, function (x, y) { return (wx * x + wy * y) >= 0 ? 1 : 0; }, {
        colorA: PAL.accent, colorB: PAL.classB, alphaA: 0.13, alphaB: 0.10,
        lineColor: PAL.accent, lineAlpha: 0.55, lineWidth: 1.25,
      });
      drawPoints(ctx, T, ds.points, 3, PAL.classA, PAL.classB, PAL.surface);
    }

    return { draw: draw, staticDraw: function (ctx, w, h) { draw(ctx, w, h, 0); } };
  }

  /* ------------------------------------------------------------------ */
  /* Scene 2 — the experiment: loss curve + settling boundary            */
  /* ------------------------------------------------------------------ */
  function makeLearningScene() {
    var ds = ML.datasets.twoClusters({ seed: 7, n: 90, sep: 1.6, spread: 0.85 });
    var ext = ds.extent;

    var model = ML.Perceptron({ nIn: 2, act: "sigmoid", seed: 1 });
    var lr = 0.02;
    var EPOCHS = 160;
    var losses = new Array(EPOCHS + 1);
    var snaps = new Array(EPOCHS + 1);
    losses[0] = model.lossOn(ds.points);
    snaps[0] = model.weightsArray(); // [w0, w1, b]
    for (var e = 0; e < EPOCHS; e++) {
      var r = model.trainEpoch(ds.points, lr);
      losses[e + 1] = r.loss;
      snaps[e + 1] = model.weightsArray();
    }
    var SAMPLES = losses.length;
    var yMin = Infinity, yMax = -Infinity;
    for (var i = 0; i < SAMPLES; i++) {
      if (losses[i] < yMin) yMin = losses[i];
      if (losses[i] > yMax) yMax = losses[i];
    }
    var pad = (yMax - yMin) * 0.08 || 0.01;
    yMin -= pad; yMax += pad;

    var CYCLE = 7000;          // draw 6 s, fade 1 s, restart
    var DRAW_FRACTION = 6000 / CYCLE;

    function draw(ctx, w, h, t) {
      ctx.clearRect(0, 0, w, h);
      var p = (t % CYCLE) / CYCLE;
      var alpha = 1;
      if (p >= 0.86) alpha = Math.max(0, 1 - (p - 0.86) / 0.14);
      var drawP = Math.min(1, p / DRAW_FRACTION);

      var margin = 8;
      var insetSize = Math.max(8, Math.min(w * 0.38, h - 2 * margin));
      var insetCx = w - insetSize / 2 - margin;
      var insetCy = h / 2;
      var curveRight = insetCx - insetSize / 2 - margin;

      ctx.globalAlpha = alpha;

      // Loss curve (left region).
      var cw = Math.max(4, curveRight - margin);
      var ch = Math.max(4, h - 2 * margin);
      ctx.strokeStyle = PAL.line; ctx.lineWidth = 1; ctx.strokeRect(margin, margin, cw, ch);
      var N = Math.min(SAMPLES, Math.max(2, Math.round(drawP * SAMPLES)));
      function X(e) { return margin + (e / (SAMPLES - 1)) * cw; }
      function Y(loss) { return margin + ch - ((loss - yMin) / (yMax - yMin)) * ch; }
      ctx.beginPath();
      for (var i2 = 0; i2 < N; i2++) {
        var px = X(i2), py = Y(losses[i2]);
        if (i2 === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.strokeStyle = PAL.accent; ctx.lineWidth = 2; ctx.lineJoin = "round"; ctx.stroke();
      var last = N - 1;
      ctx.beginPath(); ctx.arc(X(last), Y(losses[last]), 2.5, 0, TWO_PI); ctx.fillStyle = PAL.accent; ctx.fill();

      // Boundary inset (right region), settling as training proceeds.
      var ei = Math.min(SAMPLES - 1, Math.round(drawP * (SAMPLES - 1)));
      var sw = snaps[ei], w0 = sw[0], w1 = sw[1], b = sw[2];
      var Ti = squareT(insetCx, insetCy, insetSize, ext);
      ctx.strokeStyle = PAL.line; ctx.lineWidth = 1; ctx.strokeRect(Ti.ox, Ti.oy, Ti.size, Ti.size);
      drawRegion(ctx, Ti, ext, 22, function (x, y) { return (w0 * x + w1 * y + b) >= 0 ? 1 : 0; }, {
        colorA: PAL.accent, colorB: PAL.classB, alphaA: 0.13, alphaB: 0.10,
        lineColor: PAL.accent, lineAlpha: 0.5, lineWidth: 1,
      });
      drawPoints(ctx, Ti, ds.points, 1.6, PAL.classA, PAL.classB, null);

      // Tiny labels.
      ctx.font = "10px " + MONO; ctx.fillStyle = PAL.inkMuted;
      ctx.textAlign = "left"; ctx.textBaseline = "top";
      ctx.fillText("loss", margin + 3, margin + 3);
      ctx.fillText("boundary", Ti.ox + 3, Ti.oy + Ti.size + 3);

      ctx.globalAlpha = 1;
    }

    return { draw: draw, staticDraw: function (ctx, w, h) { draw(ctx, w, h, 6000); } };
  }

  /* ------------------------------------------------------------------ */
  /* Scene 3 — the falsification: a line fails, then a curve separates   */
  /* ------------------------------------------------------------------ */
  function makeXorScene() {
    var ds = ML.datasets.xor({ seed: 11, n: 100, noise: 0.18 });
    var ext = ds.extent;

    var net = ML.MLP({ sizes: [2, 4, 1], act: "tanh", outAct: "sigmoid", seed: 11004 });
    for (var e = 0; e < 250; e++) net.trainEpoch(ds.points, 0.05);

    var CYCLE = 9000;
    var RES = 36;

    function accuracy(classify) {
      var ok = 0;
      for (var i = 0; i < ds.points.length; i++) {
        var p = ds.points[i];
        if (classify(p.x, p.y) === p.label) ok++;
      }
      return ok / ds.points.length;
    }

    function draw(ctx, w, h, t) {
      ctx.clearRect(0, 0, w, h);
      var p = (t % CYCLE) / CYCLE;
      var T = rectT(w / 2, h / 2, Math.max(2, w - 2), Math.max(2, h - 2), ext);

      var morphStart = 0.42, morphEnd = 0.58;
      var linearAlpha, curvedAlpha;
      if (p < morphStart) { linearAlpha = 1; curvedAlpha = 0; }
      else if (p < morphEnd) { var m = (p - morphStart) / (morphEnd - morphStart); linearAlpha = 1 - m; curvedAlpha = m; }
      else { linearAlpha = 0; curvedAlpha = 1; }

      // A straight line sweeping left<->right. It can never separate XOR:
      // either side always holds one point of each class, so ~50%.
      var sweep = 1.3 * Math.sin(t * 0.0016);
      var isLinear = function (x) { return x >= sweep ? 1 : 0; };
      var isCurved = function (x, y) { return net.predict([x, y]); };

      if (linearAlpha > 0.003) {
        drawRegion(ctx, T, ext, RES, isLinear, {
          colorA: PAL.accent, colorB: PAL.classB, alphaA: 0.13 * linearAlpha, alphaB: 0.10 * linearAlpha,
          lineColor: PAL.accent, lineAlpha: 0.6 * linearAlpha, lineWidth: 1.25,
        });
      }
      if (curvedAlpha > 0.003) {
        drawRegion(ctx, T, ext, RES, isCurved, {
          colorA: PAL.accent, colorB: PAL.classB, alphaA: 0.13 * curvedAlpha, alphaB: 0.10 * curvedAlpha,
          lineColor: PAL.accent, lineAlpha: 0.6 * curvedAlpha, lineWidth: 1.25,
        });
      }
      drawPoints(ctx, T, ds.points, 3, PAL.classA, PAL.classB, PAL.surface);

      var acc = p < 0.5 ? accuracy(isLinear) : accuracy(isCurved);
      ctx.font = "600 12px " + MONO;
      ctx.fillStyle = PAL.inkMuted;
      ctx.textAlign = "center"; ctx.textBaseline = "top";
      ctx.fillText("accuracy " + ML.fmt(acc * 100, 0) + "%", w / 2, T.oy + T.h + 6);
    }

    return { draw: draw, staticDraw: function (ctx, w, h) { draw(ctx, w, h, 6300); } };
  }

  /* ------------------------------------------------------------------ */
  /* Scene 4 — the network: a 2-3-1 diagram, edges track real weights    */
  /* ------------------------------------------------------------------ */
  function makeNetworkScene() {
    var ds = ML.datasets.twoClusters({ seed: 7, n: 40, sep: 1.5, spread: 1.5 });
    var lr = 0.25;
    var stepsPerFrame = 8;
    var MAX_STEPS = 900;

    function freshModel() {
      return ML.MLP({ sizes: [2, 3, 1], act: "tanh", outAct: "sigmoid", seed: 7 });
    }
    var model = freshModel();
    var cursor = 0;

    function advance(steps) {
      for (var i = 0; i < steps; i++) {
        var pt = ds.points[cursor % ds.points.length];
        model.trainStep(pt, pt.label, lr);
        cursor++;
        if (cursor >= MAX_STEPS) { model = freshModel(); cursor = 0; }
      }
    }

    function nodeLabel(layer, j) {
      if (layer === 0) return "x" + (j + 1);
      if (layer === 1) return "h" + (j + 1);
      return "\u0177"; // ŷ
    }

    function render(ctx, w, h) {
      ctx.clearRect(0, 0, w, h);
      var sizes = model.sizes; // [2, 3, 1]
      var colX = [w * 0.18, w * 0.5, w * 0.82];
      var top = 26, bottom = 22;
      var cols = [];
      for (var l = 0; l < sizes.length; l++) {
        var n = sizes[l], arr = [];
        var avail = h - top - bottom;
        for (var j = 0; j < n; j++) arr.push({ x: colX[l], y: top + (j + 0.5) * (avail / n) });
        cols.push(arr);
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

      // Edges: thickness and colour come straight from the trained weights.
      for (var l2 = 0; l2 < model.layers.length; l2++) {
        var W2 = model.layers[l2].W;
        var from = cols[l2], to = cols[l2 + 1];
        for (var j2 = 0; j2 < W2.length; j2++) {
          for (var i2 = 0; i2 < W2[j2].length; i2++) {
            var wgt = W2[j2][i2];
            ctx.strokeStyle = wgt >= 0 ? PAL.classA : PAL.classB;
            ctx.lineWidth = 0.6 + 4.2 * (Math.abs(wgt) / maxW);
            ctx.globalAlpha = 0.75;
            ctx.beginPath();
            ctx.moveTo(from[i2].x, from[i2].y);
            ctx.lineTo(to[j2].x, to[j2].y);
            ctx.stroke();
          }
        }
      }
      ctx.globalAlpha = 1;

      // Nodes.
      var r = 12;
      for (var l3 = 0; l3 < cols.length; l3++) {
        for (var j3 = 0; j3 < cols[l3].length; j3++) {
          var node = cols[l3][j3];
          ctx.beginPath();
          ctx.arc(node.x, node.y, r, 0, TWO_PI);
          ctx.fillStyle = PAL.surface;
          ctx.fill();
          ctx.lineWidth = 1.2;
          ctx.strokeStyle = PAL.line;
          ctx.stroke();
          ctx.font = "600 10px " + MONO;
          ctx.fillStyle = PAL.ink;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(nodeLabel(l3, j3), node.x, node.y + 0.5);
        }
      }

      // Column captions + a live loss readout (evidence it really is training).
      ctx.font = "10px " + MONO;
      ctx.fillStyle = PAL.inkMuted;
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText("input", colX[0], 4);
      ctx.fillText("hidden", colX[1], 4);
      ctx.fillText("output", colX[2], 4);

      ctx.textAlign = "right";
      ctx.textBaseline = "bottom";
      ctx.fillText("loss " + ML.fmt(model.lossOn(ds.points), 3), w - 4, h - 4);
    }

    return {
      draw: function (ctx, w, h) {
        advance(stepsPerFrame);
        render(ctx, w, h);
      },
      staticDraw: function (ctx, w, h) {
        model = freshModel();
        cursor = 0;
        advance(240);
        render(ctx, w, h);
      },
    };
  }

  /* ------------------------------------------------------------------ */
  /* Controller: sizing, one shared loop, IO, reduced motion             */
  /* ------------------------------------------------------------------ */
  function main() {
    readPalette();
    var reduced = reducedMotion();

    var makers = {
      "play-node": makeNodeScene,
      "play-learning": makeLearningScene,
      "play-xor": makeXorScene,
      "play-network": makeNetworkScene,
    };

    var entries = [];
    for (var id in makers) {
      if (!Object.prototype.hasOwnProperty.call(makers, id)) continue;
      var canvas = document.getElementById(id);
      if (!canvas) continue;
      entries.push({ id: id, canvas: canvas, scene: makers[id](), ctx: null, w: 0, h: 0, visible: true });
    }
    if (!entries.length) return;

    function fit(entry) {
      var rect = entry.canvas.getBoundingClientRect();
      var w = Math.max(1, rect.width);
      var h = Math.max(1, rect.height);
      var dpr = window.devicePixelRatio || 1;
      var bw = Math.max(1, Math.round(w * dpr));
      var bh = Math.max(1, Math.round(h * dpr));
      if (entry.canvas.width !== bw || entry.canvas.height !== bh) {
        entry.canvas.width = bw;
        entry.canvas.height = bh;
      }
      var ctx = entry.canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      entry.ctx = ctx;
      entry.w = w;
      entry.h = h;
    }
    function fitAll() {
      for (var i = 0; i < entries.length; i++) fit(entries[i]);
    }

    var startTime = 0;
    var rafId = 0;
    var running = false;
    var FRAME_MS = 1000 / 30;
    var lastTick = 0;
    var deltas = [];

    function renderStatic() {
      for (var i = 0; i < entries.length; i++) {
        var e = entries[i];
        fit(e);
        e.scene.staticDraw(e.ctx, e.w, e.h);
      }
    }

    function tick(now) {
      if (document.hidden || reduced) { running = false; return; }
      if (!lastTick) lastTick = now;
      if (now - lastTick < FRAME_MS) { rafId = requestAnimationFrame(tick); return; }
      lastTick = now;
      if (!startTime) startTime = now;
      var t = now - startTime;

      var d0 = performance.now();
      for (var i = 0; i < entries.length; i++) {
        var e = entries[i];
        if (e.visible) e.scene.draw(e.ctx, e.w, e.h, t);
      }
      var d1 = performance.now();
      deltas.push(d1 - d0);
      if (deltas.length > 60) deltas.shift();

      rafId = requestAnimationFrame(tick);
    }

    function start() {
      if (running) return;
      running = true;
      lastTick = 0;
      rafId = requestAnimationFrame(tick);
    }
    function stop() {
      running = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = 0; }
    }

    function frameCostAvg() {
      if (!deltas.length) return 0;
      var s = 0;
      for (var i = 0; i < deltas.length; i++) s += deltas[i];
      return s / deltas.length;
    }

    window.__playState = function () {
      return {
        running: running,
        reduced: reduced,
        reducedMotion: reducedMotion(),
        frameCostAvgMs: frameCostAvg(),
        frames: deltas.length,
        visible: entries.map(function (e) { return e.id + ":" + e.visible; }),
      };
    };

    // Pause canvases that scroll out of view.
    if ("IntersectionObserver" in window) {
      var io = new IntersectionObserver(function (changes) {
        for (var i = 0; i < changes.length; i++) {
          var c = changes[i];
          for (var j = 0; j < entries.length; j++) {
            if (entries[j].canvas === c.target) entries[j].visible = c.isIntersecting;
          }
        }
      }, { rootMargin: "0px" });
      for (var k = 0; k < entries.length; k++) io.observe(entries[k].canvas);
    } else {
      for (var f = 0; f < entries.length; f++) entries[f].visible = true;
    }

    document.addEventListener("visibilitychange", function () {
      if (document.hidden) stop();
      else if (!reduced) start();
    });

    var mq = window.matchMedia ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
    if (mq && mq.addEventListener) {
      mq.addEventListener("change", function (ev) {
        reduced = ev.matches;
        if (reduced) { stop(); fitAll(); renderStatic(); }
        else start();
      });
    }

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(function () {
        resizeTimer = null;
        fitAll();
        if (reduced) renderStatic();
      }, 120);
    });

    fitAll();
    if (reduced) renderStatic();
    else start();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", main);
  } else {
    main();
  }
})();
