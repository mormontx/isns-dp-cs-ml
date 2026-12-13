/**
 * sim-learning.js — Simulation 2 of 4: learning as experiment.
 *
 * Classic script (no ES modules, no dependencies). Load it AFTER mlkit.js:
 *   <script src="assets/js/mlkit.js"></script>
 *   <script src="assets/js/sim-learning.js"></script>
 *
 * It exposes `window.SimLearning` whose pure functions — most importantly
 * `train(config)` — run with no DOM present, so a Node self-test can require the
 * same file and simulate the training loop headlessly. All randomness is seeded
 * (dataset seed 7, perceptron seed 1 by default); there is no Math.random().
 *
 * DOM wiring lives only inside `init()`, called on DOMContentLoaded, and no-ops
 * if the expected elements are absent.
 */
(function (ML) {
  "use strict";

  var DEFAULTS = {
    seed: 1,          // perceptron initialisation seed
    lr: 0.10,         // learning rate (default tuned: reaches >= 0.90 within 200 epochs)
    datasetSeed: 7,   // twoClusters seed
    n: 240,           // dataset size
    // Deliberately overlapping, rescaled blobs. More overlap than the default
    // (sep/spread ratio 1.78 vs 1.88) makes the task genuinely harder, and the
    // small absolute scale makes the per-epoch gradient small so convergence is
    // something you can actually watch: lr 0.10 first reaches 0.90 at epoch 75.
    sep: 0.16,
    spread: 0.09,
    extent: [-0.5, 0.5],
    epochsPerFrame: 2,
    maxEpochs: 2000,  // training stops automatically here
  };

  var DATASET_SEED = DEFAULTS.datasetSeed;
  var CROSS_THRESHOLD = 0.90;

  /* ====================================================================== */
  /* Pure logic (no DOM)                                                    */
  /* ====================================================================== */

  function normalizeConfig(o) {
    var c = o || {};
    return {
      seed: c.seed != null ? c.seed : DEFAULTS.seed,
      lr: c.lr != null ? c.lr : DEFAULTS.lr,
      datasetSeed: c.datasetSeed != null ? c.datasetSeed : DEFAULTS.datasetSeed,
      epochs: c.epochs != null ? c.epochs : 200,
      n: c.n != null ? c.n : DEFAULTS.n,
      sep: c.sep != null ? c.sep : DEFAULTS.sep,
      spread: c.spread != null ? c.spread : DEFAULTS.spread,
    };
  }

  function makeDataset(seed, sep, spread) {
    return ML.datasets.twoClusters({
      seed: seed != null ? seed : DEFAULTS.datasetSeed,
      n: DEFAULTS.n,
      sep: sep != null ? sep : DEFAULTS.sep,
      spread: spread != null ? spread : DEFAULTS.spread,
    });
  }

  function makeModel(seed) {
    return ML.Perceptron({ nIn: 2, act: "sigmoid", seed: seed != null ? seed : DEFAULTS.seed });
  }

  /**
   * Run the full training loop headlessly.
   * Returns { config, losses, accs, finalLoss, finalAcc, crossed090 }.
   * losses[i]/accs[i] correspond to epoch i+1; crossed090 is the 1-based epoch at
   * which accuracy first reached >= 0.90 (or -1 if it never did).
   */
  function train(o) {
    var c = normalizeConfig(o);
    var data = makeDataset(c.datasetSeed, c.sep, c.spread);
    var p = makeModel(c.seed);
    var losses = [];
    var accs = [];
    var crossed = -1;
    for (var e = 0; e < c.epochs; e++) {
      var r = p.trainEpoch(data.points, c.lr);
      losses.push(r.loss);
      accs.push(r.acc);
      if (crossed === -1 && r.acc >= CROSS_THRESHOLD) crossed = e + 1;
    }
    return {
      config: c,
      losses: losses,
      accs: accs,
      finalLoss: losses.length ? losses[losses.length - 1] : NaN,
      finalAcc: accs.length ? accs[accs.length - 1] : p.accuracy(data.points),
      crossed090: crossed,
    };
  }

  /** Largest relative deviation of a loss above the running minimum so far. */
  function maxRelativeIncrease(losses) {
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

  /* ====================================================================== */
  /* DOM wiring (browser only, no-ops if elements are missing)              */
  /* ====================================================================== */

  function init() {
    var canvas = document.getElementById("learn-canvas");
    var lossCanvas = document.getElementById("loss-canvas");
    var readout = document.getElementById("learn-readout");
    var btnTrain = document.getElementById("btn-train");
    var btnPause = document.getElementById("btn-pause");
    var btnStep = document.getElementById("btn-step");
    var btnReset = document.getElementById("btn-reset");
    var lrInput = document.getElementById("learn-lr");
    var epfInput = document.getElementById("learn-epf");
    var lrValue = document.getElementById("learn-lr-value");
    var epfValue = document.getElementById("learn-epf-value");

    if (!canvas || !lossCanvas || !readout || !btnTrain || !btnPause || !btnStep || !btnReset || !lrInput || !epfInput) {
      return; // headless / different page: nothing to wire
    }

    var dataset = makeDataset(DATASET_SEED);
    var points = dataset.points;
    var extent = DEFAULTS.extent;

    var model = null;
    var epoch = 0;
    var history = []; // [{ epoch, loss, acc }, ...] — index 0 is the pre-training state
    var running = false;
    var rafId = null;
    var reducedMotion = false;

    if (window.matchMedia) {
      var mq = window.matchMedia("(prefers-reduced-motion: reduce)");
      reducedMotion = mq.matches;
      var mqHandler = function (e) { reducedMotion = e.matches; };
      if (mq.addEventListener) mq.addEventListener("change", mqHandler);
      else if (mq.addListener) mq.addListener(mqHandler);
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
        accent: v("--accent", "#0f6f66"),
      };
    }

    function currentLr() { return parseFloat(lrInput.value); }
    function currentEpf() { return Math.max(1, parseInt(epfInput.value, 10) || 1); }

    function resetRun() {
      stopLoop();
      model = makeModel(DEFAULTS.seed);
      epoch = 0;
      history = [{ epoch: 0, loss: model.lossOn(points), acc: model.accuracy(points) }];
      running = false;
      updateButtons();
      render();
    }

    function stepOne() {
      if (!model || epoch >= DEFAULTS.maxEpochs) return;
      var r = model.trainEpoch(points, currentLr());
      epoch++;
      history.push({ epoch: epoch, loss: r.loss, acc: r.acc });
    }

    function stopLoop() {
      running = false;
      if (rafId) { cancelAnimationFrame(rafId); rafId = null; }
    }

    function startTraining() {
      if (running || !model || epoch >= DEFAULTS.maxEpochs) return;
      running = true;
      updateButtons();
      if (reducedMotion) {
        // No auto-animation: compute and render the final state only.
        while (epoch < DEFAULTS.maxEpochs) stepOne();
        running = false;
        updateButtons();
        render();
        return;
      }
      rafId = requestAnimationFrame(frame);
    }

    function frame() {
      if (!running) return;
      var epf = currentEpf();
      for (var i = 0; i < epf && epoch < DEFAULTS.maxEpochs; i++) stepOne();
      render();
      if (epoch >= DEFAULTS.maxEpochs) {
        stopLoop();
        updateButtons();
        return;
      }
      rafId = requestAnimationFrame(frame);
    }

    function pauseTraining() {
      stopLoop();
      updateButtons();
      render();
    }

    function updateButtons() {
      var atEnd = epoch >= DEFAULTS.maxEpochs;
      btnTrain.disabled = running || atEnd;
      btnPause.disabled = !running;
      btnStep.disabled = running || atEnd;
      // Reset is always available.
    }

    function downsample(arr, max) {
      if (!arr.length || arr.length <= max) return arr;
      var out = [];
      var stride = arr.length / max;
      for (var i = 0; i < arr.length; i += stride) out.push(arr[Math.floor(i)]);
      if (out[out.length - 1] !== arr[arr.length - 1]) out.push(arr[arr.length - 1]);
      return out;
    }

    function renderBoundary() {
      var s = ML.plot.stage(canvas);
      if (s.empty) return;
      var pal = palette();
      ML.plot.clear(s.ctx);
      var fn = function (x, y) { return model.predict([x, y]); };
      s.boundary(fn, { extent: extent, resolution: 110, colorA: pal.classB, colorB: pal.classA, alpha: 0.16 });
      s.scatter(points, { extent: extent, colorA: pal.classA, colorB: pal.classB, radius: 4 });
      s.axes({ extent: extent, xLabel: "x₁", yLabel: "x₂" });
    }

    function renderLoss() {
      var s = ML.plot.stage(lossCanvas);
      if (s.empty) return;
      var pal = palette();
      ML.plot.clear(s.ctx);
      if (history.length) {
        var pts = downsample(history, 600).map(function (h) { return { x: h.epoch, y: h.loss }; });
        s.curve([{ points: pts, color: pal.accent, width: 1.75 }], { xLabel: "epoch", yLabel: "loss" });
      }
    }

    function updateReadout() {
      var last = history.length ? history[history.length - 1] : { epoch: 0, loss: NaN, acc: NaN };
      readout.textContent =
        "epoch = " + last.epoch + "\n" +
        "loss = " + ML.fmt(last.loss, 4) + "\n" +
        "accuracy = " + ML.fmt(last.acc, 4);
    }

    function render() {
      renderBoundary();
      renderLoss();
      updateReadout();
    }

    btnTrain.addEventListener("click", startTraining);
    btnPause.addEventListener("click", pauseTraining);
    btnStep.addEventListener("click", function () { stepOne(); updateButtons(); render(); });
    btnReset.addEventListener("click", resetRun);

    lrInput.addEventListener("input", function () {
      if (lrValue) lrValue.textContent = ML.fmt(parseFloat(lrInput.value), 2);
    });
    epfInput.addEventListener("input", function () {
      if (epfValue) epfValue.textContent = String(currentEpf());
    });

    var resizeTimer = null;
    window.addEventListener("resize", function () {
      if (resizeTimer) clearTimeout(resizeTimer);
      resizeTimer = setTimeout(render, 120);
    });

    resetRun();
  }

  var Sim = {
    DEFAULTS: DEFAULTS,
    DATASET_SEED: DATASET_SEED,
    CROSS_THRESHOLD: CROSS_THRESHOLD,
    normalizeConfig: normalizeConfig,
    makeDataset: makeDataset,
    makeModel: makeModel,
    train: train,
    maxRelativeIncrease: maxRelativeIncrease,
    init: init,
  };

  if (typeof window !== "undefined") {
    window.SimLearning = Sim;
    if (document.readyState === "loading") {
      document.addEventListener("DOMContentLoaded", Sim.init);
    } else {
      Sim.init();
    }
  }
  if (typeof module !== "undefined" && module.exports) module.exports = Sim;
})(typeof ML !== "undefined" ? ML : require("./mlkit.js"));
