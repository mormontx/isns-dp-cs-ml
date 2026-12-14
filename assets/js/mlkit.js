/**
 * mlkit.js — shared numerics and canvas-plotting library for the ISNS DP CS
 * (Topic A4: Machine Learning) teaching site.
 *
 * Classic script (no ES modules, no dependencies, no external URLs). Loading it
 * with <script src="assets/js/mlkit.js"></script> exposes a single global `ML`;
 * under Node the same file sets `module.exports = ML`, guarded at the bottom.
 * It never touches `document`/`window` at load time — those references live only
 * inside plotting functions that are called from a browser.
 *
 * All randomness is seeded through ML.rng (mulberry32), so a teacher can always
 * say "same seed => same result". There is no Math.random() anywhere in this file.
 *
 * Public API
 * ----------
 *   ML.VERSION                                string
 *   ML.rng(seed)                              -> () => float in [0, 1)
 *   ML.fmt(x, dp)                             fixed-decimal string
 *   ML.clamp(x, lo, hi)                       clamp to [lo, hi]
 *
 *   ML.datasets.twoClusters(opts)             -> { points, extent, name }
 *   ML.datasets.xor(opts)                     -> { points, extent, name }
 *   ML.datasets.split(dataset, testFraction, seed) -> { train, test }
 *
 *   ML.act.sigmoid / relu / tanh / step       activation functions
 *   ML.act.d(name, z)                         derivative of the named activation
 *   ML.act.list                               ["sigmoid", "relu", "tanh", "step"]
 *
 *   ML.loss.bce / bcePrime / zeroOne / mse / msePrime
 *
 *   ML.Perceptron({nIn, act, seed})           a single computational node
 *   ML.MLP({sizes, act, outAct, seed})        a small feed-forward network
 *
 *   ML.plot.clear(ctx)
 *   ML.plot.stage(canvas, opts)               -> { ctx, w, h, dpr, ...helpers }
 *   ML.plot.scatter(s, points, opts)
 *   ML.plot.boundary(s, predictFn, opts)
 *   ML.plot.axes(s, opts)
 *   ML.plot.curve(s, series, opts)
 *   ML.plot.gridPredict(predictFn, resolution, extent)   pure-JS helper (testable)
 *   ML.plot.transform(s, extent, pad)                    fill-the-box data<->pixel map
 *
 * Both Perceptron and MLP expose `gradients(points)` (the mean gradient of
 * lossOn w.r.t. every weight and bias) so the self-test can verify backprop
 * against central finite differences.
 */
"use strict";

/* ========================================================================== */
/* Version, tiny utilities                                                    */
/* ========================================================================== */

const VERSION = "1.0.0";

/**
 * mulberry32 — a tiny deterministic PRNG. Same seed => identical sequence.
 * Returns a function that yields floats in [0, 1).
 */
function rng(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Standard-normal sample from a seeded RNG (Box–Muller transform). */
function gaussian(rand) {
  let u = 0;
  let v = 0;
  while (u <= 0) u = rand(); // rand() is in [0,1); avoid log(0)
  while (v <= 0) v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Fixed-decimal string. ML.fmt(0.12345, 3) === "0.123". */
function fmt(x, dp) {
  if (dp == null) dp = 3;
  if (typeof x !== "number" || !isFinite(x)) return String(x);
  const f = Math.pow(10, dp);
  // Round-trip through an integer multiple first so 0.12345 -> "0.123" exactly
  // and float wobble (e.g. 1.005) does not leak through toFixed().
  return (Math.round(x * f) / f).toFixed(dp);
}

function clamp(x, lo, hi) {
  return x < lo ? lo : (x > hi ? hi : x);
}

/* ========================================================================== */
/* Datasets                                                                   */
/* ========================================================================== */

const datasets = {
  /**
   * Two gaussian blobs, linearly separable-ish.
   *
   * Exact distribution: n points total, the first floor(n/2) labelled 0 and
   * the rest labelled 1. Class 0 points are drawn from
   *     x ~ N(-sep/2, spread^2),  y ~ N(-sep/2, spread^2)
   * and class 1 points from
   *     x ~ N(+sep/2, spread^2),  y ~ N(+sep/2, spread^2)
   * with x and y independent and each coordinate produced by the Box–Muller
   * transform of ML.rng(seed). The two centres are therefore the diagonal
   * corners of a square of side `sep`; the blobs overlap a little at the
   * default spread, so the boundary is a straight line "up the middle".
   */
  twoClusters(opts) {
    const o = opts || {};
    const seed = o.seed != null ? o.seed : 7;
    const n = o.n != null ? o.n : 240;
    const sep = o.sep != null ? o.sep : 1.6;
    const spread = o.spread != null ? o.spread : 0.85;
    const rand = rng(seed);
    const points = [];
    const half = Math.floor(n / 2);
    for (let i = 0; i < n; i++) {
      const label = i < half ? 0 : 1;
      const cx = label === 0 ? -sep / 2 : sep / 2;
      const cy = label === 0 ? -sep / 2 : sep / 2;
      points.push({
        x: cx + gaussian(rand) * spread,
        y: cy + gaussian(rand) * spread,
        label,
      });
    }
    return { points, extent: [-3.4, 3.4], name: "two clusters" };
  },

  /**
   * XOR on the four corners of a unit square, with gaussian jitter.
   *
   * Exact distribution: n points total, n/4 at each corner (+-0.5, +-0.5).
   * A point's label is the XOR of the signs of its coordinates:
   *     label = (x > 0) XOR (y > 0)
   * so corners (+,+) and (-,-) are class 0 while (+,-) and (-,+) are class 1.
   * Each coordinate is the corner value plus N(0, noise^2) jitter (Box–Muller).
   * The two classes therefore alternate around the square, which no single
   * straight line can separate — this is the falsification dataset.
   */
  xor(opts) {
    const o = opts || {};
    const seed = o.seed != null ? o.seed : 11;
    const n = o.n != null ? o.n : 320;
    const noise = o.noise != null ? o.noise : 0.18;
    const rand = rng(seed);
    const corners = [
      { cx: -0.5, cy: -0.5, label: 0 },
      { cx: 0.5, cy: 0.5, label: 0 },
      { cx: -0.5, cy: 0.5, label: 1 },
      { cx: 0.5, cy: -0.5, label: 1 },
    ];
    const points = [];
    for (let i = 0; i < n; i++) {
      const c = corners[i % 4];
      points.push({
        x: c.cx + gaussian(rand) * noise,
        y: c.cy + gaussian(rand) * noise,
        label: c.label,
      });
    }
    return { points, extent: [-1.6, 1.6], name: "XOR" };
  },

  /**
   * Random but seeded partition of a dataset's points into train/test subsets.
   * A Fisher–Yates shuffle over the index list (driven by ML.rng(seed)) is
   * applied, then the first round(n * testFraction) indices become the test set.
   * The returned subsets share the dataset's extent and name.
   */
  split(dataset, testFraction, seed) {
    const frac = testFraction != null ? testFraction : 0.3;
    const s = seed != null ? seed : 3;
    const rand = rng(s);
    const n = dataset.points.length;
    const idx = new Array(n);
    for (let i = 0; i < n; i++) idx[i] = i;
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const tmp = idx[i];
      idx[i] = idx[j];
      idx[j] = tmp;
    }
    const testN = Math.round(n * frac);
    const isTest = new Array(n).fill(false);
    for (let i = 0; i < testN; i++) isTest[idx[i]] = true;
    const train = [];
    const test = [];
    for (let i = 0; i < n; i++) {
      (isTest[i] ? test : train).push(dataset.points[i]);
    }
    const meta = { extent: dataset.extent, name: dataset.name };
    return {
      train: Object.assign({}, meta, { points: train }),
      test: Object.assign({}, meta, { points: test }),
    };
  },
};

/* ========================================================================== */
/* Activations and their derivatives                                          */
/* ========================================================================== */

function sigmoid(z) {
  return 1 / (1 + Math.exp(-z));
}

function relu(z) {
  return z > 0 ? z : 0;
}

function tanhAct(z) {
  return Math.tanh(z);
}

function step(z) {
  return z >= 0 ? 1 : 0;
}

function actDerivative(name, z) {
  if (name === "sigmoid") {
    const s = sigmoid(z);
    return s * (1 - s);
  }
  if (name === "relu") return z > 0 ? 1 : 0;
  if (name === "tanh") {
    const t = Math.tanh(z);
    return 1 - t * t;
  }
  if (name === "step") return 0; // derivative is 0 wherever it is defined
  throw new Error("Unknown activation: " + name);
}

function applyAct(name, z) {
  if (name === "sigmoid") return sigmoid(z);
  if (name === "relu") return relu(z);
  if (name === "tanh") return tanhAct(z);
  if (name === "step") return step(z);
  throw new Error("Unknown activation: " + name);
}

const act = {
  list: ["sigmoid", "relu", "tanh", "step"],
  sigmoid,
  relu,
  tanh: tanhAct,
  step,
  d: actDerivative,
};

/* ========================================================================== */
/* Losses                                                                     */
/* ========================================================================== */

const loss = {
  /** Binary cross-entropy, clamped so log(0) never occurs. Always finite. */
  bce(yhat, y) {
    const p = clamp(yhat, 1e-12, 1 - 1e-12);
    return -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
  },

  /** d/d(yhat) of BCE: (yhat - y) / (yhat * (1 - yhat)). */
  bcePrime(yhat, y) {
    const p = clamp(yhat, 1e-12, 1 - 1e-12);
    return (p - y) / (p * (1 - p));
  },

  /** 0/1 misclassification using threshold 0.5. */
  zeroOne(yhat, y) {
    return (yhat >= 0.5 ? 1 : 0) === y ? 0 : 1;
  },

  mse(yhat, y) {
    const d = yhat - y;
    return d * d;
  },

  msePrime(yhat, y) {
    return 2 * (yhat - y);
  },
};

/* ========================================================================== */
/* Helpers shared by the models                                               */
/* ========================================================================== */

/** Accept either a vector [x0, x1, ...] or a { x, y, label } point object. */
function toVec(x) {
  if (Array.isArray(x) || ArrayBuffer.isView(x)) return x;
  if (x && typeof x === "object") {
    if (Array.isArray(x.x)) return x.x;
    if (typeof x.x === "number" && typeof x.y === "number") return [x.x, x.y];
  }
  return x;
}

/* ========================================================================== */
/* Perceptron — a single computational node                                   */
/* ========================================================================== */

/**
 * ML.Perceptron({ nIn = 2, act = "sigmoid", seed = 1 })
 *
 * A single node: z = w·x + b, out = act(z), predict = (out >= 0.5). Weights are
 * initialised uniformly in +-0.5 scaled by 1/fan-in (symmetric break, never all
 * zero). `gradients(points)` returns the mean gradient of lossOn so the
 * self-test can verify the backprop against finite differences.
 */
function Perceptron(opts) {
  const o = opts || {};
  const nIn = o.nIn != null ? o.nIn : 2;
  const actName = o.act || "sigmoid";
  const rand = rng(o.seed != null ? o.seed : 1);

  const scale = 0.5 / Math.max(1, nIn);
  let w = new Array(nIn);
  for (let i = 0; i < nIn; i++) w[i] = (rand() * 2 - 1) * scale;
  let b = (rand() * 2 - 1) * scale;

  function forward(x) {
    const v = toVec(x);
    let z = b;
    for (let i = 0; i < nIn; i++) z += w[i] * v[i];
    return z;
  }

  function out(x) {
    return applyAct(actName, forward(x));
  }

  function predict(x) {
    return out(x) >= 0.5 ? 1 : 0;
  }

  function lossOn(points) {
    let total = 0;
    for (let i = 0; i < points.length; i++) total += loss.bce(out(points[i]), points[i].label);
    return points.length ? total / points.length : 0;
  }

  function accuracy(points) {
    if (!points.length) return 1;
    let correct = 0;
    for (let i = 0; i < points.length; i++) if (predict(points[i]) === points[i].label) correct++;
    return correct / points.length;
  }

  /** Mean gradient of lossOn w.r.t. [w0, w1, ..., b]. */
  function gradients(points) {
    const gw = new Array(nIn).fill(0);
    let gb = 0;
    for (let i = 0; i < points.length; i++) {
      const v = toVec(points[i]);
      const z = forward(v);
      const a = applyAct(actName, z);
      const delta = loss.bcePrime(a, points[i].label) * actDerivative(actName, z);
      for (let k = 0; k < nIn; k++) gw[k] += delta * v[k];
      gb += delta;
    }
    const N = points.length || 1;
    for (let k = 0; k < nIn; k++) gw[k] /= N;
    gb /= N;
    return { w: gw, b: gb };
  }

  /** One full pass, online SGD, fixed order. Returns mean loss and accuracy. */
  function trainEpoch(points, lr) {
    let total = 0;
    for (let i = 0; i < points.length; i++) {
      const v = toVec(points[i]);
      const z = forward(v);
      const a = applyAct(actName, z);
      total += loss.bce(a, points[i].label);
      const delta = loss.bcePrime(a, points[i].label) * actDerivative(actName, z);
      for (let k = 0; k < nIn; k++) w[k] -= lr * delta * v[k];
      b -= lr * delta;
    }
    return { loss: points.length ? total / points.length : 0, acc: accuracy(points) };
  }

  function weightsArray() {
    const out = new Array(nIn + 1);
    for (let k = 0; k < nIn; k++) out[k] = w[k];
    out[nIn] = b;
    return out;
  }

  return {
    get w() { return w; },
    set w(v) { w = v; },
    get b() { return b; },
    set b(v) { b = v; },
    act: actName,
    forward,
    predict,
    out,
    lossOn,
    accuracy,
    gradients,
    trainEpoch,
    weightsArray,
  };
}

/* ========================================================================== */
/* MLP — a small feed-forward network                                         */
/* ========================================================================== */

/**
 * ML.MLP({ sizes = [2, 4, 1], act = "tanh", outAct = "sigmoid", seed = 2 })
 *
 * A fully-connected feed-forward network. Hidden layers use `act`; the final
 * layer uses `outAct` (sigmoid) with binary cross-entropy. Weights are
 * initialised uniformly in +-0.5 * sqrt(1/fan-in) — symmetric break, never all
 * zero, so XOR can be learned. Backprop is exact (it is gradient-checked in
 * tools/selftest.js). `gradients(points)` returns the mean gradient of lossOn
 * structured like `layers`: [ { W, b }, ... ].
 */
function MLP(opts) {
  const o = opts || {};
  const sizes = (o.sizes || [2, 4, 1]).slice();
  const actName = o.act || "tanh";
  const outActName = o.outAct || "sigmoid";
  const rand = rng(o.seed != null ? o.seed : 2);

  const layers = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const nIn = sizes[l];
    const nOut = sizes[l + 1];
    const scale = 0.5 * Math.sqrt(1 / Math.max(1, nIn));
    const W = [];
    for (let j = 0; j < nOut; j++) {
      const row = new Array(nIn);
      for (let i = 0; i < nIn; i++) row[i] = (rand() * 2 - 1) * scale;
      W.push(row);
    }
    const b = new Array(nOut);
    for (let j = 0; j < nOut; j++) b[j] = (rand() * 2 - 1) * scale;
    layers.push({ W, b });
  }

  function forwardPass(x) {
    let a = toVec(x).slice();
    const zs = [];
    const acts = [a];
    for (let l = 0; l < layers.length; l++) {
      const W = layers[l].W;
      const b = layers[l].b;
      const z = new Array(W.length);
      for (let j = 0; j < W.length; j++) {
        let s = b[j];
        const row = W[j];
        for (let i = 0; i < a.length; i++) s += row[i] * a[i];
        z[j] = s;
      }
      const afn = l === layers.length - 1 ? outActName : actName;
      a = new Array(z.length);
      for (let j = 0; j < z.length; j++) a[j] = applyAct(afn, z[j]);
      zs.push(z);
      acts.push(a);
    }
    return { zs, acts, output: acts[acts.length - 1] };
  }

  function out(x) {
    const r = forwardPass(x).output;
    return r.length === 1 ? r[0] : r;
  }

  function predict(x) {
    return out(x) >= 0.5 ? 1 : 0;
  }

  function lossOn(points) {
    let total = 0;
    for (let i = 0; i < points.length; i++) total += loss.bce(out(points[i]), points[i].label);
    return points.length ? total / points.length : 0;
  }

  function accuracy(points) {
    if (!points.length) return 1;
    let correct = 0;
    for (let i = 0; i < points.length; i++) if (predict(points[i]) === points[i].label) correct++;
    return correct / points.length;
  }

  /** Forward + exact backprop for a single example. Returns { loss, grads }. */
  function lossAndGrad(x, y) {
    const fwd = forwardPass(x);
    const zs = fwd.zs;
    const acts = fwd.acts;
    const aOut = fwd.output;
    const L = layers.length;

    const grads = [];
    for (let l = 0; l < L; l++) {
      grads.push({
        W: layers[l].W.map((row) => new Array(row.length).fill(0)),
        b: new Array(layers[l].b.length).fill(0),
      });
    }

    // Output layer delta: dL/dz = dL/da * da/dz. For BCE + sigmoid this is a - y.
    let delta = new Array(aOut.length);
    for (let j = 0; j < aOut.length; j++) {
      const dLda = loss.bcePrime(aOut[j], y);
      const dadz = actDerivative(outActName, zs[L - 1][j]);
      delta[j] = dLda * dadz;
    }
    for (let j = 0; j < delta.length; j++) {
      grads[L - 1].b[j] = delta[j];
      const prevAct = acts[L - 1];
      const row = grads[L - 1].W[j];
      for (let i = 0; i < row.length; i++) row[i] = delta[j] * prevAct[i];
    }

    // Propagate back through the hidden layers.
    for (let l = L - 2; l >= 0; l--) {
      const nextW = layers[l + 1].W;
      const prevDelta = delta;
      const nOut = layers[l].W.length;
      delta = new Array(nOut);
      for (let j = 0; j < nOut; j++) {
        let s = 0;
        for (let k = 0; k < prevDelta.length; k++) s += nextW[k][j] * prevDelta[k];
        delta[j] = s * actDerivative(actName, zs[l][j]);
      }
      for (let j = 0; j < nOut; j++) {
        grads[l].b[j] = delta[j];
        const prevAct = acts[l];
        const row = grads[l].W[j];
        for (let i = 0; i < row.length; i++) row[i] = delta[j] * prevAct[i];
      }
    }

    return { loss: loss.bce(aOut[0], y), grads };
  }

  /** Mean gradient of lossOn, structured like `layers`. */
  function gradients(points) {
    const L = layers.length;
    const total = [];
    for (let l = 0; l < L; l++) {
      total.push({
        W: layers[l].W.map((row) => new Array(row.length).fill(0)),
        b: new Array(layers[l].b.length).fill(0),
      });
    }
    for (let p = 0; p < points.length; p++) {
      const g = lossAndGrad(points[p], points[p].label).grads;
      for (let l = 0; l < L; l++) {
        for (let j = 0; j < total[l].b.length; j++) total[l].b[j] += g[l].b[j];
        for (let j = 0; j < total[l].W.length; j++) {
          for (let i = 0; i < total[l].W[j].length; i++) total[l].W[j][i] += g[l].W[j][i];
        }
      }
    }
    const N = points.length || 1;
    for (let l = 0; l < L; l++) {
      for (let j = 0; j < total[l].b.length; j++) total[l].b[j] /= N;
      for (let j = 0; j < total[l].W.length; j++) {
        for (let i = 0; i < total[l].W[j].length; i++) total[l].W[j][i] /= N;
      }
    }
    return total;
  }

  /** Forward + backprop + update. Returns the loss on that example. */
  function trainStep(x, y, lr) {
    const r = lossAndGrad(x, y);
    const g = r.grads;
    for (let l = 0; l < layers.length; l++) {
      const L = layers[l];
      const gl = g[l];
      for (let j = 0; j < L.b.length; j++) L.b[j] -= lr * gl.b[j];
      for (let j = 0; j < L.W.length; j++) {
        const row = L.W[j];
        const grow = gl.W[j];
        for (let i = 0; i < row.length; i++) row[i] -= lr * grow[i];
      }
    }
    return r.loss;
  }

  function trainEpoch(points, lr) {
    let total = 0;
    for (let i = 0; i < points.length; i++) total += trainStep(points[i], points[i].label, lr);
    return { loss: points.length ? total / points.length : 0, acc: accuracy(points) };
  }

  return { sizes, act: actName, outAct: outActName, layers, out, predict, lossOn, accuracy, gradients, trainStep, trainEpoch };
}

/* ========================================================================== */
/* Plotting                                                                   */
/* ========================================================================== */

const CSS_VARS = {
  "--class-a": "#1f5fa8",
  "--class-b": "#a8341f",
  "--accent": "#0f6f66",
  "--ink": "#14181c",
  "--line": "#dcd8cf",
  "--accent-2": "#a8541b",
  "--surface": "#ffffff",
};

/** Read a CSS custom property at draw time, with a hard-coded fallback. */
function cssColor(name) {
  const fallback = CSS_VARS[name];
  try {
    if (typeof document !== "undefined" && document.documentElement && typeof getComputedStyle === "function") {
      const v = getComputedStyle(document.documentElement).getPropertyValue(name);
      if (v && v.trim()) return v.trim();
    }
  } catch (e) {
    /* headless / no DOM: use fallback */
  }
  return fallback;
}

function clear(ctx) {
  if (!ctx) return;
  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  ctx.restore();
}

/**
 * Prepare a canvas for retina drawing. Sizes the backing store to the canvas's
 * CSS box times devicePixelRatio and sets the transform so all later drawing
 * uses CSS pixels. Returns a bundle { ctx, w, h, dpr, empty } with helper
 * methods bound to it. Never throws on a zero-sized canvas: it returns an
 * `empty` bundle whose draw helpers are no-ops.
 */
function stage(canvas, opts) {
  const o = opts || {};
  let dpr = o.dpr != null ? o.dpr : (typeof window !== "undefined" && window.devicePixelRatio) || 1;
  if (!(dpr > 0) || !isFinite(dpr)) dpr = 1;

  let cssW = 0;
  let cssH = 0;
  if (canvas) {
    if (typeof canvas.getBoundingClientRect === "function") {
      try {
        const r = canvas.getBoundingClientRect();
        cssW = r.width || canvas.clientWidth || 0;
        cssH = r.height || canvas.clientHeight || 0;
      } catch (e) {
        cssW = canvas.clientWidth || 0;
        cssH = canvas.clientHeight || 0;
      }
    } else {
      cssW = canvas.clientWidth || 0;
      cssH = canvas.clientHeight || 0;
    }
  }

  const w = cssW;
  const h = cssH;
  const empty = !(w > 0 && h > 0);
  let ctx = null;

  if (!empty && canvas) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    try {
      ctx = canvas.getContext("2d");
    } catch (e) {
      ctx = null;
    }
    if (ctx) ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  const s = { ctx, w, h, dpr, empty };
  s.clear = function () { return clear(ctx); };
  s.scatter = function (points, o2) { return scatter(s, points, o2); };
  s.boundary = function (predictFn, o2) { return boundary(s, predictFn, o2); };
  s.axes = function (o2) { return axes(s, o2); };
  s.curve = function (series, o2) { return curve(s, series, o2); };
  return s;
}

/**
 * Map a square data extent [lo, hi] x [lo, hi] onto the plot rectangle of the
 * canvas. X and Y are scaled independently so the plot fills the box — no
 * letterboxing — while a small margin is reserved for the axis labels drawn by
 * axes(). `pad` overrides those margins (the label-free story figure passes all
 * zeros). The inverse dataX/dataY methods let pointer hit-testing recover the
 * exact data coordinates a forward X/Y placed at a pixel, so a click on a drawn
 * dot always selects that dot.
 */
function plotTransform(s, extent, pad) {
  const p = pad || {};
  const lo = extent[0];
  const hi = extent[1];
  const span = (hi - lo) || 1;
  const padL = p.left != null ? p.left : 48;
  const padR = p.right != null ? p.right : 14;
  const padT = p.top != null ? p.top : 14;
  const padB = p.bottom != null ? p.bottom : 36;
  const pw = Math.max(1, s.w - padL - padR);
  const ph = Math.max(1, s.h - padT - padB);
  const scaleX = pw / span;
  const scaleY = ph / span;
  return {
    X: function (x) { return padL + (x - lo) * scaleX; },
    Y: function (y) { return padT + (hi - y) * scaleY; },
    dataX: function (px) { return lo + (px - padL) / scaleX; },
    dataY: function (py) { return hi - (py - padT) / scaleY; },
    ox: padL,
    oy: padT,
    pw: pw,
    ph: ph,
    scaleX: scaleX,
    scaleY: scaleY,
  };
}

function scatter(s, points, opts) {
  if (!s || s.empty || !s.ctx) return;
  const o = opts || {};
  const extent = o.extent || [-1, 1];
  const radius = o.radius != null ? o.radius : 4;
  const colorA = o.colorA || cssColor("--class-a");
  const colorB = o.colorB || cssColor("--class-b");
  const strokeColor = o.strokeColor || cssColor("--surface");
  const strokeWidth = o.strokeWidth != null ? o.strokeWidth : 1;
  const ctx = s.ctx;
  const T = plotTransform(s, extent, o.pad);
  for (let i = 0; i < points.length; i++) {
    const p = points[i];
    ctx.fillStyle = p.label === 1 ? colorB : colorA;
    ctx.beginPath();
    ctx.arc(T.X(p.x), T.Y(p.y), radius, 0, Math.PI * 2);
    ctx.fill();
    // A thin stroke in the surface colour separates each point from the tinted
    // class regions behind it, so points stay visible on the shaded boundary.
    ctx.strokeStyle = strokeColor;
    ctx.lineWidth = strokeWidth;
    ctx.stroke();
  }
}

/**
 * Pure-JS grid evaluator (no canvas), factored out so the self-test can time it.
 * predictFn(x, y) -> 0|1. Returns a Float32Array of 0/1 sampled at the centre
 * of each cell of a resolution x resolution grid over the square extent.
 */
function gridPredict(predictFn, resolution, extent) {
  const res = resolution != null ? resolution : 120;
  const ext = extent || [-1, 1];
  const lo = ext[0];
  const hi = ext[1];
  const step = (hi - lo) / res;
  const out = new Float32Array(res * res);
  let k = 0;
  for (let iy = 0; iy < res; iy++) {
    const y = lo + (iy + 0.5) * step;
    for (let ix = 0; ix < res; ix++) {
      const x = lo + (ix + 0.5) * step;
      out[k++] = predictFn(x, y) ? 1 : 0;
    }
  }
  return out;
}

/** Shade the two predicted half-regions and (optionally) draw the contour. */
function boundary(s, predictFn, opts) {
  if (!s || s.empty || !s.ctx) return;
  const o = opts || {};
  const extent = o.extent || [-1, 1];
  const resolution = o.resolution != null ? o.resolution : 120;
  const colorA = o.colorA || o.color || cssColor("--accent");
  const colorB = o.colorB != null ? o.colorB : null; // optional: shade the other class too
  const alpha = o.alpha != null ? o.alpha : 0.18;
  const doLine = o.line !== false;
  const ctx = s.ctx;

  const lo = extent[0];
  const hi = extent[1];
  const step = (hi - lo) / resolution;
  const T = plotTransform(s, extent, o.pad);
  const grid = gridPredict(predictFn, resolution, extent);

  // Fill the class-1 region in one path (cheap: a single fill call).
  ctx.beginPath();
  for (let iy = 0; iy < resolution; iy++) {
    for (let ix = 0; ix < resolution; ix++) {
      if (grid[iy * resolution + ix] === 1) {
        const x0 = lo + ix * step;
        const y0 = lo + iy * step;
        ctx.rect(T.X(x0), T.Y(y0 + step), T.X(x0 + step) - T.X(x0), T.Y(y0) - T.Y(y0 + step));
      }
    }
  }
  ctx.globalAlpha = alpha;
  ctx.fillStyle = colorA;
  ctx.fill();
  ctx.globalAlpha = 1;

  // Optional: fill the class-0 region with a second colour.
  if (colorB) {
    ctx.beginPath();
    for (let iy = 0; iy < resolution; iy++) {
      for (let ix = 0; ix < resolution; ix++) {
        if (grid[iy * resolution + ix] === 0) {
          const x0 = lo + ix * step;
          const y0 = lo + iy * step;
          ctx.rect(T.X(x0), T.Y(y0 + step), T.X(x0 + step) - T.X(x0), T.Y(y0) - T.Y(y0 + step));
        }
      }
    }
    ctx.globalAlpha = alpha;
    ctx.fillStyle = colorB;
    ctx.fill();
    ctx.globalAlpha = 1;
  }

  // Contour: draw cell edges where the class changes (blocky marching outline).
  if (doLine) {
    const get = function (ix, iy) {
      if (ix < 0 || iy < 0 || ix >= resolution || iy >= resolution) return -1;
      return grid[iy * resolution + ix];
    };
    ctx.beginPath();
    for (let iy = 0; iy < resolution; iy++) {
      for (let ix = 0; ix < resolution; ix++) {
        const c = grid[iy * resolution + ix];
        if (c !== 1) continue;
        const x0 = lo + ix * step;
        const x1 = x0 + step;
        const y0 = lo + iy * step;
        const y1 = y0 + step;
        if (get(ix - 1, iy) !== 1) { ctx.moveTo(T.X(x0), T.Y(y1)); ctx.lineTo(T.X(x0), T.Y(y0)); }
        if (get(ix + 1, iy) !== 1) { ctx.moveTo(T.X(x1), T.Y(y1)); ctx.lineTo(T.X(x1), T.Y(y0)); }
        if (get(ix, iy - 1) !== 1) { ctx.moveTo(T.X(x0), T.Y(y0)); ctx.lineTo(T.X(x1), T.Y(y0)); }
        if (get(ix, iy + 1) !== 1) { ctx.moveTo(T.X(x0), T.Y(y1)); ctx.lineTo(T.X(x1), T.Y(y1)); }
      }
    }
    ctx.strokeStyle = colorA;
    ctx.lineWidth = 1.25;
    ctx.stroke();
  }
}

/** "Nice" tick positions in linear space (approx targetCount of them). */
function niceTicks(min, max, targetCount) {
  targetCount = targetCount || 6;
  const span = max - min;
  if (!(span > 0) || !isFinite(span)) return [min];
  const raw = span / Math.max(1, targetCount - 1);
  const mag = Math.pow(10, Math.floor(Math.log(raw) / Math.LN10));
  const norm = raw / mag;
  let step;
  if (norm < 1.5) step = 1 * mag;
  else if (norm < 3.5) step = 2 * mag;
  else if (norm < 7.5) step = 5 * mag;
  else step = 10 * mag;
  const start = Math.ceil(min / step - 1e-9) * step;
  const out = [];
  for (let t = start; t <= max + step * 1e-6; t += step) out.push(t);
  return out;
}

function tickLabel(t, step) {
  if (Math.abs(t) < step * 1e-9) return "0";
  const dp = step >= 1 ? 0 : (step >= 0.1 ? 1 : 2);
  let s = fmt(t, dp);
  if (s.indexOf(".") !== -1) s = s.replace(/\.?0+$/, "");
  if (s === "-0") s = "0";
  return s;
}

/** Draw square axes, grid, ticks and labels for the data extent. */
function axes(s, opts) {
  if (!s || s.empty || !s.ctx) return;
  const o = opts || {};
  const extent = o.extent || [-1, 1];
  const xLabel = o.xLabel != null ? o.xLabel : "x₁";
  const yLabel = o.yLabel != null ? o.yLabel : "x₂";
  const showGrid = o.grid !== false;
  const ctx = s.ctx;
  const T = plotTransform(s, extent, o.pad);
  const lo = extent[0];
  const hi = extent[1];
  const ink = cssColor("--ink");
  const lineColor = cssColor("--line");

  ctx.strokeStyle = ink;
  ctx.lineWidth = 1;
  ctx.strokeRect(T.ox, T.oy, T.pw, T.ph);

  const ticks = niceTicks(lo, hi, 6);
  const stepGuess = ticks.length > 1 ? (ticks[1] - ticks[0]) : (hi - lo);

  ctx.font = "11px -apple-system, system-ui, 'Segoe UI', sans-serif";
  ctx.fillStyle = ink;

  for (let i = 0; i < ticks.length; i++) {
    const t = ticks[i];
    if (showGrid) {
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(T.X(t), T.Y(lo));
      ctx.lineTo(T.X(t), T.Y(hi));
      ctx.moveTo(T.X(lo), T.Y(t));
      ctx.lineTo(T.X(hi), T.Y(t));
      ctx.stroke();
    }
    // x tick label
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(tickLabel(t, stepGuess), T.X(t), T.oy + T.ph + 6);
    // y tick label
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(tickLabel(t, stepGuess), T.ox - 6, T.Y(t));
  }

  // axis titles
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(xLabel, T.ox + T.pw / 2, T.oy + T.ph + 28);

  ctx.save();
  ctx.translate(T.ox - 30, T.oy + T.ph / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.textAlign = "center";
  ctx.textBaseline = "alphabetic";
  ctx.fillText(yLabel, 0, 0);
  ctx.restore();
}

/** Powers of ten for a log axis. */
function logTicks(yMin, yMax) {
  const lo = Math.floor(Math.log10(Math.max(yMin, 1e-12)));
  const hi = Math.ceil(Math.log10(Math.max(yMax, 1e-12)));
  const out = [];
  for (let e = lo; e <= hi; e++) out.push(Math.pow(10, e));
  return out;
}

/**
 * Line chart for training-loss curves.
 * series: [ { points: [{x,y}, ...], color, width, dashed, label } ]
 */
function curve(s, series, opts) {
  if (!s || s.empty || !s.ctx) return;
  const o = opts || {};
  const ctx = s.ctx;
  const logY = o.logY === true;

  const flat = [];
  for (let i = 0; i < series.length; i++) {
    const pts = series[i] && series[i].points;
    if (pts) for (let j = 0; j < pts.length; j++) flat.push(pts[j]);
  }
  if (!flat.length) return;

  const xys = flat.map((p) => (logY ? (p.y > 0 ? p.y : 1e-12) : p.y));
  let xMin = o.xMin != null ? o.xMin : flat[0].x;
  let xMax = o.xMax != null ? o.xMax : flat[0].x;
  let yMin = o.yMin != null ? o.yMin : xys[0];
  let yMax = o.yMax != null ? o.yMax : xys[0];
  for (let i = 0; i < flat.length; i++) {
    if (o.xMin == null) { if (flat[i].x < xMin) xMin = flat[i].x; if (flat[i].x > xMax) xMax = flat[i].x; }
    if (o.yMin == null) { if (xys[i] < yMin) yMin = xys[i]; if (xys[i] > yMax) yMax = xys[i]; }
  }
  if (xMin === xMax) xMax = xMin + 1;
  if (yMin === yMax) yMax = yMin + 1;

  const toY = logY ? function (y) { return Math.log10(Math.max(y, 1e-12)); } : function (y) { return y; };
  const lyMin = toY(yMin);
  let lyMax = toY(yMax);
  if (lyMin === lyMax) lyMax = lyMin + 1;

  const mL = 48;
  const mR = 14;
  const mT = 14;
  const mB = 36;
  const pw = s.w - mL - mR;
  const ph = s.h - mT - mB;
  if (pw <= 0 || ph <= 0) return;

  const X = function (x) { return mL + (x - xMin) / (xMax - xMin) * pw; };
  const Y = function (y) { return mT + ph - (toY(y) - lyMin) / (lyMax - lyMin) * ph; };

  const ink = cssColor("--ink");
  const lineColor = cssColor("--line");

  ctx.strokeStyle = lineColor;
  ctx.lineWidth = 1;
  ctx.strokeRect(mL, mT, pw, ph);

  ctx.font = "11px -apple-system, system-ui, 'Segoe UI', sans-serif";
  ctx.fillStyle = ink;

  const xticks = niceTicks(xMin, xMax, 6);
  const xstep = xticks.length > 1 ? xticks[1] - xticks[0] : (xMax - xMin);
  for (let i = 0; i < xticks.length; i++) {
    const t = xticks[i];
    ctx.beginPath();
    ctx.moveTo(X(t), mT);
    ctx.lineTo(X(t), mT + ph);
    ctx.stroke();
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(tickLabel(t, xstep), X(t), mT + ph + 6);
  }

  const yticks = logY ? logTicks(yMin, yMax) : niceTicks(lyMin, lyMax, 5);
  for (let i = 0; i < yticks.length; i++) {
    const t = yticks[i];
    const ypix = Y(t);
    ctx.beginPath();
    ctx.moveTo(mL, ypix);
    ctx.lineTo(mL + pw, ypix);
    ctx.stroke();
    ctx.textAlign = "right";
    ctx.textBaseline = "middle";
    ctx.fillText(logY ? fmtExponent(t) : tickLabel(t, yticks.length > 1 ? yticks[1] - yticks[0] : 1), mL - 6, ypix);
  }

  if (o.xLabel) {
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(o.xLabel, mL + pw / 2, s.h - 6);
  }
  if (o.yLabel) {
    ctx.save();
    ctx.translate(14, mT + ph / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = "center";
    ctx.textBaseline = "alphabetic";
    ctx.fillText(o.yLabel, 0, 0);
    ctx.restore();
  }

  for (let i = 0; i < series.length; i++) {
    const sr = series[i];
    if (!sr || !sr.points || !sr.points.length) continue;
    ctx.beginPath();
    for (let j = 0; j < sr.points.length; j++) {
      const px = X(sr.points[j].x);
      const py = Y(sr.points[j].y);
      if (j === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.strokeStyle = sr.color || cssColor("--accent");
    ctx.lineWidth = sr.width != null ? sr.width : 1.5;
    if (sr.dashed) ctx.setLineDash([5, 4]);
    else ctx.setLineDash([]);
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

/** Format a power-of-ten tick as "10⁻²" / "1" / "10" style. */
function fmtExponent(t) {
  if (t >= 1 && t < 1000 && t === Math.floor(t)) return String(t);
  const e = Math.round(Math.log10(t));
  return "10" + superscript(e);
}

function superscript(e) {
  const map = { "-": "⁻", "0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹" };
  const s = String(e);
  let out = "";
  for (let i = 0; i < s.length; i++) out += map[s[i]] || s[i];
  return out;
}

const plot = {
  clear,
  stage,
  scatter,
  boundary,
  axes,
  curve,
  gridPredict,
  transform: plotTransform,
};

/* ========================================================================== */
/* Assemble the single global `ML` and (under Node) export it.               */
/* ========================================================================== */

var ML = {
  VERSION,
  rng,
  fmt,
  clamp,
  datasets,
  act,
  loss,
  Perceptron,
  MLP,
  plot,
};

if (typeof module !== "undefined" && module.exports) {
  module.exports = ML;
}
