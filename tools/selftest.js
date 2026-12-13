"use strict";

/**
 * selftest.js — verification harness for mlkit.js.
 *
 * Run with the bundled Node:
 *   /Users/tugcanyildirim/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/node/bin/node tools/selftest.js
 *
 * Checks (each prints one PASS/FAIL line):
 *   1. API basics (VERSION, fmt, clamp, act.list).
 *   2. Activation derivatives vs central finite differences (h = 1e-5).
 *   3. Perceptron BCE gradient vs finite differences on lossOn.
 *   4. MLP backprop gradient vs finite differences on lossOn (the critical test).
 *   5. XOR is not linearly separable (perceptron <= 0.9) but a hidden layer
 *      solves it (MLP > 0.95).
 *   6. Determinism: rng(42) sequences and twoClusters({seed:5}) are identical.
 *   7. gridPredict runs a 120x120 grid in under 50ms.
 *
 * Exits non-zero if any check fails.
 */

const ML = require("../assets/js/mlkit.js");

let failed = 0;

function check(name, fn) {
  try {
    const detail = fn();
    console.log("PASS  " + name + (detail ? "  [" + detail + "]" : ""));
  } catch (err) {
    failed++;
    console.log("FAIL  " + name + "  (" + (err && err.message ? err.message : err) + ")");
  }
}

function assert(cond, msg) {
  if (!cond) throw new Error(msg || "assertion failed");
}

/* ------------------------------------------------------------------------- */
/* 1. API basics                                                             */
/* ------------------------------------------------------------------------- */

check("API basics (VERSION, fmt, clamp, act.list)", function () {
  assert(typeof ML.VERSION === "string" && ML.VERSION.length > 0, "VERSION is not a string");
  assert(ML.fmt(0.12345, 3) === "0.123", "fmt(0.12345, 3) === " + JSON.stringify(ML.fmt(0.12345, 3)));
  assert(ML.clamp(5, 0, 1) === 1 && ML.clamp(-1, 0, 1) === 0 && ML.clamp(0.5, 0, 1) === 0.5, "clamp");
  assert(ML.act.list.join(",") === "sigmoid,relu,tanh,step", "act.list = " + ML.act.list.join(","));
  return ML.VERSION;
});

/* ------------------------------------------------------------------------- */
/* 2. Activation derivatives vs central finite differences                   */
/* ------------------------------------------------------------------------- */

check("activation derivatives vs central finite difference", function () {
  const rand = ML.rng(20240101);
  const h = 1e-5;
  let maxErr = 0;
  for (const name of ML.act.list) {
    for (let i = 0; i < 20; i++) {
      let z = -3 + 6 * rand();
      // relu/step are non-differentiable at z = 0; keep clear of the kink so
      // the finite difference is well defined.
      if (Math.abs(z) < 0.05) z += 0.1 * (z >= 0 ? 1 : -1);
      const fd = (ML.act[name](z + h) - ML.act[name](z - h)) / (2 * h);
      const analytic = ML.act.d(name, z);
      const err = Math.abs(fd - analytic);
      if (err > maxErr) maxErr = err;
      if (err > 1e-4) {
        throw new Error(name + " derivative mismatch at z=" + z + ": fd=" + fd + " analytic=" + analytic + " err=" + err);
      }
    }
  }
  return "maxErr=" + maxErr.toExponential(3);
});

/* ------------------------------------------------------------------------- */
/* 3. Perceptron gradient check                                              */
/* ------------------------------------------------------------------------- */

check("Perceptron BCE gradient (finite diff on lossOn)", function () {
  const points = ML.datasets.twoClusters({ n: 40, seed: 9 }).points;
  const p = ML.Perceptron({ nIn: 2, act: "sigmoid", seed: 123 });
  const g = p.gradients(points);
  const h = 1e-5;
  const cases = [
    { name: "w0", grad: g.w[0], get: () => p.w[0], set: (v) => { p.w[0] = v; } },
    { name: "w1", grad: g.w[1], get: () => p.w[1], set: (v) => { p.w[1] = v; } },
    { name: "b", grad: g.b, get: () => p.b, set: (v) => { p.b = v; } },
  ];
  let maxErr = 0;
  for (const c of cases) {
    const orig = c.get();
    c.set(orig + h);
    const lp = p.lossOn(points);
    c.set(orig - h);
    const lm = p.lossOn(points);
    c.set(orig);
    const fd = (lp - lm) / (2 * h);
    const err = Math.abs(fd - c.grad);
    maxErr = Math.max(maxErr, err);
    if (err > 1e-4) {
      throw new Error(c.name + ": fd=" + fd + " analytic=" + c.grad + " err=" + err);
    }
  }
  return "maxErr=" + maxErr.toExponential(3);
});

/* ------------------------------------------------------------------------- */
/* 4. MLP backprop gradient check (critical)                                 */
/* ------------------------------------------------------------------------- */

check("MLP backprop gradient (finite diff on lossOn)", function () {
  const points = ML.datasets.twoClusters({ n:40, seed: 9 }).points;
  const m = ML.MLP({ sizes: [2, 3, 1], act: "tanh", seed: 99 });
  const g = m.gradients(points);
  const h = 1e-5;
  let maxErr = 0;
  let n = 0;
  for (let l = 0; l < m.layers.length; l++) {
    const layer = m.layers[l];
    const gl = g[l];
    for (let j = 0; j < layer.b.length; j++) {
      const orig = layer.b[j];
      layer.b[j] = orig + h;
      const lp = m.lossOn(points);
      layer.b[j] = orig - h;
      const lm = m.lossOn(points);
      layer.b[j] = orig;
      const fd = (lp - lm) / (2 * h);
      const err = Math.abs(fd - gl.b[j]);
      maxErr = Math.max(maxErr, err);
      n++;
      if (err > 2e-4) {
        throw new Error("layer " + l + " b[" + j + "]: fd=" + fd + " analytic=" + gl.b[j] + " err=" + err);
      }
    }
    for (let j = 0; j < layer.W.length; j++) {
      for (let i = 0; i < layer.W[j].length; i++) {
        const orig = layer.W[j][i];
        layer.W[j][i] = orig + h;
        const lp = m.lossOn(points);
        layer.W[j][i] = orig - h;
        const lm = m.lossOn(points);
        layer.W[j][i] = orig;
        const fd = (lp - lm) / (2 * h);
        const err = Math.abs(fd - gl.W[j][i]);
        maxErr = Math.max(maxErr, err);
        n++;
        if (err > 2e-4) {
          throw new Error("layer " + l + " W[" + j + "][" + i + "]: fd=" + fd + " analytic=" + gl.W[j][i] + " err=" + err);
        }
      }
    }
  }
  return "params=" + n + " maxErr=" + maxErr.toExponential(3);
});

/* ------------------------------------------------------------------------- */
/* 5. XOR: falsification of the single node, success of the network          */
/* ------------------------------------------------------------------------- */

check("XOR: perceptron <= 0.9, MLP > 0.95", function () {
  const data = ML.datasets.xor().points;
  let perMax = 0;
  const seeds = [1, 2, 3, 4, 5];
  for (const seed of seeds) {
    const p = ML.Perceptron({ nIn: 2, act: "sigmoid", seed });
    for (let e = 0; e < 400; e++) p.trainEpoch(data, 0.5);
    const acc = p.accuracy(data);
    if (acc > perMax) perMax = acc;
  }
  // Note on the learning rate: tanh + sigmoid + binary cross-entropy on XOR has
  // a saddle point at "always output the class prior (0.5)". At lr >= ~0.1 the
  // output bias races to that saddle in a single epoch before the hidden units
  // can break symmetry, and the network collapses to 50% accuracy. lr = 0.05 is
  // safely below the edge (worst accuracy over 20 seeds is ~0.9875).
  const mlp = ML.MLP({ sizes: [2, 4, 1], act: "tanh", seed: 2 });
  for (let e = 0; e < 1500; e++) mlp.trainEpoch(data, 0.05);
  const mlpAcc = mlp.accuracy(data);
  assert(perMax <= 0.9, "perceptron reached " + perMax.toFixed(4) + " (> 0.9): XOR would be linearly separable");
  assert(mlpAcc > 0.95, "MLP reached only " + mlpAcc.toFixed(4) + " (<= 0.95)");
  return "perceptronMax=" + perMax.toFixed(4) + " mlpAcc=" + mlpAcc.toFixed(4);
});

/* ------------------------------------------------------------------------- */
/* 6. Determinism                                                            */
/* ------------------------------------------------------------------------- */

check("determinism (rng(42) + twoClusters({seed:5}))", function () {
  const a = ML.rng(42);
  const b = ML.rng(42);
  for (let i = 0; i < 100; i++) {
    assert(a() === b(), "rng(42) sequences diverged at index " + i);
  }
  const d1 = ML.datasets.twoClusters({ seed: 5 });
  const d2 = ML.datasets.twoClusters({ seed: 5 });
  assert(d1.points.length === d2.points.length, "point counts differ");
  for (let i = 0; i < d1.points.length; i++) {
    const p1 = d1.points[i];
    const p2 = d2.points[i];
    assert(p1.x === p2.x && p1.y === p2.y && p1.label === p2.label, "point " + i + " differs");
  }
  return "rng ok, " + d1.points.length + " points identical";
});

/* ------------------------------------------------------------------------- */
/* 7. Timing: gridPredict                                                   */
/* ------------------------------------------------------------------------- */

check("gridPredict 120x120 under 50ms", function () {
  const mlp = ML.MLP({ sizes: [2, 4, 1], act: "tanh", seed: 1 });
  const fn = function (x, y) { return mlp.predict([x, y]); };
  const t0 = Date.now();
  const grid = ML.plot.gridPredict(fn, 120, [-1, 1]);
  const dt = Date.now() - t0;
  assert(grid.length === 120 * 120, "grid length " + grid.length);
  assert(dt < 50, "gridPredict took " + dt + "ms (>= 50)");
  return dt + "ms, " + grid.length + " cells";
});

/* ------------------------------------------------------------------------- */

console.log("");
if (failed) {
  console.log(failed + " check(s) FAILED");
  process.exit(1);
} else {
  console.log("ALL CHECKS PASSED");
}
