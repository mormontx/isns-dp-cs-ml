"use strict";

/**
 * selftest-node-learning.js — verification harness for sim-node.js and
 * sim-learning.js, run with NO DOM present.
 *
 * Run with the bundled Node:
 *   /Users/tugcanyildirim/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/node/bin/node tools/selftest-node-learning.js
 *
 * Checks (each prints one PASS/FAIL line):
 *   1. node: default prediction is 1 at the class-1 centroid, 0 at class-0.
 *   2. node: raising the bias raises the prediction (monotone across b in [-2, 2]).
 *   3. learning: default config (seed 1, lr 0.10, dataset seed 7, harder
 *      overlapping blobs) first reaches 0.90 accuracy no earlier than epoch 15
 *      and no later than epoch 120, and reaches >= 0.90 within 300 epochs
 *      (prints the crossing epoch).
 *   4. learning: at lr 1.50 the loss sequence has a > 25% increase above the
 *      running minimum and the final accuracy is worse than at lr 0.10.
 *   5. determinism: identical seeds produce identical loss sequences.
 *
 * Exits non-zero if any check fails.
 */

const ML = require("../assets/js/mlkit.js");
const SimNode = require("../assets/js/sim-node.js");
const SimLearning = require("../assets/js/sim-learning.js");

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
/* 1. Node page: default predictions at known class points                    */
/* ------------------------------------------------------------------------- */

check("node default prediction (class-1 centroid -> 1, class-0 centroid -> 0)", function () {
  const points = ML.datasets.twoClusters({ seed: SimNode.DATASET_SEED }).points;
  const c1 = SimNode.probe(points);            // class-1 centroid
  const c0 = SimNode.centroid(points, 0);      // class-0 centroid
  const p1 = SimNode.predict(c1.x, c1.y);
  const p0 = SimNode.predict(c0.x, c0.y);
  assert(p1 === 1, "class-1 centroid predicted " + p1 + " (expected 1) at (" + c1.x.toFixed(3) + ", " + c1.y.toFixed(3) + ")");
  assert(p0 === 0, "class-0 centroid predicted " + p0 + " (expected 0) at (" + c0.x.toFixed(3) + ", " + c0.y.toFixed(3) + ")");
  return "class-1 centroid (" + c1.x.toFixed(3) + ", " + c1.y.toFixed(3) + ") -> 1; class-0 centroid (" + c0.x.toFixed(3) + ", " + c0.y.toFixed(3) + ") -> 0";
});

/* ------------------------------------------------------------------------- */
/* 2. Node page: bias shifts predictions monotonically                       */
/* ------------------------------------------------------------------------- */

check("bias b shifts prediction monotonically across b in [-2, 2]", function () {
  const points = ML.datasets.twoClusters({ seed: SimNode.DATASET_SEED }).points;
  const c1 = SimNode.probe(points);
  const base = SimNode.normalizeState(null); // w1 = 0.80, w2 = -0.60, b = 0, sigmoid

  let prev = -1;
  let first = null;
  let last = null;
  let nonDecreasing = true;
  let flips = 0;

  for (let b = -2; b <= 2.0001; b += 0.1) {
    const st = { w1: base.w1, w2: base.w2, b: b, act: base.act };
    const p = SimNode.predictOf(st, c1.x, c1.y);
    if (prev === -1) first = p;
    if (prev !== -1) {
      if (p < prev) nonDecreasing = false;
      if (p !== prev) flips++;
    }
    prev = p;
    last = p;
  }

  assert(nonDecreasing, "prediction decreased at some point as b rose");
  assert(flips === 1, "expected exactly one 0->1 flip, saw " + flips);
  assert(first === 0 && last === 1, "expected prediction 0 at b=-2 and 1 at b=+2, saw " + first + " and " + last);
  return "prediction " + first + " at b=-2 -> " + last + " at b=+2, " + flips + " monotone flip";
});

/* ------------------------------------------------------------------------- */
/* 3. Learning page: default config converges within 200 epochs              */
/* ------------------------------------------------------------------------- */

check("learning default (lr 0.10) reaches 0.90 between epochs 15 and 120, and >= 0.90 within 300", function () {
  const r = SimLearning.train({ epochs: 300 }); // seed 1, lr 0.10, dataset seed 7
  assert(r.crossed090 !== -1, "never reached 0.90 in " + r.losses.length + " epochs");
  assert(r.crossed090 >= 15, "crossed 0.90 too early at epoch " + r.crossed090 + " (< 15)");
  assert(r.crossed090 <= 120, "crossed 0.90 too late at epoch " + r.crossed090 + " (> 120)");
  assert(r.finalAcc >= 0.90, "final accuracy " + r.finalAcc.toFixed(4) + " (< 0.90)");
  return "crosses 0.90 at epoch " + r.crossed090 + ", final accuracy " + r.finalAcc.toFixed(4);
});

/* ------------------------------------------------------------------------- */
/* 4. Learning page: high learning rate really fails                         */
/* ------------------------------------------------------------------------- */

check("lr 1.50 destabilises (loss jump > 25% and worse final accuracy)", function () {
  const low = SimLearning.train({ lr: 0.10, epochs: 300 });
  const high = SimLearning.train({ lr: 1.50, epochs: 300 });
  const mri = SimLearning.maxRelativeIncrease(high.losses);
  assert(mri > 0.25, "max loss increase above running minimum was " + (mri * 100).toFixed(1) + "% (<= 25%)");
  assert(high.finalAcc < low.finalAcc, "lr 1.50 accuracy " + high.finalAcc.toFixed(4) + " not worse than lr 0.10 accuracy " + low.finalAcc.toFixed(4));
  return "max loss jump " + (mri * 100).toFixed(1) + "% above running min; lr 0.10 acc " + low.finalAcc.toFixed(4) + " vs lr 1.50 acc " + high.finalAcc.toFixed(4);
});

/* ------------------------------------------------------------------------- */
/* 5. Determinism                                                            */
/* ------------------------------------------------------------------------- */

check("determinism (identical seeds -> identical loss sequences)", function () {
  const a = SimLearning.train({ seed: 42, lr: 0.30, epochs: 80 });
  const b = SimLearning.train({ seed: 42, lr: 0.30, epochs: 80 });
  assert(a.losses.length === b.losses.length, "sequence lengths differ");
  assert(JSON.stringify(a.losses) === JSON.stringify(b.losses), "loss sequences diverged for identical seeds");
  return a.losses.length + " losses identical (seed 42, lr 0.30)";
});

/* ------------------------------------------------------------------------- */

console.log("");
if (failed) {
  console.log(failed + " check(s) FAILED");
  process.exit(1);
} else {
  console.log("ALL CHECKS PASSED");
}
