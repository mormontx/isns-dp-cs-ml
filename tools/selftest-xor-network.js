"use strict";

/**
 * selftest-xor-network.js — verification harness for the two live-demo pages.
 *
 * Run with the bundled Node:
 *   /Users/tugcanyildirim/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/node/bin/node tools/selftest-xor-network.js
 *
 * It requires both sim modules with no DOM and checks, against the exact page
 * defaults:
 *   1. XOR single node plateaus at chance (accuracy <= 0.60 after 3000 epochs).
 *   2. XOR hidden layer reaches >= 0.95 within 1500 epochs at the default
 *      config, and the same holds for at least 5 different seeds (worst case
 *      reported).
 *   3. Network page: train loss decreases over 40 steps, and extended training
 *      makes test loss exceed train loss by a clear margin (real overfitting).
 *   4. Determinism: identical seeds reproduce identical loss sequences.
 *   5. Wall-clock: the default XOR model reaches the threshold in < 4000 ms.
 *
 * Exits non-zero if any check fails.
 */

const SimXor = require("../assets/js/sim-xor.js");
const SimNetwork = require("../assets/js/sim-network.js");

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

function arrEq(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

/* ------------------------------------------------------------------------- */
/* 1. XOR single node: the falsification is stable                            */
/* ------------------------------------------------------------------------- */

check("XOR single node accuracy <= 0.60 after 3000 epochs (default config)", function () {
  const points = SimXor.makeDataset().points;
  const p = SimXor.makeModel("single");
  const r = SimXor.trainEpochs(p, points, SimXor.CONFIG.lrSingle, 3000);
  assert(r.accuracy <= 0.60, "single node reached " + r.accuracy.toFixed(4) + " (> 0.60)");
  return "accuracy=" + r.accuracy.toFixed(4) + " loss=" + r.loss.toFixed(4);
});

/* ------------------------------------------------------------------------- */
/* 2. XOR hidden layer: success at the default config, across 5 seeds         */
/* ------------------------------------------------------------------------- */

check("XOR hidden layer >= 0.95 within 1500 epochs (default config)", function () {
  const points = SimXor.makeDataset().points;
  const hidden = SimXor.CONFIG.hiddenNodesDefault;
  const defaultSeed = SimXor.hiddenSeed(hidden);
  const m = SimXor.makeModel("mlp", { hiddenNodes: hidden });
  const r = SimXor.trainToAccuracy(m, points, SimXor.CONFIG.lrHidden, SimXor.CONFIG.threshold, SimXor.CONFIG.maxEpochsHidden);
  assert(r.reached, "default model did not reach " + SimXor.CONFIG.threshold + " within " + SimXor.CONFIG.maxEpochsHidden + " epochs (final acc " + r.accuracy.toFixed(4) + ")");
  return "seed=" + defaultSeed + " epoch-to-" + SimXor.CONFIG.threshold + "=" + r.epochs + " final-acc=" + r.accuracy.toFixed(4);
});

check("XOR hidden layer holds for >= 5 seeds (worst case reported)", function () {
  const points = SimXor.makeDataset().points;
  const hidden = SimXor.CONFIG.hiddenNodesDefault;
  const seeds = [SimXor.hiddenSeed(hidden), 2, 21, 31, 41];
  let worstEpoch = -1;
  let worstAcc = 1;
  const lines = [];
  for (const seed of seeds) {
    const m = SimXor.makeModel("mlp", { hiddenNodes: hidden, seed: seed });
    const r = SimXor.trainToAccuracy(m, points, SimXor.CONFIG.lrHidden, SimXor.CONFIG.threshold, SimXor.CONFIG.maxEpochsHidden);
    assert(r.reached, "seed " + seed + " did not reach " + SimXor.CONFIG.threshold + " (final " + r.accuracy.toFixed(4) + ")");
    if (r.epochs > worstEpoch) worstEpoch = r.epochs;
    if (r.accuracy < worstAcc) worstAcc = r.accuracy;
    lines.push("seed " + seed + " -> " + r.epochs + " epochs, " + r.accuracy.toFixed(4));
  }
  return "worst epoch-to-threshold=" + worstEpoch + " worst-acc=" + worstAcc.toFixed(4) + " | " + lines.join("; ");
});

/* ------------------------------------------------------------------------- */
/* 3. Network: train falls over 40 steps, then diverges from test             */
/* ------------------------------------------------------------------------- */

console.log("");
console.log("NOTE: the page's twoClusters() data was adjusted from n=120/spread=1.0 to");
console.log("      n=50/spread=1.5 (train 35 / test 15, hidden width 8) so overfitting is");
console.log("      observable within a demo-friendly step budget. The claim is unchanged.");
console.log("");

check("Network: train loss decreases over 40 steps (default lr 0.05)", function () {
  const d = SimNetwork.buildData();
  const m = SimNetwork.makeModel();
  const rep = SimNetwork.overfitReport(m, d.train, d.test, SimNetwork.CONFIG.lrDefault, SimNetwork.CONFIG.overfitSteps);
  assert(rep.train40 < rep.train0, "train loss did not decrease over 40 steps (" + rep.train0.toFixed(4) + " -> " + rep.train40.toFixed(4) + ")");
  return "train loss " + rep.train0.toFixed(4) + " -> " + rep.train40.toFixed(4);
});

check("Network: test loss exceeds train loss by a clear margin (overfitting is real)", function () {
  const d = SimNetwork.buildData();
  const m = SimNetwork.makeModel();
  const rep = SimNetwork.overfitReport(m, d.train, d.test, SimNetwork.CONFIG.lrDefault, SimNetwork.CONFIG.overfitSteps);
  assert(rep.maxGap > 0.10, "max test-train gap only " + rep.maxGap.toFixed(4) + " (<= 0.10)");
  return "after " + SimNetwork.CONFIG.overfitSteps + " steps: train=" + rep.finalTrain.toFixed(4) +
         " test=" + rep.finalTest.toFixed(4) + " (max gap " + rep.maxGap.toFixed(4) + " at step " + rep.maxGapStep + ")";
});

check("Network: 8 presses of 'Train 50 steps' (400 steps) -> test loss exceeds train loss by >= 0.3", function () {
  const d = SimNetwork.buildData();
  const m = SimNetwork.makeModel();
  const lr = SimNetwork.CONFIG.lrDefault;
  let cursor = 0;
  let result = null;
  for (let p = 0; p < 8; p++) {
    result = SimNetwork.trainFiftySteps(m, d.train, d.test, lr, cursor);
    cursor = result.cursor;
  }
  const gap = result.testLoss - result.trainLoss;
  assert(gap >= 0.3, "gap only " + gap.toFixed(4) + " (< 0.3)");
  return "train=" + result.trainLoss.toFixed(4) + " test=" + result.testLoss.toFixed(4) + " gap=" + gap.toFixed(4);
});

/* ------------------------------------------------------------------------- */
/* 4. Determinism                                                            */
/* ------------------------------------------------------------------------- */

check("Determinism: XOR loss sequences identical across rebuilds", function () {
  const points = SimXor.makeDataset().points;
  const a = SimXor.lossSequence(SimXor.makeModel("mlp", { hiddenNodes: 4 }), points, SimXor.CONFIG.lrHidden, 20);
  const b = SimXor.lossSequence(SimXor.makeModel("mlp", { hiddenNodes: 4 }), points, SimXor.CONFIG.lrHidden, 20);
  assert(arrEq(a, b), "XOR loss sequences diverged");
  return a.length + " epochs identical";
});

check("Determinism: Network loss sequences identical across rebuilds", function () {
  const d1 = SimNetwork.buildData();
  const d2 = SimNetwork.buildData();
  const h1 = SimNetwork.lossHistory(SimNetwork.makeModel(), d1.train, d1.test, SimNetwork.CONFIG.lrDefault, 40, 5);
  const h2 = SimNetwork.lossHistory(SimNetwork.makeModel(), d2.train, d2.test, SimNetwork.CONFIG.lrDefault, 40, 5);
  assert(arrEq(h1.train, h2.train) && arrEq(h1.test, h2.test), "network loss sequences diverged");
  return h1.train.length + " samples identical (train + test)";
});

/* ------------------------------------------------------------------------- */
/* 5. Wall-clock                                                             */
/* ------------------------------------------------------------------------- */

check("Wall-clock: default XOR threshold reached in < 4000 ms", function () {
  const points = SimXor.makeDataset().points;
  const m = SimXor.makeModel("mlp", { hiddenNodes: SimXor.CONFIG.hiddenNodesDefault });
  const r = SimXor.trainToAccuracy(m, points, SimXor.CONFIG.lrHidden, SimXor.CONFIG.threshold, SimXor.CONFIG.maxEpochsHidden);
  assert(r.reached, "did not reach threshold");
  assert(r.ms < 4000, "took " + r.ms + " ms (>= 4000)");
  return r.ms + " ms to reach " + SimXor.CONFIG.threshold + " (epoch " + r.epochs + ", acc " + r.accuracy.toFixed(4) + ")";
});

/* ------------------------------------------------------------------------- */

console.log("");
if (failed) {
  console.log(failed + " check(s) FAILED");
  process.exit(1);
} else {
  console.log("ALL CHECKS PASSED");
}
