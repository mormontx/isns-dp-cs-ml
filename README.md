# From one node to a network

A small, self-contained teaching site for the new IB DP Computer Science Theme A,
topic **A4 — Machine Learning**. It was built for a live interview demonstration at
ISNS, but it is written to last as a classroom resource afterwards.

**The one-sentence thesis:** machine learning is not a black box — a computational
node is a *hypothesis*, training is an *experiment*, loss is a *measurement*, XOR is
a *falsification*, and a hidden layer is a *revised model*.

The site needs no internet connection, no framework, no build step, and no installs.
It is plain HTML, CSS, and JavaScript.

---

## How to view it locally

The simplest way: **double-click `index.html`** and it opens in your browser. Every
page links to the others by relative path, so the whole site works straight off the
disk (`file://`).

If your browser blocks something (some schools restrict `file://` pages), serve the
folder instead:

```bash
cd isns-dp-cs-ml
python3 -m http.server 8000
```

Then open <http://localhost:8000/>.

---

## How to publish to GitHub Pages

1. Create a repository on GitHub (for example `dp-cs-ml`). Public is easiest for
   Pages; a private repo needs GitHub Pro for Pages.
2. From this folder, run:

   ```bash
   git init
   git add .
   git commit -m "ISNS DP CS A4 Machine Learning teaching site"
   git branch -M main
   git remote add origin https://github.com/<you>/<repo>.git
   git push -u origin main
   ```

3. On GitHub, open the repository **Settings → Pages**. Under **Build and
   deployment**, set **Source** to **GitHub Actions**.

That is the whole setup: the included `.github/workflows/pages.yml` workflow deploys
the site automatically every time you push to `main`. After a minute or two the site
is live at:

```
https://<you>.github.io/<repo>/
```

The `.nojekyll` file tells GitHub Pages to serve the files exactly as they are,
without running Jekyll. The `_review/` folder holds verification screenshots, is
excluded from the published site automatically, and can be deleted freely.

---

## File map

| File | What it is for |
| --- | --- |
| `index.html` | The landing page and the map of the whole teaching sequence. |
| `assets/css/site.css` | The single shared stylesheet: design tokens, layout, and every shared component the sim pages use. |
| `assets/js/mlkit.js` | The shared maths and canvas-plotting library. No dependencies; a classic script that exposes a global `ML`. |
| `assets/js/sim-node.js` | The plain script for sim 1 (`node.html`). |
| `assets/js/sim-learning.js` | The plain script for sim 2 (`learning.html`). |
| `assets/js/sim-xor.js` | The plain script for sim 3 (`xor.html`). |
| `assets/js/sim-network.js` | The plain script for sim 4 (`network.html`). |
| `node.html` | **Sim 1 — The node**: a single computational node. Move the weights and bias and watch the decision boundary. |
| `learning.html` | **Sim 2 — The experiment**: gradient descent and the loss curve, including the reproducible high-learning-rate failure. |
| `xor.html` | **Sim 3 — The falsification**: XOR, with a single node and a hidden layer side by side. |
| `network.html` | **Sim 4 — The network**: a small network with a step-by-step forward pass and a held-out control. |
| `science.html` | **The science**: the Group 4 justification essay, the variables tables, and what would make this bad science. |
| `interview.html` | **The runbook**: the five-minute click order, the ninety-second fallback, likely questions, and what not to say. |
| `print.html` | The A4 one-pager for printing or saving as PDF. |
| `tools/` | Headless numeric checks (`selftest.js`, `selftest-node-learning.js`, `selftest-xor-network.js`); see "Verifying the maths". |
| `.github/workflows/pages.yml` | The GitHub Actions workflow that auto-deploys on push to `main`. |
| `.nojekyll` | Stops GitHub Pages from running Jekyll over the files. |
| `README.md` | This file. |

Each simulation page loads `mlkit.js` and its own `sim-*.js`; the teaching pages
(`science.html`, `interview.html`, `print.html`) follow the same header, footer, and
shared classes.

---

## Verifying the maths

The numerics are tested headlessly, not eyeballed. The maths in `mlkit.js` runs
against three small harnesses in `tools/` using the bundled Node runtime. From the
site folder, run:

```bash
/Users/tugcanyildirim/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/node/bin/node tools/selftest.js
/Users/tugcanyildirim/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/node/bin/node tools/selftest-node-learning.js
/Users/tugcanyildirim/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/node/bin/node tools/selftest-xor-network.js
```

What each harness proves:

- `selftest.js` gradient-checks every backprop weight against finite differences, so
  the learning maths is not merely plausible.
- `selftest-node-learning.js` shows that the high-learning-rate failure is real and
  reproducible.
- `selftest-xor-network.js` shows that the single node genuinely cannot do XOR while
  the hidden layer genuinely can, and that overfitting emerges from the data rather
  than being faked.

---

## What this is not

This site does not claim any assessment weightings, mark bands, paper structures, or
syllabus outcomes. The topic reference (Theme A, A4 Machine Learning, first
assessment 2027) should be checked against the current published guide, and the
simulations demonstrate mechanism on small synthetic datasets rather than
performance claims.

---

## Before the interview — checklist

- [ ] Open `index.html` by double-clicking and click **every** link — confirm the
      whole site works with no internet connection.
- [ ] Test on the exact machine and browser you will present from.
- [ ] Narrow the browser window (or use a phone) to check the layout at about 380 px
      wide — the layout must stay usable on a small screen.
- [ ] Make a fallback: open `print.html`, then **File → Print → Save as PDF**.
      Keep that PDF on a USB stick and in cloud storage.
- [ ] Check the projector or screen resolution and the browser zoom level
      (Ctrl/Cmd + or −) before the room fills up.
- [ ] Quit anything that can pop up notifications over your demo (mail, chat,
      calendar alerts).
- [ ] Rehearse the click order from `interview.html` once on the actual machine.

---

## Before the interview — fill these in

The site is honest about what it does not know, so four placeholders are left for
you to complete before the interview:

1. `interview.html` contains three `[[...]]` placeholders — what you are moving
   towards, your IA example, and your DP experience. All three must be replaced with
   real evidence before the interview.
2. `print.html` contains the placeholder URL `https://USERNAME.github.io/isns-dp-cs-ml/`,
   which must be replaced with the real published URL (or deleted if printing
   locally).

---

## What to say (the Group 4 framing)

Group 4 sciences run the same loop: **model → prediction → measurement → conclusion**.
Machine learning belongs inside that loop, not outside it.

A computational node is the model — a weighted sum plus a bias through a
nonlinearity. Training is the experiment that tests the model against data. The loss
function is the instrument reading. Gradient descent is the method. Overfitting is a
confound. And XOR is a falsification: when a single node cannot learn it, that result
tells you the *model class* was wrong, not the data. Adding a hidden layer is the
revised model that survives the test.

That is what "computation as a science" means here: computation is not a bag of
tricks, it is a method for proposing models and testing them against evidence.
