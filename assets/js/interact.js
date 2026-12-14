/**
 * interact.js — shared drag / visibility / redraw toolkit for the ISNS DP CS
 * (Topic A4: Machine Learning) teaching site.
 *
 * Classic script: no ES modules, no fetch, no dependencies, no Math.random(),
 * works straight from file://. It exposes a single global `window.Interact`.
 *
 *   Interact.enableDrag(canvas, options)
 *   Interact.watchVisibility(el, onVisible, onHidden)
 *   Interact.redraw(fn)
 *   Interact.announce(text)
 *
 * enableDrag options (all callback coordinates are DATA coordinates):
 *   hitTest(x, y)          -> handle id, or null when nothing is hit
 *   onStart(handle, pt)
 *   onMove(handle, pt, e)
 *   onEnd(handle, pt)
 *   toData(clientX, clientY) -> { x, y }        (page supplies this)
 *   cursor(handle)         -> "grab" | "grabbing" | "pointer" | "default"
 *   keyboard.onNudge(handle, dx, dy, shift)     (optional, arrow-key parity)
 */
(function (window, document) {
  "use strict";

  var raf = (window.requestAnimationFrame && window.requestAnimationFrame.bind(window)) ||
    function (cb) { return window.setTimeout(function () { cb(); }, 16); };

  /* ---------------------------------------------------------------------- */
  /* announce — one shared, visually-hidden aria-live region                 */
  /* ---------------------------------------------------------------------- */

  var liveRegion = null;

  function ensureLiveRegion() {
    if (liveRegion && liveRegion.parentNode) return liveRegion;
    liveRegion = document.getElementById("interact-live");
    if (!liveRegion) {
      liveRegion = document.createElement("div");
      liveRegion.id = "interact-live";
      liveRegion.className = "sr-only";
      liveRegion.setAttribute("aria-live", "polite");
      liveRegion.setAttribute("aria-atomic", "true");
      (document.body || document.documentElement).appendChild(liveRegion);
    }
    return liveRegion;
  }

  function announce(text) {
    if (typeof document === "undefined") return;
    var el = ensureLiveRegion();
    if (!el) return;
    // Toggle off/on so an identical message is announced again, not swallowed.
    el.setAttribute("aria-live", "off");
    el.textContent = "";
    void el.offsetWidth; // reflow
    el.setAttribute("aria-live", "polite");
    el.textContent = String(text);
  }

  /* ---------------------------------------------------------------------- */
  /* redraw — requestAnimationFrame-throttled, coalesces calls per frame      */
  /* ---------------------------------------------------------------------- */

  var pendingRedraw = null;
  var redrawScheduled = false;

  function redraw(fn) {
    if (typeof fn !== "function") return;
    pendingRedraw = fn;
    if (redrawScheduled) return;
    redrawScheduled = true;
    raf(function () {
      redrawScheduled = false;
      var f = pendingRedraw;
      pendingRedraw = null;
      if (typeof f === "function") f();
    });
  }

  /* ---------------------------------------------------------------------- */
  /* watchVisibility — IntersectionObserver wrapper with a no-op fallback    */
  /* ---------------------------------------------------------------------- */

  function watchVisibility(el, onVisible, onHidden) {
    if (!el || typeof onVisible !== "function") return function () {};
    if (typeof window.IntersectionObserver === "function") {
      var io = new window.IntersectionObserver(function (entries) {
        for (var i = 0; i < entries.length; i++) {
          var entry = entries[i];
          if (entry.isIntersecting) {
            onVisible(entry);
          } else if (typeof onHidden === "function") {
            onHidden(entry);
          }
        }
      });
      io.observe(el);
      return function () { io.disconnect(); };
    }
    return function () {};
  }

  /* ---------------------------------------------------------------------- */
  /* enableDrag — pointer-event dragging with pointer capture + keyboard     */
  /* ---------------------------------------------------------------------- */

  var bindings = typeof WeakMap === "function" ? new WeakMap() : null;

  function enableDrag(canvas, opts) {
    if (!canvas || typeof canvas.addEventListener !== "function") return function () {};
    opts = opts || {};

    if (bindings && bindings.has(canvas)) {
      var prior = bindings.get(canvas);
      if (typeof prior === "function") prior();
    }

    var toData = (typeof opts.toData === "function")
      ? opts.toData
      : function (cx, cy) { return { x: cx, y: cy }; };
    var hitTest = typeof opts.hitTest === "function" ? opts.hitTest : null;
    var onStart = typeof opts.onStart === "function" ? opts.onStart : null;
    var onMove = typeof opts.onMove === "function" ? opts.onMove : null;
    var onEnd = typeof opts.onEnd === "function" ? opts.onEnd : null;
    var cursorFn = typeof opts.cursor === "function" ? opts.cursor : null;
    var keyboard = opts.keyboard || null;

    var activeHandle = null;
    var activePointerId = null;
    var lastHandle = null;      // last non-null handle — kept for keyboard parity
    var dragging = false;

    // Accessibility: keyboard parity requires a focusable application element.
    if (!canvas.hasAttribute("tabindex")) canvas.setAttribute("tabindex", "0");
    if (!canvas.hasAttribute("role")) canvas.setAttribute("role", "application");
    // The page supplies aria-label; never clobber an existing label.

    // touch-action: pan-y at rest so vertical page scroll keeps working on
    // phones; none only while a drag is in flight.
    canvas.style.touchAction = "pan-y";
    canvas.style.cursor = "default";

    function dataPoint(e) {
      try {
        return toData(e.clientX, e.clientY);
      } catch (err) {
        return { x: e.clientX, y: e.clientY };
      }
    }

    function hit(pt) {
      if (!hitTest) return null;
      var h = null;
      try { h = hitTest(pt.x, pt.y); } catch (err) { h = null; }
      return h == null ? null : h;
    }

    function setHoverCursor(pt) {
      var h = hit(pt);
      if (h != null) lastHandle = h;
      var c = null;
      if (cursorFn) { try { c = cursorFn(h); } catch (err) { c = null; } }
      if (typeof c !== "string" || !c) c = "default";
      canvas.style.cursor = c;
    }

    function onPointerDown(e) {
      if (e.button != null && e.button !== 0) return; // primary button only
      var pt = dataPoint(e);
      var h = hit(pt);
      if (h == null) return;

      activeHandle = h;
      lastHandle = h;
      activePointerId = e.pointerId;
      dragging = true;

      canvas.classList.add("is-dragging");
      canvas.style.touchAction = "none";
      canvas.style.cursor = "grabbing";
      try { canvas.setPointerCapture(e.pointerId); } catch (err) { /* not active */ }

      if (onStart) { try { onStart(h, pt); } catch (err) { /* page callback */ } }
      if (e.cancelable) e.preventDefault();
    }

    function onPointerMove(e) {
      if (dragging && activePointerId === e.pointerId) {
        var pt = dataPoint(e);
        canvas.style.cursor = "grabbing";
        if (onMove) { try { onMove(activeHandle, pt, e); } catch (err) { /* page callback */ } }
        return;
      }
      if (!dragging) {
        setHoverCursor(dataPoint(e));
      }
    }

    function endDrag(e, cancelled) {
      var pt = dataPoint(e);
      var h = activeHandle;

      if (canvas.hasPointerCapture && canvas.hasPointerCapture(e.pointerId)) {
        try { canvas.releasePointerCapture(e.pointerId); } catch (err) { /* ignore */ }
      }

      dragging = false;
      activeHandle = null;
      activePointerId = null;
      canvas.classList.remove("is-dragging");
      canvas.style.touchAction = "pan-y";

      if (onEnd) { try { onEnd(h, pt); } catch (err) { /* page callback */ } }

      if (cancelled) {
        canvas.style.cursor = "default";
      } else {
        setHoverCursor(pt);
      }
    }

    function onPointerUp(e) {
      if (dragging && activePointerId === e.pointerId) endDrag(e, false);
    }

    function onPointerCancel(e) {
      if (dragging && activePointerId === e.pointerId) endDrag(e, true);
    }

    function onPointerLeave(e) {
      if (!dragging) {
        canvas.style.cursor = "default";
      }
    }

    function onKeyDown(e) {
      if (!keyboard || typeof keyboard.onNudge !== "function") return;
      var key = e.key;
      if (key !== "ArrowLeft" && key !== "ArrowRight" && key !== "ArrowUp" && key !== "ArrowDown") return;

      // Direction is sign-only (a unit "small step"); the page owns the actual
      // magnitude and uses `shift` to choose a fine step.
      var dx = 0;
      var dy = 0;
      if (key === "ArrowLeft") dx = -1;
      else if (key === "ArrowRight") dx = 1;
      else if (key === "ArrowUp") dy = 1;
      else if (key === "ArrowDown") dy = -1;

      e.preventDefault();
      try { keyboard.onNudge(lastHandle, dx, dy, !!e.shiftKey); } catch (err) { /* page callback */ }
    }

    canvas.addEventListener("pointerdown", onPointerDown);
    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerup", onPointerUp);
    canvas.addEventListener("pointercancel", onPointerCancel);
    canvas.addEventListener("pointerleave", onPointerLeave);
    canvas.addEventListener("keydown", onKeyDown);

    function cleanup() {
      canvas.removeEventListener("pointerdown", onPointerDown);
      canvas.removeEventListener("pointermove", onPointerMove);
      canvas.removeEventListener("pointerup", onPointerUp);
      canvas.removeEventListener("pointercancel", onPointerCancel);
      canvas.removeEventListener("pointerleave", onPointerLeave);
      canvas.removeEventListener("keydown", onKeyDown);

      if (dragging && activePointerId != null &&
          canvas.hasPointerCapture && canvas.hasPointerCapture(activePointerId)) {
        try { canvas.releasePointerCapture(activePointerId); } catch (err) { /* ignore */ }
      }
      dragging = false;
      activeHandle = null;
      activePointerId = null;
      canvas.classList.remove("is-dragging");
      canvas.style.touchAction = "";
    }

    if (bindings) bindings.set(canvas, cleanup);
    return cleanup;
  }

  window.Interact = {
    enableDrag: enableDrag,
    watchVisibility: watchVisibility,
    redraw: redraw,
    announce: announce
  };
})(window, document);
