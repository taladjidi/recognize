// Functions evaluated inside the page. Each one is self-contained: Puppeteer
// serialises a function's source, so it cannot call anything defined outside it.
// Inputs arrive as arguments.

// installObservers runs on every new document (evaluateOnNewDocument).
export function installObservers() {
  const bench = { longTasks: [], observer: null };
  bench.observer = new PerformanceObserver((list) => bench.longTasks.push(...list.getEntries().map((e) => e.duration)));
  bench.observer.observe({ type: 'longtask', buffered: true });
  window.__ncBench = bench;
}

// The first call can land on the initial about:blank, which has no observer yet.
export function resetMetrics() {
  const bench = window.__ncBench;
  if (!bench) {
    return;
  }
  bench.observer.takeRecords();
  bench.longTasks.length = 0;
}

// Returns the long-task durations (ms) seen since resetMetrics.
export function readMetrics() {
  const bench = window.__ncBench;
  bench.longTasks.push(...bench.observer.takeRecords().map((e) => e.duration));
  return bench.longTasks.slice();
}

// Replaces window.WebSocket with an inert stub: no socket is ever opened. Each
// construction is reported through the exposed binding __ncWebSocket.
export function installWebSocketStub() {
  const noop = () => {};
  const READY_STATES = { CONNECTING: 0, OPEN: 1, CLOSING: 2, CLOSED: 3 }; // WebSocket spec values
  class StubSocket {
    constructor(url) {
      this.url = String(url);
      this.readyState = READY_STATES.CONNECTING;
      this.send = noop;
      this.close = noop;
      this.addEventListener = noop;
      this.removeEventListener = noop;
      window.__ncWebSocket(this.url);
    }
  }
  Object.assign(StubSocket, READY_STATES);
  Object.assign(StubSocket.prototype, READY_STATES);
  window.WebSocket = StubSocket;
}

// Scrolls totalDy px in `increments` equal steps, one per animation frame, and
// records the requestAnimationFrame intervals (ms) until windowMs have elapsed.
// window.__ncBench.scrollApplied is true once the last increment has been applied.
export async function scrollAndSample(selector, totalDy, increments, windowMs) {
  const el = document.querySelector(selector);
  const stepDy = totalDy / increments;
  const deltas = [];
  let done = 0;
  window.__ncBench.scrollApplied = false;
  let last = await new Promise((resolve) => requestAnimationFrame(resolve));
  const startedAt = last;
  // Slow frames must not cut the scroll short: every increment is applied first.
  while (done < increments || last - startedAt < windowMs) {
    el.scrollBy({ top: done < increments ? stepDy : 0, behavior: 'instant' });
    done += 1;
    window.__ncBench.scrollApplied = done >= increments;
    const now = await new Promise((resolve) => requestAnimationFrame(resolve));
    deltas.push(now - last);
    last = now;
  }
  return { deltas, elapsed: last - startedAt };
}

export function scrollApplied() {
  return window.__ncBench.scrollApplied === true;
}

// A tile is "in view" when it overlaps the clip element (or the window). The last
// <img> of a tile is its largest layer. Every in-view tile is in exactly one of:
// loaded (decoded and shown), pending (still loading), failed (finished, no pixels),
// no_img (no <img> at all), hidden (decoded but not shown). visible is their sum.
// probe_ms is this call's own duration; tiles_in_dom counts all tile elements.
// While the kept copy is in the page the stats are those of the copy, which is what
// is on screen; kept says so.
export function tileStats(tileSelector, clipSelector, keptSelector) {
  const startedAt = performance.now();
  const kept = document.querySelector(keptSelector);
  const scope = kept ?? document;
  const clipEl = scope.querySelector(clipSelector);
  const clip = clipEl ? clipEl.getBoundingClientRect() : { top: 0, bottom: innerHeight, left: 0, right: innerWidth };
  const stats = { visible: 0, loaded: 0, pending: 0, failed: 0, no_img: 0, hidden: 0 };
  const tiles = scope.querySelectorAll(tileSelector);
  for (const tile of tiles) {
    const r = tile.getBoundingClientRect();
    const inView = r.width > 0 && r.height > 0 && r.bottom > clip.top && r.top < clip.bottom && r.right > clip.left && r.left < clip.right;
    const imgs = tile.querySelectorAll('img');
    const img = imgs[imgs.length - 1];
    const style = img ? getComputedStyle(img) : null;
    const shown = Boolean(style) && style.visibility !== 'hidden' && style.display !== 'none' && Number(style.opacity) > 0;
    const finished = Boolean(img) && img.complete;
    const decoded = finished && img.naturalWidth > 0;
    stats.visible += inView ? 1 : 0;
    stats.loaded += inView && decoded && shown ? 1 : 0;
    stats.hidden += inView && decoded && !shown ? 1 : 0;
    stats.pending += inView && Boolean(img) && !img.complete ? 1 : 0;
    stats.failed += inView && finished && img.naturalWidth === 0 ? 1 : 0;
    stats.no_img += inView && !img ? 1 : 0;
  }
  return { ...stats, kept: kept !== null, tiles_in_dom: tiles.length, probe_ms: performance.now() - startedAt };
}

// Started on a new document, before any page script. On every animation frame it reads
// tileStatsFn(...) and records in window.__ncShown, once each, in ms since the start of
// the navigation (performance.now()), when the first tile image, the whole content (a
// kept copy counts) and the live app's content were first seen. It stops once the live
// content is shown or after maxMs. tileStatsFn is tileStats, passed in because a
// serialised function cannot reach this module.
export async function installShownProbe(tileStatsFn, tileSelector, clipSelector, keptSelector, maxMs) {
  const seen = { firstTile: null, shown: null, liveShown: null };
  window.__ncShown = seen;
  while (seen.liveShown === null && performance.now() < maxMs) {
    await new Promise((resolve) => requestAnimationFrame(resolve));
    const stats = tileStatsFn(tileSelector, clipSelector, keptSelector);
    const shown = stats.visible > 0 && stats.loaded === stats.visible;
    const now = performance.now();
    seen.firstTile ??= stats.loaded > 0 ? now : null;
    seen.shown ??= shown ? now : null;
    seen.liveShown ??= shown && !stats.kept ? now : null;
  }
}

// The shown probe's times with the navigation's start as a Date.now() value.
export function readShownProbe() {
  return { ...window.__ncShown, timeOrigin: performance.timeOrigin };
}

export function isLoginPage() {
  return location.pathname.startsWith('/login') || document.querySelector('form.login-form, input[name="password"]') !== null;
}

export function imageLoaded(selector) {
  const img = document.querySelector(selector);
  return Boolean(img) && img.complete && img.naturalWidth > 0;
}

export function elementAbsent(selector) {
  return document.querySelector(selector) === null;
}
