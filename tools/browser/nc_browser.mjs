#!/usr/bin/env node
// Headless-browser check and timing of the live Nextcloud Photos app. Read-only:
// every page request is intercepted; only READ_METHODS to the base origin are let
// through, everything else is aborted and listed under `blocked`.
// Note: authenticating with an app password updates that token's last-activity
// time on the server; this is unavoidable.
import puppeteer from 'puppeteer-core';
import { parseArgs } from 'node:util';
import { mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { readFile } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import path from 'node:path';
import { setTimeout as sleep } from 'node:timers/promises';
import { FRAME_WINDOW_MS, FatalError, KEPT_SELECTOR, KEEP_WAIT_MS, SCENARIOS, SCROLL_SELECTOR, STEP_TIMEOUT_MS } from './scenarios.mjs';
import * as probes from './page_probes.mjs';

// Timing, from the brief and the review spec.
const SETTLE_QUIET_MS = 500; // ms without request activity, counted from the end of the action
const NO_IMG_GRACE_MS = 2000; // ms after settling before tiles are judged blank
const POLL_INTERVAL_MS = 50; // ms between settle checks
const FRAME_SLOW_MS = 50; // ms, a frame slower than this counts in over_50ms
const MS_PER_SECOND = 1000; // ms
const SHOWN_LIMIT_MS = 1000; // ms from the start of a step to its content shown; the user's target (2026-12-19)
// Output shaping.
const SLOWEST_COUNT = 10; // requests listed per step
const BYTES_PER_MB = 1048576; // bytes
const ROUND_SCALE = 10; // round to one decimal
const FRAME_P50 = 0.5; // median fraction
const FRAME_P95 = 0.95; // 95th percentile fraction
const ERROR_TEXT_MAX = 300; // characters kept per console error
const FIRST_SCRIPTS = 5; // photos_scripts length, from the brief
const PHOTOS_SCRIPT_MARK = '/apps/photos/'; // path fragment of the Photos app's scripts
const QUERY_PATTERN = /\?[^\s"')]*/g; // query strings, stripped from console text
const HTTP_URL_PATTERN = /^https?:/; // requests that are tracked
const HTTP_ERROR_MIN = 400; // first HTTP error status
const REDACTED = '[redacted]';
// Read-only enforcement, from the review spec.
const READ_METHODS = ['GET', 'HEAD', 'OPTIONS', 'PROPFIND', 'REPORT', 'SEARCH']; // WebDAV reads included
const INLINE_PROTOCOLS = ['data:', 'blob:']; // never leave the browser
const VERDICT_ALLOW = 'allow';
const VERDICT_BLOCK_METHOD = 'block-method';
const VERDICT_BLOCK_ORIGIN = 'block-origin';
const REASON_POPUP = 'block-popup';
const REASON_WEBSOCKET = 'block-websocket';
const DEAD_PROXY = 'http://127.0.0.1:9'; // discard port: nothing listens, every non-base host is unreachable
const LOOPBACK_RULE = '<-loopback>'; // removes Chromium's implicit proxy bypass for loopback
// Assets served from --photos-dir. An app outside the server root (apps_paths) is under /extra-apps/.
const PHOTOS_ASSET_PATTERN = /^\/(?:extra-)?apps\/photos\/(js|css)\/(.+)$/;
const ASSET_CONTENT_TYPES = { '.mjs': 'text/javascript', '.js': 'text/javascript', '.css': 'text/css', '.map': 'application/json', '.json': 'application/json', '.svg': 'image/svg+xml', '.woff2': 'font/woff2' };
const DEFAULT_CONTENT_TYPE = 'application/octet-stream';
const STATUS_OK = 200; // HTTP
const STATUS_NOT_FOUND = 404; // HTTP
const ABORT_REASON = 'blockedbyclient'; // Puppeteer abort error code
// Environment.
const CHROMIUM_PATH = '/usr/bin/chromium-browser'; // verified on this machine
const REPO_ROOT = path.resolve(import.meta.dirname, '..', '..');
const RESULTS_DIR = 'bench-results'; // default parent of the run directory, git-ignored
const DEFAULT_BASE = 'https://aladjidi.xyz';
const DEFAULT_USER = 'tangui';
const DEFAULT_TOKEN_FILE = '~/.config/nc-bench/tangui';
const DEFAULT_VIEWPORT = '1920x1080';
const VIEWPORT_PATTERN = /^(\d+)x(\d+)$/;
const SCENARIO_NAMES = Object.keys(SCENARIOS); // what "all" runs, in order
// Exit codes, from the brief (2 = bad command line).
const EXIT_OK = 0;
const EXIT_FATAL = 1;
const EXIT_USAGE = 2;
const EXIT_FAULT = 3;

const USAGE = `usage: node tools/browser/nc_browser.mjs --scenario ${SCENARIO_NAMES.join('|')}|all
  [--runs N=1] [--base ${DEFAULT_BASE}] [--user ${DEFAULT_USER}] [--token-file ${DEFAULT_TOKEN_FILE}]
  [--viewport ${DEFAULT_VIEWPORT}] [--block PATTERNS] [--photos-dir DIR] [--trace] [--out DIR]
--base must be an https URL. --out names the parent directory of the run directory
  (default ${RESULTS_DIR}/ under the repo root); the run writes <out>/<utc>-browser/.
--block takes absolute URLPattern strings (WHATWG, as Chrome DevTools
  Network.setBlockedURLs wants; not regexes): '*' matches any run of characters;
  separate several with commas,
  e.g. --block 'https://aladjidi.xyz/apps/photos/api/v1/preview/*'.
--photos-dir serves DIR/js and DIR/css for /apps/photos/ and /extra-apps/photos/ (a local
  Photos build); a file missing there is a 404, never fetched from the site.
Read-only: requests with a method outside ${READ_METHODS.join(', ')}, or to another origin, are blocked and listed.
Exit: 0 clean, 1 login/reach failure, 2 bad arguments, 3 faults (blank tiles, timeouts, failed requests, page errors, step faults, a local build that served no file).`;

const OPTIONS = {
  scenario: { type: 'string' },
  runs: { type: 'string', default: '1' },
  base: { type: 'string', default: DEFAULT_BASE },
  user: { type: 'string', default: DEFAULT_USER },
  'token-file': { type: 'string', default: DEFAULT_TOKEN_FILE },
  viewport: { type: 'string', default: DEFAULT_VIEWPORT },
  block: { type: 'string', default: '' },
  'photos-dir': { type: 'string' },
  trace: { type: 'boolean', default: false },
  out: { type: 'string' },
  help: { type: 'boolean', default: false },
};

// "allow" only for read methods to the base origin (or inline data:/blob: URLs).
export function requestVerdict(method, url, baseOrigin) {
  const parsed = new URL(url);
  if (INLINE_PROTOCOLS.includes(parsed.protocol)) {
    return VERDICT_ALLOW;
  }
  if (parsed.origin !== baseOrigin) {
    return VERDICT_BLOCK_ORIGIN;
  }
  return READ_METHODS.includes(method.toUpperCase()) ? VERDICT_ALLOW : VERDICT_BLOCK_METHOD;
}

export function redact(text, secrets) {
  let clean = text;
  for (const secret of secrets) {
    clean = secret ? clean.split(secret).join(REDACTED) : clean;
  }
  return clean;
}

function emit(text, secrets) {
  console.log(redact(text, secrets));
}

class Recorder {
  constructor() {
    this.active = new Map();
    this.blockedKeys = new Set();
    this.scripts = [];
    this.actionEndAt = Date.now();
    this.beginStep();
  }

  beginStep() {
    this.finished = [];
    this.blocked = [];
    this.errors = new Set();
    this.pageErrors = new Set();
    this.lastActivity = Date.now();
    this.actionEndAt = this.lastActivity;
  }

  markActionEnd() {
    this.actionEndAt = Date.now();
  }

  inFlight() {
    return this.active.size;
  }

  noteBlocked(method, url, reason) {
    this.blocked.push({ method, path: new URL(url).pathname, reason });
    this.blockedKeys.add(`${method} ${url}`);
  }

  noteEvent(method, url, reason) {
    this.blocked.push({ method, path: url.replace(QUERY_PATTERN, ''), reason });
  }

  onRequestStart(ev) {
    const url = ev.request.url;
    if (!HTTP_URL_PATTERN.test(url)) {
      return;
    }
    const prior = this.active.get(ev.requestId);
    const entry = {
      method: ev.request.method,
      url,
      path: new URL(url).pathname,
      type: ev.type ?? 'Other',
      start: prior ? prior.start : ev.timestamp,
      status: 0,
      bytes: 0,
      cached: false,
    };
    this.active.set(ev.requestId, entry);
    this.lastActivity = Date.now();
    this.noteScript(entry);
  }

  noteScript(entry) {
    const isPhotosScript = entry.type === 'Script' && entry.path.includes(PHOTOS_SCRIPT_MARK);
    if (isPhotosScript && this.scripts.length < FIRST_SCRIPTS && !this.scripts.includes(entry.path)) {
      this.scripts.push(entry.path);
    }
  }

  onResponse(ev) {
    const entry = this.active.get(ev.requestId);
    if (!entry) {
      return;
    }
    entry.status = ev.response.status;
    entry.cached = entry.cached || Boolean(ev.response.fromDiskCache);
  }

  onServedFromCache(ev) {
    const entry = this.active.get(ev.requestId);
    if (!entry) {
      return;
    }
    entry.cached = true;
  }

  onFinished(ev) {
    const entry = this.active.get(ev.requestId);
    if (!entry) {
      return;
    }
    entry.bytes = ev.encodedDataLength;
    this.close(ev.requestId, entry, ev.timestamp);
  }

  onFailed(ev) {
    const entry = this.active.get(ev.requestId);
    if (!entry) {
      return;
    }
    if (this.blockedKeys.has(`${entry.method} ${entry.url}`)) {
      this.active.delete(ev.requestId);
      this.lastActivity = Date.now();
      return;
    }
    entry.error = ev.blockedReason ? `blocked:${ev.blockedReason}` : ev.errorText;
    entry.aborted = Boolean(ev.canceled) && !ev.blockedReason;
    this.close(ev.requestId, entry, ev.timestamp);
  }

  close(requestId, entry, timestamp) {
    entry.ms = (timestamp - entry.start) * MS_PER_SECOND;
    this.active.delete(requestId);
    this.lastActivity = Date.now();
    if (!entry.aborted) {
      this.finished.push(entry);
    }
  }

  onConsole(msg) {
    if (msg.type() === 'error') {
      this.errors.add(msg.text().replace(QUERY_PATTERN, '').slice(0, ERROR_TEXT_MAX));
    }
  }

  onPageError(err) {
    this.pageErrors.add(String(err.message ?? err).replace(QUERY_PATTERN, '').slice(0, ERROR_TEXT_MAX));
  }

  onRouteError(err) {
    this.errors.add(`request routing: ${String(err.message).slice(0, ERROR_TEXT_MAX)}`);
  }
}

function round1(value) {
  return Math.round(value * ROUND_SCALE) / ROUND_SCALE;
}

export function percentile(sorted, fraction) {
  return sorted[Math.min(sorted.length - 1, Math.ceil(fraction * sorted.length) - 1)];
}

function summarizeFrames(sample) {
  const sorted = sample.deltas.slice().sort((a, b) => a - b);
  const empty = sorted.length === 0;
  return {
    window_ms: round1(sample.elapsed),
    count: sorted.length,
    fps: round1(sorted.length / (sample.elapsed / MS_PER_SECOND)),
    p50_ms: empty ? null : round1(percentile(sorted, FRAME_P50)),
    p95_ms: empty ? null : round1(percentile(sorted, FRAME_P95)),
    max_ms: empty ? null : round1(sorted[sorted.length - 1]),
    over_50ms: sorted.filter((d) => d > FRAME_SLOW_MS).length,
  };
}

function summarizeLongTasks(durations) {
  return {
    count: durations.length,
    total_ms: round1(durations.reduce((sum, d) => sum + d, 0)),
    max_ms: round1(Math.max(0, ...durations)),
  };
}

function isFailed(entry) {
  return entry.status >= HTTP_ERROR_MIN || Boolean(entry.error);
}

function summarizeRequests(entries) {
  const byType = {};
  for (const entry of entries) {
    const slot = (byType[entry.type] ??= { count: 0, bytes: 0 });
    slot.count += 1;
    slot.bytes += entry.bytes;
  }
  const slowest = entries.slice().sort((a, b) => b.ms - a.ms).slice(0, SLOWEST_COUNT);
  return {
    count: entries.length,
    bytes: entries.reduce((sum, e) => sum + e.bytes, 0),
    cached: entries.filter((e) => e.cached).length,
    by_type: byType,
    methods: [...new Set(entries.map((e) => e.method))],
    failed: entries.filter(isFailed).map((e) => ({ path: e.path, ...(e.error ? { error: e.error } : { status: e.status }) })),
    slowest: slowest.map((e) => ({ path: e.path, ms: round1(e.ms), bytes: e.bytes, status: e.status })),
  };
}

// Runs the tile probe and adds its cost to the step's probe totals.
async function probeTiles(ctx, grid) {
  const stats = await ctx.page.evaluate(probes.tileStats, grid, SCROLL_SELECTOR, KEPT_SELECTOR);
  ctx.probe.ms += stats.probe_ms;
  ctx.probe.calls += 1;
  ctx.probe.tilesInDom = Math.max(ctx.probe.tilesInDom, stats.tiles_in_dom);
  return stats;
}

// True once the step's content is on screen: `ready` holds and every in-view tile shows its image.
export function contentShown(ready, stats) {
  return ready && (stats === null || (stats.visible > 0 && stats.loaded === stats.visible));
}

// Records, once each, when the first tile image and the whole content were first seen,
// and when the content was first shown by the live app (not by a kept copy).
export function noteShown(probe, stats, shown, nowMs) {
  if (probe.firstTileAt === null && stats !== null && stats.loaded > 0) {
    probe.firstTileAt = nowMs;
  }
  if (probe.shownAt === null && shown) {
    probe.shownAt = nowMs;
  }
  if (probe.liveShownAt === null && shown && (stats === null || !stats.kept)) {
    probe.liveShownAt = nowMs;
  }
}

// Pure: the source of the script that starts the in-page shown probe for tiles of `grid`.
export function shownProbeSource(grid) {
  const args = [grid, SCROLL_SELECTOR, KEPT_SELECTOR, STEP_TIMEOUT_MS].map((arg) => JSON.stringify(arg));
  return `(${probes.installShownProbe})(${probes.tileStats}, ${args.join(', ')})`;
}

function epochMs(timeOrigin, ms) {
  return ms == null ? null : timeOrigin + ms;
}

// Pure: a readShownProbe reading as the Date.now() times that shownSummary expects.
// A time the page never recorded (or a page without the probe) stays null.
export function pageShownTimes(reading) {
  return {
    firstTileAt: epochMs(reading.timeOrigin, reading.firstTile),
    shownAt: epochMs(reading.timeOrigin, reading.shown),
    liveShownAt: epochMs(reading.timeOrigin, reading.liveShown),
  };
}

// Probes on every poll, also while requests are in flight: the shown times need it.
// The page is also busy while the kept copy is up: the live app is not shown yet.
async function isBusy(ctx, step) {
  const ready = !step.ready || (await step.ready(ctx));
  const stats = step.grid ? await probeTiles(ctx, step.grid) : null;
  noteShown(ctx.probe, stats, contentShown(ready, stats), Date.now());
  return ctx.rec.inFlight() > 0 || !ready || (stats !== null && (stats.visible === 0 || stats.pending > 0 || stats.kept));
}

// settle_ms is the time of the last network activity or busy poll, from `originMs`;
// it excludes the quiet window. `busySince` is when the page was last known busy.
async function waitSettled(ctx, step, originMs, busySince) {
  const { rec } = ctx;
  let lastBusyAt = busySince;
  while (Date.now() - originMs <= STEP_TIMEOUT_MS) {
    const busy = await isBusy(ctx, step);
    lastBusyAt = busy ? Date.now() : lastBusyAt;
    const lastEventAt = Math.max(rec.lastActivity, lastBusyAt);
    if (!busy && Date.now() - lastEventAt >= SETTLE_QUIET_MS) {
      return { settle_ms: round1(lastEventAt - originMs), timed_out: false };
    }
    await sleep(POLL_INTERVAL_MS);
  }
  return { settle_ms: round1(Date.now() - originMs), timed_out: true };
}

function tileCounts(stats) {
  const blank = stats.failed + stats.no_img + stats.hidden;
  return { visible: stats.visible, blank, loaded: stats.loaded, pending: stats.pending, failed: stats.failed, no_img: stats.no_img, hidden: stats.hidden };
}

// After settling, wait the grace period and probe again (blank = failed + no_img + hidden).
// Tiles still pending after the grace send the step back into the settle loop.
async function settleAndRead(ctx, step, originMs) {
  const first = await waitSettled(ctx, step, originMs, ctx.rec.actionEndAt);
  if (!step.grid) {
    return { settled: first, tiles: null };
  }
  await sleep(NO_IMG_GRACE_MS);
  const probed = await probeTiles(ctx, step.grid);
  if (probed.pending === 0 || first.timed_out) {
    return { settled: first, tiles: tileCounts(probed) };
  }
  const settled = await waitSettled(ctx, step, originMs, Date.now());
  return { settled, tiles: tileCounts(await probeTiles(ctx, step.grid)) };
}

async function readFrames(ctx, step) {
  if (!step.scroll) {
    return {};
  }
  const sample = await ctx.framesPromise;
  if (sample.error) {
    throw new Error(`frame probe failed: ${sample.error}`);
  }
  return { frames: summarizeFrames(sample) };
}

async function takeScreenshot(ctx, scenario, step, run) {
  const screenshot = `run${run}-${scenario}-${step.name}.png`;
  const saved = await ctx.page.screenshot({ path: path.join(ctx.dir, screenshot) }).then(() => screenshot, () => null);
  return saved;
}

function probeSummary(ctx, step) {
  const { probe } = ctx;
  return step.grid ? { probe_ms: round1(probe.ms), probe_calls: probe.calls, tiles_in_dom: probe.tilesInDom } : {};
}

function sinceOrigin(atMs, originMs) {
  return atMs === null ? null : round1(atMs - originMs);
}

// shown_ms is when the screen first showed its content (the kept copy counts),
// live_shown_ms when the live app did. A full page load takes them inside the page on
// every frame; any other step from the poll (every POLL_INTERVAL_MS).
// shown_limit_ms is null for scroll steps: they are reported, not limited.
function shownSummary(ctx, step, originMs) {
  const { probe } = ctx;
  return {
    ...(step.grid ? { first_tile_ms: sinceOrigin(probe.firstTileAt, originMs) } : {}),
    shown_ms: sinceOrigin(probe.shownAt, originMs),
    live_shown_ms: sinceOrigin(probe.liveShownAt, originMs),
    shown_limit_ms: step.scroll ? null : SHOWN_LIMIT_MS,
  };
}

// Runs the step's action. A full page load of a grid carries the in-page shown probe,
// registered for that navigation only.
async function runAction(ctx, step) {
  if (!(step.pageLoad && step.grid)) {
    return step.action(ctx);
  }
  const { identifier } = await ctx.page.evaluateOnNewDocument(shownProbeSource(step.grid));
  try {
    return await step.action(ctx);
  } finally {
    await ctx.page.removeScriptToEvaluateOnNewDocument(identifier);
  }
}

async function runStep(ctx, scenario, step, run, startMs) {
  const { page, rec } = ctx;
  await page.evaluate(probes.resetMetrics);
  await runAction(ctx, step);
  rec.markActionEnd();
  const originMs = step.scroll ? rec.actionEndAt : startMs;
  const { settled, tiles } = await settleAndRead(ctx, step, originMs);
  if (step.pageLoad && step.grid) {
    // The page saw these on every frame from the start of the navigation; the poll only starts at DOMContentLoaded.
    Object.assign(ctx.probe, pageShownTimes(await page.evaluate(probes.readShownProbe)));
  }
  const frames = await readFrames(ctx, step);
  const longTasks = await page.evaluate(probes.readMetrics);
  const checks = step.check ? await step.check(ctx) : null;
  const heapBytes = (await page.metrics()).JSHeapUsedSize;
  return {
    name: step.name,
    ...settled,
    ...shownSummary(ctx, step, originMs),
    requests: summarizeRequests(rec.finished),
    blocked: rec.blocked,
    console_errors: [...rec.errors],
    page_errors: [...rec.pageErrors],
    long_tasks: summarizeLongTasks(longTasks),
    ...frames,
    tiles,
    ...probeSummary(ctx, step),
    ...(checks ? { checks } : {}),
    heap_mb: round1(heapBytes / BYTES_PER_MB),
    screenshot: await takeScreenshot(ctx, scenario, step, run),
  };
}

async function faultResult(ctx, scenario, step, run, startMs, err) {
  const { rec } = ctx;
  return {
    name: step.name,
    fault: String(err.message).slice(0, ERROR_TEXT_MAX),
    settle_ms: round1(Date.now() - startMs),
    timed_out: false,
    requests: summarizeRequests(rec.finished),
    blocked: rec.blocked,
    console_errors: [...rec.errors],
    page_errors: [...rec.pageErrors],
    long_tasks: summarizeLongTasks([]),
    tiles: null,
    ...probeSummary(ctx, step),
    heap_mb: null,
    screenshot: await takeScreenshot(ctx, scenario, step, run),
  };
}

// A login failure ends the run; any other exception is a fault of this step.
async function measureStep(ctx, scenario, step, run) {
  ctx.rec.beginStep();
  ctx.framesPromise = null;
  ctx.probe = { ms: 0, calls: 0, tilesInDom: 0, firstTileAt: null, shownAt: null, liveShownAt: null };
  const startMs = Date.now();
  try {
    return await runStep(ctx, scenario, step, run, startMs);
  } catch (err) {
    if (err instanceof FatalError) {
      throw err;
    }
    return await faultResult(ctx, scenario, step, run, startMs, err);
  }
}

function msOrNever(value) {
  return value === null || value === undefined ? 'never' : value;
}

function stepLine(scenario, run, result) {
  const tiles = result.tiles ? `${result.tiles.visible} tiles, ${result.tiles.blank} blank` : 'no grid';
  const timeout = result.timed_out ? ' TIMED OUT' : '';
  const fault = result.fault ? ` FAULT ${result.fault}` : '';
  const firstTile = 'first_tile_ms' in result ? `, first tile ${msOrNever(result.first_tile_ms)} ms` : '';
  const live = result.live_shown_ms !== undefined && result.live_shown_ms !== result.shown_ms ? ` (live ${msOrNever(result.live_shown_ms)} ms)` : '';
  const fps = result.frames ? `, ${result.frames.fps} fps` : '';
  return `${scenario} ${result.name} run${run}: shown ${msOrNever(result.shown_ms)} ms${live}${firstTile}, settle ${result.settle_ms} ms${timeout}, ${result.requests.count} requests, ${tiles}, ${result.requests.failed.length} failed, ${result.blocked.length} blocked${fps}${fault}`;
}

function shownFault(result) {
  const limit = result.shown_limit_ms;
  if (limit == null) {
    return [];
  }
  if (result.shown_ms == null) {
    return [`never shown, limit ${limit} ms`];
  }
  return result.shown_ms > limit ? [`shown after ${result.shown_ms} ms, limit ${limit} ms`] : [];
}

export function stepFaults(result) {
  const blank = result.tiles ? result.tiles.blank : 0;
  const failed = result.requests.failed;
  const failedChecks = Object.entries(result.checks ?? {}).filter(([, ok]) => !ok);
  return [
    ...(result.fault ? [result.fault] : []),
    ...(result.timed_out ? [`timed out after ${STEP_TIMEOUT_MS} ms`] : []),
    ...shownFault(result),
    ...(blank > 0 ? [`${blank} of ${result.tiles.visible} visible tiles blank`] : []),
    ...(failed.length > 0 ? [`${failed.length} failed requests, first: ${failed[0].path} ${failed[0].error ?? failed[0].status}`] : []),
    ...(result.page_errors ?? []).map((text) => `page error: ${text}`),
    ...failedChecks.map(([name]) => `check ${name} is false`),
  ];
}

function printFaults(runs, secrets) {
  let count = 0;
  for (const [index, run] of runs.entries()) {
    for (const [scenario, steps] of Object.entries(run.scenarios)) {
      for (const step of steps.steps) {
        for (const fault of stepFaults(step)) {
          emit(`FAULT ${scenario} ${step.name} run${index + 1}: ${fault} (${step.screenshot})`, secrets);
          count += 1;
        }
      }
    }
  }
  return count;
}

function blockedSummary(runs) {
  const counts = new Map();
  for (const run of runs) {
    for (const steps of Object.values(run.scenarios)) {
      for (const step of steps.steps) {
        for (const b of step.blocked) {
          const key = `${b.method} ${b.path} (${b.reason})`;
          counts.set(key, (counts.get(key) ?? 0) + 1);
        }
      }
    }
  }
  return [...counts.entries()].map(([key, count]) => `BLOCKED ${key} x${count}`);
}

async function startTrace(ctx, scenario, run) {
  if (ctx.trace) {
    await ctx.page.tracing.start({ path: path.join(ctx.dir, `trace-run${run}-${scenario}.json`) });
  }
}

async function stopTrace(ctx) {
  if (ctx.trace) {
    await ctx.page.tracing.stop();
  }
}

// A faulted step ends its scenario; the steps measured so far are kept.
async function runScenario(ctx, scenario, run) {
  const steps = [];
  await startTrace(ctx, scenario, run);
  for (const step of SCENARIOS[scenario]) {
    const result = await measureStep(ctx, scenario, step, run);
    emit(stepLine(scenario, run, result), ctx.secrets);
    steps.push(result);
    if (result.fault) {
      break;
    }
    if (step.pageLoad) {
      await sleep(KEEP_WAIT_MS);
    }
  }
  await stopTrace(ctx);
  return { steps };
}

async function runOnce(ctx, scenarios, run) {
  const result = { scenarios: {} };
  for (const scenario of scenarios) {
    result.scenarios[scenario] = await runScenario(ctx, scenario, run);
  }
  return result;
}

function expandHome(file) {
  return file.startsWith('~/') ? path.join(homedir(), file.slice(2)) : file;
}

function readToken(file) {
  let token;
  try {
    token = readFileSync(expandHome(file), 'utf8').trim();
  } catch {
    throw new FatalError(`cannot read token file ${file}`);
  }
  if (!token) {
    throw new FatalError(`token file ${file} is empty`);
  }
  return token;
}

function basicValue(user, token) {
  return Buffer.from(`${user}:${token}`).toString('base64');
}

function containsAny(buffer, needles) {
  for (const needle of needles) {
    if (buffer.includes(needle)) {
      return true;
    }
  }
  return false;
}

function leaksSecret(dir, needles) {
  for (const file of readdirSync(dir)) {
    if (containsAny(readFileSync(path.join(dir, file)), needles)) {
      return true;
    }
  }
  return false;
}

async function fetchNextcloudVersion(base) {
  const response = await fetch(new URL('/status.php', base));
  return (await response.json()).versionstring;
}

export function parseViewport(text) {
  const match = VIEWPORT_PATTERN.exec(text);
  if (!match) {
    throw new Error(`bad --viewport ${text}, expected WIDTHxHEIGHT`);
  }
  return { width: Number(match[1]), height: Number(match[2]) };
}

async function attachRecorder(page, client) {
  const rec = new Recorder();
  await client.send('Network.enable');
  client.on('Network.requestWillBeSent', (ev) => rec.onRequestStart(ev));
  client.on('Network.responseReceived', (ev) => rec.onResponse(ev));
  client.on('Network.requestServedFromCache', (ev) => rec.onServedFromCache(ev));
  client.on('Network.loadingFinished', (ev) => rec.onFinished(ev));
  client.on('Network.loadingFailed', (ev) => rec.onFailed(ev));
  page.on('console', (msg) => rec.onConsole(msg));
  page.on('pageerror', (err) => rec.onPageError(err));
  return rec;
}

async function blockUrls(client, patterns) {
  const urlPatterns = patterns.split(',').filter(Boolean).map((urlPattern) => ({ urlPattern, block: true }));
  if (urlPatterns.length > 0) {
    await client.send('Network.setBlockedURLs', { urlPatterns });
  }
}

// Pure: what to do with one request. Only reads to the base origin carry the
// Authorization header; data:/blob: URLs pass without it.
export function routeDecision(method, url, baseOrigin) {
  const verdict = requestVerdict(method, url, baseOrigin);
  if (verdict !== VERDICT_ALLOW) {
    return { action: 'abort', auth: false, reason: verdict };
  }
  const parsed = new URL(url);
  return { action: 'continue', auth: !INLINE_PROTOCOLS.includes(parsed.protocol) && parsed.origin === baseOrigin, reason: verdict };
}

// True for a GET of /apps/photos/ or /extra-apps/photos/ js|css/... on the base origin when `dir` is set.
export function isPhotosAsset(method, url, baseOrigin, dir) {
  const parsed = new URL(url);
  return Boolean(dir) && method.toUpperCase() === 'GET' && parsed.origin === baseOrigin && PHOTOS_ASSET_PATTERN.test(parsed.pathname);
}

// The local file for an asset request, or null (not an asset, or it escapes `dir`).
export function overrideFile(method, url, baseOrigin, dir) {
  if (!isPhotosAsset(method, url, baseOrigin, dir)) {
    return null;
  }
  const [, kind, rest] = PHOTOS_ASSET_PATTERN.exec(new URL(url).pathname);
  const root = path.join(dir, kind);
  let file;
  try {
    file = path.resolve(root, decodeURIComponent(rest));
  } catch {
    return null;
  }
  return file.startsWith(root + path.sep) ? file : null;
}

async function readAsset(file) {
  try {
    return await readFile(file);
  } catch {
    return null;
  }
}

// Pure: the faults of a local-build run. One that served no file did not measure the build.
export function overrideFaults(override) {
  return override && override.served === 0 ? ['--photos-dir served no file: the local build was not measured'] : [];
}

// Pure: the argument of request.respond for an asset file and its bytes (null = missing).
export function assetResponse(file, body) {
  const headers = { 'Cache-Control': 'no-store' };
  if (body === null) {
    return { status: STATUS_NOT_FOUND, headers, body: '' };
  }
  return { status: STATUS_OK, contentType: ASSET_CONTENT_TYPES[path.extname(file)] ?? DEFAULT_CONTENT_TYPE, headers, body };
}

// Pure: `headers` unchanged when it already carries Authorization (names are lower
// case), else a copy with the Basic header.
export function authHeaders(headers, basic) {
  return 'authorization' in headers ? headers : { ...headers, Authorization: `Basic ${basic}` };
}

// Answers an asset request from the local build; a missing file is a 404, never the site's.
async function respondLocal(request, gate) {
  const file = overrideFile(request.method(), request.url(), gate.origin, gate.photosDir);
  const body = file ? await readAsset(file) : null;
  if (body === null) {
    gate.missing.add(new URL(request.url()).pathname);
  } else {
    gate.served += 1;
  }
  return request.respond(assetResponse(file, body));
}

// Lets a request through (adding the Authorization header only when the decision
// says so), answers it from --photos-dir, or aborts it and records why.
async function routeRequest(request, gate) {
  const decision = routeDecision(request.method(), request.url(), gate.origin);
  if (decision.action !== 'continue') {
    gate.rec.noteBlocked(request.method(), request.url(), decision.reason);
    return request.abort(ABORT_REASON);
  }
  if (isPhotosAsset(request.method(), request.url(), gate.origin, gate.photosDir)) {
    return respondLocal(request, gate);
  }
  // A request that brings its own Authorization (the Recognize API's Bearer token) keeps it.
  return decision.auth ? request.continue({ headers: authHeaders(request.headers(), gate.auth) }) : request.continue();
}

function launchBrowser(profileDir, host) {
  return puppeteer.launch({
    executablePath: CHROMIUM_PATH,
    headless: true,
    userDataDir: profileDir,
    args: [
      `--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE ${host}`,
      `--proxy-server=${DEAD_PROXY}`,
      `--proxy-bypass-list=${LOOPBACK_RULE};${host}`,
      '--block-new-web-contents',
      '--disable-background-networking',
    ],
  });
}

// A new page-type target that is not ours is closed and reported as a blocked popup.
async function closePopup(target, ownTarget, rec) {
  if (target.type() !== 'page' || target === ownTarget) {
    return;
  }
  rec.noteEvent('POPUP', target.url(), REASON_POPUP);
  const popup = await target.page();
  await popup?.close();
}

async function openPage(browser, args, auth, viewport) {
  const page = await browser.newPage();
  await page.setBypassServiceWorker(true);
  await page.setViewport({ ...viewport, deviceScaleFactor: 1 });
  await page.evaluateOnNewDocument(probes.installObservers);
  const client = await page.createCDPSession();
  const rec = await attachRecorder(page, client);
  await page.exposeFunction('__ncWebSocket', (url) => rec.noteEvent('WEBSOCKET', url, REASON_WEBSOCKET));
  await page.evaluateOnNewDocument(probes.installWebSocketStub);
  browser.on('targetcreated', (target) => closePopup(target, page.target(), rec).catch((err) => rec.onRouteError(err)));
  const gate = { origin: new URL(args.base).origin, auth, rec, photosDir: args['photos-dir'], served: 0, missing: new Set() };
  await page.setRequestInterception(true);
  page.on('request', (request) => routeRequest(request, gate).catch((err) => rec.onRouteError(err)));
  await blockUrls(client, args.block);
  return { page, rec, gate };
}

async function runAll(parsed, token, dir, report, secrets) {
  const { args, viewport } = parsed;
  const profileDir = mkdtempSync(path.join(tmpdir(), 'nc-browser-'));
  const browser = await launchBrowser(profileDir, new URL(args.base).hostname);
  try {
    const { page, rec, gate } = await openPage(browser, args, basicValue(args.user, token), viewport);
    const ctx = { page, rec, base: args.base, viewport, dir, trace: args.trace, secrets, framesPromise: null, probe: null };
    report.chromium = await browser.version();
    const scenarios = args.scenario === 'all' ? SCENARIO_NAMES : [args.scenario];
    for (let run = 1; run <= Number(args.runs); run += 1) {
      report.runs.push(await runOnce(ctx, scenarios, run));
    }
    report.photos_scripts = rec.scripts;
    report.photos_override = args['photos-dir'] ? { dir: args['photos-dir'], served: gate.served, missing: [...gate.missing].sort() } : undefined;
  } finally {
    await browser.close();
    rmSync(profileDir, { recursive: true, force: true });
  }
}

function checkScenario(values) {
  const valid = values.scenario === 'all' || SCENARIO_NAMES.includes(values.scenario);
  return valid ? null : `--scenario must be ${SCENARIO_NAMES.join('|')}|all`;
}

function checkRuns(values) {
  const runs = Number(values.runs);
  return Number.isInteger(runs) && runs >= 1 ? null : '--runs must be an integer >= 1';
}

export function checkBase(values) {
  try {
    const url = new URL(values.base);
    if (url.username || url.password) {
      return '--base must not contain a username or password';
    }
    return url.protocol === 'https:' ? null : '--base must be an https URL';
  } catch {
    return '--base must be an https URL';
  }
}

function hasSubdir(dir, sub) {
  return statSync(path.join(dir, sub), { throwIfNoEntry: false })?.isDirectory() === true;
}

function checkPhotosDir(values) {
  const dir = values['photos-dir'];
  return !dir || (hasSubdir(dir, 'js') && hasSubdir(dir, 'css')) ? null : '--photos-dir must contain js/ and css/ directories';
}

function checkViewport(values) {
  try {
    parseViewport(values.viewport);
    return null;
  } catch (err) {
    return err.message;
  }
}

// Pure: returns {help}, {error} or {args, viewport}. Decides exit 2 before any I/O.
export function parseArguments(argv) {
  let values;
  try {
    values = parseArgs({ args: argv, options: OPTIONS, strict: true }).values;
  } catch (err) {
    return { error: err.message };
  }
  if (values.help) {
    return { help: true };
  }
  const error = [checkScenario, checkRuns, checkBase, checkViewport, checkPhotosDir].map((check) => check(values)).find(Boolean);
  const photosDir = values['photos-dir'] ? { 'photos-dir': path.resolve(values['photos-dir']) } : {};
  return error ? { error } : { args: { ...values, ...photosDir }, viewport: parseViewport(values.viewport) };
}

// Creates the fresh <parent>/<utc>-browser directory; the only place this run writes.
function createRunDir(out) {
  const parent = out ? path.resolve(out) : path.join(REPO_ROOT, RESULTS_DIR);
  const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\.\d+/, '');
  mkdirSync(parent, { recursive: true });
  const dir = path.join(parent, `${stamp}-browser`);
  mkdirSync(dir);
  return dir;
}

function writeReport(dir, report, secrets) {
  writeFileSync(path.join(dir, 'result.json'), redact(`${JSON.stringify(report, null, 2)}\n`, secrets));
}

function finish(dir, report, secrets) {
  writeReport(dir, report, secrets);
  if (secrets.length > 0 && leaksSecret(dir, secrets.map((s) => Buffer.from(s)))) {
    rmSync(dir, { recursive: true, force: true });
    console.log('secret leaked into output');
    return EXIT_FATAL;
  }
  return null;
}

function printOverride(report, secrets) {
  if (!report.photos_override) {
    return 0;
  }
  emit(`OVERRIDE served ${report.photos_override.served} missing ${report.photos_override.missing.length}`, secrets);
  const faults = overrideFaults(report.photos_override);
  faults.forEach((fault) => emit(`FAULT override: ${fault}`, secrets));
  return faults.length;
}

async function execute(parsed, dir, report, token, secrets) {
  try {
    report.nextcloud_version = await fetchNextcloudVersion(parsed.args.base);
    await runAll(parsed, token, dir, report, secrets);
    const faults = printFaults(report.runs, secrets) + printOverride(report, secrets);
    blockedSummary(report.runs).forEach((line) => emit(line, secrets));
    return faults > 0 ? EXIT_FAULT : EXIT_OK;
  } catch (err) {
    emit(err instanceof FatalError ? err.message : `could not complete: ${err.message}`, secrets);
    report.runs = [];
    report.error = redact(err.message, secrets);
    return EXIT_FATAL;
  }
}

async function main() {
  const parsed = parseArguments(process.argv.slice(2));
  if (parsed.help) {
    emit(USAGE, []);
    return EXIT_OK;
  }
  if (parsed.error) {
    emit(`${parsed.error}\n${USAGE}`, []);
    return EXIT_USAGE;
  }
  let token;
  try {
    token = readToken(parsed.args['token-file']);
  } catch (err) {
    emit(err.message, []);
    return EXIT_FATAL;
  }
  const secrets = token ? [token, basicValue(parsed.args.user, token)] : [];
  const dir = createRunDir(parsed.args.out);
  const report = { base: parsed.args.base, nextcloud_version: null, viewport: parsed.args.viewport, chromium: null, photos_scripts: [], started_utc: new Date().toISOString(), runs: [] };
  const code = await execute(parsed, dir, report, token, secrets);
  return finish(dir, report, secrets) ?? code;
}

if (path.resolve(process.argv[1] ?? '') === import.meta.filename) {
  process.exitCode = await main();
}
