import test from 'node:test';
import assert from 'node:assert/strict';
import { installShownProbe, scrollAndSample, scrollApplied } from './page_probes.mjs';
import { assetResponse, overrideFaults, authHeaders, checkBase, contentShown, noteShown, overrideFile, pageShownTimes, parseArguments, routeDecision, parseViewport, percentile, redact, requestVerdict, shownProbeSource, stepFaults } from './nc_browser.mjs';

const BASE = 'https://aladjidi.xyz';

test('requestVerdict blocks every non-read method on the base origin', () => {
  for (const method of ['PUT', 'POST', 'DELETE', 'MOVE', 'PROPPATCH']) {
    assert.equal(requestVerdict(method, `${BASE}/ocs/v2.php/x`, BASE), 'block-method', method);
  }
});

test('requestVerdict allows read methods on the base origin', () => {
  for (const method of ['GET', 'HEAD', 'OPTIONS', 'PROPFIND', 'REPORT', 'SEARCH']) {
    assert.equal(requestVerdict(method, `${BASE}/remote.php/dav/`, BASE), 'allow', method);
  }
});

test('requestVerdict blocks other origins, IP literals and other schemes of the host', () => {
  assert.equal(requestVerdict('GET', 'https://example.com/a', BASE), 'block-origin');
  assert.equal(requestVerdict('GET', 'https://127.0.0.1/a', BASE), 'block-origin');
  assert.equal(requestVerdict('GET', 'http://aladjidi.xyz/a', BASE), 'block-origin');
  assert.equal(requestVerdict('GET', 'https://aladjidi.xyz:8443/a', BASE), 'block-origin');
});

test('requestVerdict always allows data: and blob: URLs', () => {
  assert.equal(requestVerdict('GET', 'data:image/png;base64,AAAA', BASE), 'allow');
  assert.equal(requestVerdict('GET', `blob:${BASE}/0f0f`, BASE), 'allow');
});

test('redact removes every secret and ignores empty ones', () => {
  assert.equal(redact('a SECRET b TOKEN c SECRET', ['SECRET', 'TOKEN', '']), 'a [redacted] b [redacted] c [redacted]');
  assert.equal(redact('plain', []), 'plain');
});

test('percentile is nearest-rank', () => {
  const sorted = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
  assert.equal(percentile(sorted, 0.5), 5);
  assert.equal(percentile(sorted, 0.95), 10);
  assert.equal(percentile([7], 0.95), 7);
});

test('parseViewport parses and rejects', () => {
  assert.deepEqual(parseViewport('1920x1080'), { width: 1920, height: 1080 });
  assert.throws(() => parseViewport('1920'), /bad --viewport/);
  assert.throws(() => parseViewport('axb'), /bad --viewport/);
});

function cleanStep() {
  return {
    name: 'load',
    timed_out: false,
    requests: { failed: [] },
    page_errors: [],
    tiles: { visible: 10, blank: 0 },
    checks: { viewer_open: true },
  };
}

test('stepFaults: a clean step has none', () => {
  assert.deepEqual(stepFaults(cleanStep()), []);
});

test('stepFaults: each fault kind is reported', () => {
  const blank = { ...cleanStep(), tiles: { visible: 10, blank: 3 } };
  const failed = { ...cleanStep(), requests: { failed: [{ path: '/p', status: 404 }] } };
  const pageError = { ...cleanStep(), page_errors: ['boom'] };
  const check = { ...cleanStep(), checks: { viewer_open: false } };
  const timeout = { ...cleanStep(), timed_out: true };
  const fault = { ...cleanStep(), fault: 'viewer not open' };
  assert.match(stepFaults(blank)[0], /3 of 10 visible tiles blank/);
  assert.match(stepFaults(failed)[0], /1 failed requests, first: \/p 404/);
  assert.match(stepFaults(pageError)[0], /page error: boom/);
  assert.match(stepFaults(check)[0], /check viewer_open is false/);
  assert.match(stepFaults(timeout)[0], /timed out/);
  assert.deepEqual(stepFaults(fault), ['viewer not open']);
});

test('contentShown needs ready and every in-view tile loaded', () => {
  assert.equal(contentShown(true, null), true);
  assert.equal(contentShown(false, null), false);
  assert.equal(contentShown(true, { visible: 0, loaded: 0 }), false);
  assert.equal(contentShown(true, { visible: 10, loaded: 9 }), false);
  assert.equal(contentShown(true, { visible: 10, loaded: 10 }), true);
  assert.equal(contentShown(false, { visible: 10, loaded: 10 }), false);
});

test('noteShown records each time once', () => {
  const probe = { firstTileAt: null, shownAt: null, liveShownAt: null };
  noteShown(probe, { visible: 10, loaded: 1 }, false, 100);
  assert.deepEqual(probe, { firstTileAt: 100, shownAt: null, liveShownAt: null });
  noteShown(probe, { visible: 10, loaded: 10 }, true, 300);
  assert.deepEqual(probe, { firstTileAt: 100, shownAt: 300, liveShownAt: 300 });
  noteShown(probe, { visible: 10, loaded: 10 }, true, 500);
  assert.deepEqual(probe, { firstTileAt: 100, shownAt: 300, liveShownAt: 300 });
  const bare = { firstTileAt: null, shownAt: null, liveShownAt: null };
  noteShown(bare, null, true, 200);
  assert.deepEqual(bare, { firstTileAt: null, shownAt: 200, liveShownAt: 200 });
});

test('noteShown tells the kept screen from the live one', () => {
  const probe = { firstTileAt: null, shownAt: null, liveShownAt: null };
  noteShown(probe, { visible: 10, loaded: 10, kept: true }, true, 400);
  assert.deepEqual(probe, { firstTileAt: 400, shownAt: 400, liveShownAt: null });
  noteShown(probe, { visible: 10, loaded: 10, kept: false }, true, 1500);
  assert.deepEqual(probe, { firstTileAt: 400, shownAt: 400, liveShownAt: 1500 });
});

test('stepFaults: the shown limit', () => {
  assert.match(stepFaults({ ...cleanStep(), shown_ms: 1200, shown_limit_ms: 1000 })[0], /shown after 1200 ms, limit 1000 ms/);
  assert.match(stepFaults({ ...cleanStep(), shown_ms: null, shown_limit_ms: 1000 })[0], /never shown, limit 1000 ms/);
  assert.deepEqual(stepFaults({ ...cleanStep(), shown_ms: 1000, shown_limit_ms: 1000 }), []);
  assert.deepEqual(stepFaults({ ...cleanStep(), shown_ms: 5000, shown_limit_ms: null }), []);
});

test('parseArguments accepts a valid command line', () => {
  const parsed = parseArguments(['--scenario', 'timeline', '--runs', '2']);
  assert.equal(parsed.error, undefined);
  assert.deepEqual(parsed.viewport, { width: 1920, height: 1080 });
});

test('parseArguments rejects http base, unknown flag, missing value', () => {
  assert.match(parseArguments(['--scenario', 'faces', '--base', 'http://aladjidi.xyz']).error, /https/);
  assert.ok(parseArguments(['--bogus']).error);
  assert.ok(parseArguments(['--scenario', 'timeline', '--runs']).error);
  assert.ok(parseArguments(['--scenario', 'nope']).error);
  assert.ok(parseArguments(['--scenario', 'faces', '--viewport', '10']).error);
  assert.ok(parseArguments([]).error);
});

test('routeDecision: read on the base origin continues with auth', () => {
  assert.deepEqual(routeDecision('GET', `${BASE}/apps/photos/`, BASE), { action: 'continue', auth: true, reason: 'allow' });
});

test('routeDecision: data: and blob: continue without auth', () => {
  assert.deepEqual(routeDecision('GET', 'data:text/plain,hi', BASE), { action: 'continue', auth: false, reason: 'allow' });
  assert.deepEqual(routeDecision('GET', `blob:${BASE}/0f0f`, BASE), { action: 'continue', auth: false, reason: 'allow' });
});

test('routeDecision: a write and another origin abort without auth', () => {
  assert.deepEqual(routeDecision('PUT', `${BASE}/ocs/v2.php/x`, BASE), { action: 'abort', auth: false, reason: 'block-method' });
  assert.deepEqual(routeDecision('GET', 'https://example.com/a', BASE), { action: 'abort', auth: false, reason: 'block-origin' });
});

test('checkBase rejects userinfo, http and garbage; accepts https', () => {
  assert.match(checkBase({ base: 'https://u:p@aladjidi.xyz' }), /username or password/);
  assert.match(checkBase({ base: 'https://u@aladjidi.xyz' }), /username or password/);
  assert.match(checkBase({ base: 'http://aladjidi.xyz' }), /https/);
  assert.match(checkBase({ base: 'not a url' }), /https/);
  assert.equal(checkBase({ base: BASE }), null);
});

test('parseArguments: error kind of each bad case', () => {
  assert.match(parseArguments(['--scenario', 'faces', '--base', 'https://u:p@aladjidi.xyz']).error, /username or password/);
  assert.match(parseArguments(['--scenario', 'faces', '--base', 'http://aladjidi.xyz']).error, /https/);
  assert.match(parseArguments(['--scenario', 'nope']).error, /--scenario must be/);
  assert.match(parseArguments(['--scenario', 'faces', '--runs', '0']).error, /--runs must be/);
  assert.match(parseArguments(['--scenario', 'faces', '--viewport', '10']).error, /bad --viewport/);
  assert.ok(parseArguments(['--bogus']).error);
});

const DIR = '/srv/photos';

test('overrideFile maps js (query ignored) and css to the directory', () => {
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/js/photos-main.mjs?v=1`, BASE, DIR), '/srv/photos/js/photos-main.mjs');
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/css/photos-main.css`, BASE, DIR), '/srv/photos/css/photos-main.css');
  assert.equal(overrideFile('GET', `${BASE}/extra-apps/photos/js/photos-main.mjs?v=1`, BASE, DIR), '/srv/photos/js/photos-main.mjs');
  assert.equal(overrideFile('GET', `${BASE}/extra-apps/photos/css/photos-main.css`, BASE, DIR), '/srv/photos/css/photos-main.css');
});

test('overrideFile is null for everything else', () => {
  assert.equal(overrideFile('POST', `${BASE}/apps/photos/js/a.mjs`, BASE, DIR), null);
  assert.equal(overrideFile('GET', 'https://example.com/apps/photos/js/a.mjs', BASE, DIR), null);
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/img/x.svg`, BASE, DIR), null);
  assert.equal(overrideFile('GET', `${BASE}/other-apps/photos/js/a.mjs`, BASE, DIR), null);
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/js/..%2f..%2fappinfo/info.xml`, BASE, DIR), null);
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/js/a.mjs`, BASE, undefined), null);
});

test('parseArguments: --photos-dir without js/ is a usage error', () => {
  assert.match(parseArguments(['--scenario', 'faces', '--photos-dir', '/nonexistent']).error, /--photos-dir/);
});

test('authHeaders adds Basic, but keeps a request that brings its own Authorization', () => {
  assert.deepEqual(authHeaders({ accept: '*/*' }, 'QUJD'), { accept: '*/*', Authorization: 'Basic QUJD' });
  const own = { authorization: 'Bearer t' };
  assert.equal(authHeaders(own, 'QUJD'), own);
});

test('assetResponse: content type by extension, 404 for a null body, no-store always', () => {
  const body = Buffer.from('x');
  assert.deepEqual(assetResponse('/d/js/a.mjs', body), { status: 200, contentType: 'text/javascript', headers: { 'Cache-Control': 'no-store' }, body });
  assert.equal(assetResponse('/d/css/a.css', body).contentType, 'text/css');
  assert.equal(assetResponse('/d/js/a.bin', body).contentType, 'application/octet-stream');
  assert.deepEqual(assetResponse('/d/js/gone.mjs', null), { status: 404, headers: { 'Cache-Control': 'no-store' }, body: '' });
});

test('overrideFaults: none unless a local-build run served no file', () => {
  assert.deepEqual(overrideFaults(undefined), []);
  assert.deepEqual(overrideFaults({ served: 3, missing: [] }), []);
  assert.equal(overrideFaults({ served: 0, missing: [] }).length, 1);
});

test('overrideFile: a sibling directory sharing the prefix is not inside js/', () => {
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/js/..%2fjs-evil/x.mjs`, BASE, DIR), null);
});

const SCROLL_INCREMENTS = 12;
const SCROLL_TOTAL = 1080;
const SCROLL_WINDOW_MS = 1500;

// Runs scrollAndSample under a fake rAF ticking every frameMs; returns what it saw.
async function sampleAt(frameMs) {
  const tops = [];
  let now = 0;
  const saved = { raf: globalThis.requestAnimationFrame, document: globalThis.document, window: globalThis.window };
  globalThis.requestAnimationFrame = (cb) => setImmediate(() => cb((now += frameMs)));
  globalThis.document = { querySelector: () => ({ scrollBy: (o) => tops.push(o.top) }) };
  globalThis.window = { __ncBench: {} };
  try {
    const result = await scrollAndSample('main', SCROLL_TOTAL, SCROLL_INCREMENTS, SCROLL_WINDOW_MS);
    return { tops, result, applied: scrollApplied() };
  } finally {
    Object.assign(globalThis, { requestAnimationFrame: saved.raf, document: saved.document, window: saved.window });
  }
}

test('scrollAndSample applies every increment at 5 and at 60 frames per second', async () => {
  for (const frameMs of [200, 1000 / 60]) {
    const { tops, result, applied } = await sampleAt(frameMs);
    const moves = tops.filter((top) => top !== 0);
    assert.equal(moves.length, SCROLL_INCREMENTS, `${frameMs} ms frames`);
    assert.ok(Math.abs(moves.reduce((a, b) => a + b, 0) - SCROLL_TOTAL) < 1e-6);
    assert.equal(applied, true);
    assert.ok(result.elapsed >= SCROLL_WINDOW_MS);
  }
});

test('pageShownTimes turns the page times into Date.now() times, null stays null', () => {
  assert.deepEqual(pageShownTimes({ timeOrigin: 1000, firstTile: 5, shown: 7.5, liveShown: null }), { firstTileAt: 1005, shownAt: 1007.5, liveShownAt: null });
  assert.deepEqual(pageShownTimes({ timeOrigin: 1000 }), { firstTileAt: null, shownAt: null, liveShownAt: null });
});

test('shownProbeSource carries the probe, tileStats and the quoted arguments', () => {
  const source = shownProbeSource('[data-test="media"]');
  assert.ok(source.startsWith('(async function installShownProbe('));
  assert.ok(source.includes('function tileStats('));
  assert.ok(source.endsWith(', "[data-test=\\"media\\"]", "main.app-content", "[data-first-screen]", 30000)'));
});

const FRAME_MS = 16;

// Runs installShownProbe under a fake rAF and clock (FRAME_MS per frame); returns what it saw.
async function probeRun(sequence, maxMs) {
  const saved = { raf: globalThis.requestAnimationFrame, performance: globalThis.performance, window: globalThis.window };
  let now = 0;
  const calls = [];
  globalThis.requestAnimationFrame = (cb) => setImmediate(() => cb((now += FRAME_MS)));
  globalThis.performance = { now: () => now };
  globalThis.window = {};
  const tileStatsFn = (...args) => {
    calls.push(args);
    return sequence[Math.min(calls.length, sequence.length) - 1];
  };
  try {
    await installShownProbe(tileStatsFn, 'tile', 'clip', 'kept', maxMs);
    return { seen: globalThis.window.__ncShown, calls };
  } finally {
    Object.assign(globalThis, { requestAnimationFrame: saved.raf, performance: saved.performance, window: saved.window });
  }
}

test('installShownProbe records first tile, shown and live shown once each, then stops', async () => {
  const sequence = [
    { visible: 0, loaded: 0, kept: false },
    { visible: 2, loaded: 1, kept: true },
    { visible: 2, loaded: 2, kept: true },
    { visible: 2, loaded: 1, kept: false },
    { visible: 2, loaded: 2, kept: false },
  ];
  const { seen, calls } = await probeRun(sequence, 1e6);
  assert.deepEqual(seen, { firstTile: 2 * FRAME_MS, shown: 3 * FRAME_MS, liveShown: 5 * FRAME_MS });
  assert.equal(calls.length, sequence.length);
  assert.deepEqual(calls[0], ['tile', 'clip', 'kept']);
});

test('installShownProbe gives up after maxMs with nothing recorded', async () => {
  const { seen } = await probeRun([{ visible: 0, loaded: 0, kept: false }], 100);
  assert.deepEqual(seen, { firstTile: null, shown: null, liveShown: null });
});
