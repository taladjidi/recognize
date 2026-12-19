import test from 'node:test';
import assert from 'node:assert/strict';
import { checkBase, overrideFile, parseArguments, routeDecision, parseViewport, percentile, redact, requestVerdict, stepFaults } from './nc_browser.mjs';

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
});

test('overrideFile is null for everything else', () => {
  assert.equal(overrideFile('POST', `${BASE}/apps/photos/js/a.mjs`, BASE, DIR), null);
  assert.equal(overrideFile('GET', 'https://example.com/apps/photos/js/a.mjs', BASE, DIR), null);
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/img/x.svg`, BASE, DIR), null);
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/js/..%2f..%2fappinfo/info.xml`, BASE, DIR), null);
  assert.equal(overrideFile('GET', `${BASE}/apps/photos/js/a.mjs`, BASE, undefined), null);
});

test('parseArguments: --photos-dir without js/ is a usage error', () => {
  assert.match(parseArguments(['--scenario', 'faces', '--photos-dir', '/nonexistent']).error, /--photos-dir/);
});
