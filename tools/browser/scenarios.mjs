// Scenario steps for the Photos app. Routes and selectors were read off the live
// site (Nextcloud 35, Photos fork with the recognize faces view) on 2026-12-19.
import { setTimeout as sleep } from 'node:timers/promises';
import { elementAbsent, imageLoaded, isLoginPage, scrollApplied, scrollAndSample, tileStats } from './page_probes.mjs';

// Routes: the navigation links of /apps/photos/ ("Tous les medias", "Personnes").
const ROUTE_TIMELINE = '/apps/photos/';
const ROUTE_FACES = '/apps/photos/faces';
// Selectors.
const TILE_SELECTOR = '[data-test="media"]'; // one photo tile (timeline and person grids)
const COVER_SELECTOR = 'a[data-test="face"]'; // one person cover in the faces view
export const SCROLL_SELECTOR = 'main.app-content'; // the only scrolling element, also the clip box
export const KEPT_SELECTOR = '[data-first-screen]'; // the kept copy of the app root that the Photos first-screen script shows until the live one is ready (src/services/FirstScreen.ts in the Photos fork)
const TILE_LINK_SELECTOR = `${TILE_SELECTOR} a.file`; // clickable part of a tile
const VIEWER_SELECTOR = '#viewer'; // viewer modal, present only while open
const VIEWER_IMAGE_SELECTOR = '#viewer .viewer__file--active img'; // its main image
// Counts and limits.
export const STEP_TIMEOUT_MS = 30000; // ms cap per step and per navigation, from the brief
const TIMELINE_SCROLL_STEPS = 10; // count, from the brief
const CLUSTER_SCROLL_STEPS = 5; // count, from the brief
const SCROLL_INCREMENTS = 12; // scrollBy calls per scroll step, one per animation frame
const LOGIN_STATUSES = [401, 403]; // HTTP statuses meaning "not logged in"
const HTTP_ERROR_MIN = 400; // first HTTP error status
const HTTP_NO_RESPONSE = 0; // status reported when the navigation produced no response
const SCROLL_POLL_MS = 20; // ms between checks that the last scroll increment is applied
export const FRAME_WINDOW_MS = 1500; // ms of frame intervals recorded per scroll step
export const KEEP_WAIT_MS = 3500; // ms a full page load step waits after its measurement, so that the Photos first-screen script keeps the screen for the next run: 3000 ms (KEEP_DELAY_MS, src/services/FirstScreen.ts in the Photos fork) plus 500 ms of margin

export class FatalError extends Error {}

async function assertReachable(page, response) {
  const status = response ? response.status() : HTTP_NO_RESPONSE;
  if (LOGIN_STATUSES.includes(status) || (await page.evaluate(isLoginPage))) {
    throw new FatalError('login failed');
  }
  if (status === HTTP_NO_RESPONSE || status >= HTTP_ERROR_MIN) {
    throw new Error(`cannot reach page: HTTP ${status}`);
  }
}

async function navigate(ctx, route) {
  const url = new URL(route, ctx.base).href;
  const response = await ctx.page.goto(url, { waitUntil: 'domcontentloaded', timeout: STEP_TIMEOUT_MS });
  await assertReachable(ctx.page, response);
}

function openTimeline(ctx) {
  return navigate(ctx, ROUTE_TIMELINE);
}

function openFaces(ctx) {
  return navigate(ctx, ROUTE_FACES);
}

// A full page load of the URL the previous step reached.
function reopenPage(ctx) {
  return navigate(ctx, ctx.page.url());
}

async function clickFirst(ctx, selector) {
  const element = await ctx.page.$(selector);
  if (!element) {
    throw new Error(`nothing matches ${selector}`);
  }
  await element.click();
}

function openFirstPerson(ctx) {
  return clickFirst(ctx, COVER_SELECTOR);
}

function openFirstPhoto(ctx) {
  return clickFirst(ctx, TILE_LINK_SELECTOR);
}

function viewerShown(ctx) {
  return ctx.page.evaluate(imageLoaded, VIEWER_IMAGE_SELECTOR);
}

function viewerGone(ctx) {
  return ctx.page.evaluate(elementAbsent, VIEWER_SELECTOR);
}

async function pressEscapeIfOpen(ctx) {
  if (await viewerGone(ctx)) {
    throw new Error('viewer not open');
  }
  await ctx.page.keyboard.press('Escape');
}

// Starts the scroll and its frame window; resolves once the last increment is applied,
// while frame sampling goes on. A sampling rejection becomes {error}, which the
// runner turns into a step fault.
async function startScroll(ctx) {
  const sampling = ctx.page.evaluate(scrollAndSample, SCROLL_SELECTOR, ctx.viewport.height, SCROLL_INCREMENTS, FRAME_WINDOW_MS);
  ctx.framesPromise = sampling.catch((err) => ({ error: err.message }));
  const deadline = Date.now() + STEP_TIMEOUT_MS;
  while (!(await ctx.page.evaluate(scrollApplied))) {
    if (Date.now() > deadline) {
      throw new Error('scroll did not finish');
    }
    await sleep(SCROLL_POLL_MS);
  }
}

async function viewerOpenChecks(ctx) {
  return { viewer_open: !(await viewerGone(ctx)), image_loaded: await viewerShown(ctx) };
}

async function viewerClosedChecks(ctx) {
  const stats = await ctx.page.evaluate(tileStats, TILE_SELECTOR, SCROLL_SELECTOR, KEPT_SELECTOR);
  return { viewer_closed: await viewerGone(ctx), grid_after_close: stats.visible > 0 };
}

function scrollSteps(count, grid) {
  return Array.from({ length: count }, (_, i) => ({ name: `scroll_${i + 1}`, action: startScroll, grid, scroll: true }));
}

// pageLoad marks a full page load: its shown times are taken inside the page from the start of the navigation, and the page keeps its first screen for the next load.
const LOAD_TIMELINE = { name: 'load', action: openTimeline, grid: TILE_SELECTOR, pageLoad: true };
const LOAD_FACES = { name: 'load', action: openFaces, grid: COVER_SELECTOR, pageLoad: true };
const OPEN_PERSON = { name: 'open_person', action: openFirstPerson, grid: TILE_SELECTOR };
const LOAD_PERSON = { name: 'load_person', action: reopenPage, grid: TILE_SELECTOR, pageLoad: true };

// A step: action(ctx) does the work; the runner then waits for "settled" (network
// quiet, `ready(ctx)` true, and, when `grid` is set, tiles of that selector visible
// and none still loading). `scroll` adds the frame-time probe. `check(ctx)` returns
// booleans; a false one is a fault. An action that throws is a step fault.
export const SCENARIOS = {
  timeline: [LOAD_TIMELINE, ...scrollSteps(TIMELINE_SCROLL_STEPS, TILE_SELECTOR)],
  faces: [LOAD_FACES],
  cluster: [LOAD_FACES, OPEN_PERSON, ...scrollSteps(CLUSTER_SCROLL_STEPS, TILE_SELECTOR)],
  person: [LOAD_FACES, OPEN_PERSON, LOAD_PERSON],
  viewer: [
    LOAD_FACES,
    OPEN_PERSON,
    { name: 'open_viewer', action: openFirstPhoto, ready: viewerShown, grid: null, check: viewerOpenChecks },
    { name: 'close_viewer', action: pressEscapeIfOpen, ready: viewerGone, grid: TILE_SELECTOR, check: viewerClosedChecks },
  ],
};
