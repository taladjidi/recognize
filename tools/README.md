# tools

## Benchmarking the Faces UI

Headless, read-only (PROPFIND and GET only). Replays the requests the deployed
Photos fork makes; see the comments in `bench_faces.py` for the source lines.

One-time, create an app password (sudo; the file stays 0600 in your home):

    mkdir -p ~/.config/nc-bench && (umask 077; sudo -u apache php /usr/share/nextcloud/occ user:auth-tokens:add --name=headless-bench tangui | tail -1 > ~/.config/nc-bench/tangui)

Also needed: the recognize DAV plugin refuses Basic-auth requests without an
`X-Recognize-Api-Key` (the browser gets one from the page state). It is valid
24 h, so regenerate when the bench starts answering 403:

    (umask 077; sudo -u apache php tools/gen_bench_apikey.php > ~/.config/nc-bench/recognize-api-key)

Client side (results go to `bench-results/<UTC>-<scenario>.json`, gitignored):

    tools/bench_faces.py --scenario all --runs 3
    tools/bench_faces.py --scenario overview --max-covers 200          # quick
    tools/bench_faces.py --scenario overview --cover-size 256          # sensitivity check
    tools/bench_faces.py --scenario overview --compare bench-results/<old>.json

`--api python` replays the JSON path the Photos fork uses now (faces-token, then
`/recognize-api/v1/clusters` with Bearer auth, covers, paged cluster fetch); the
grid thumbnails are still Nextcloud previews. Results go to `*-python.json`; the
metric names match the DAV ones, so `--compare` works across modes. Adds `token_ms`
and `covers_null`. Same Basic-auth app password, no API key needed:

    tools/bench_faces.py --api python --scenario all --runs 2
    tools/bench_faces.py --api python --scenario overview --compare bench-results/<dav>.json

Grid thumbnails, PHP preview vs the nginx-served `python/thumbs.py` file on the
same file ids (from the largest clusters), p50/p95/max and bytes per run:

    tools/bench_thumbs.py --n 120 --runs 3

Run 1 is reported apart (cold-ish); the median is over runs 2..N. HTTP/1.1 with
10 workers, so compare tool runs with each other, not with browser timings.

Server side (which part is the database), run as the web user:

    sudo -u apache php tools/probe_faces_timing.php tangui [clusterId]

## Re-detecting EXIF-rotated photos

`redetect_rotated.py` re-runs face detection on photos with an EXIF rotation, updating
detections in place so names and manual edits stay (details in its docstring). Dry run first:

    sudo -u apache /usr/share/nextcloud/apps/recognize/python/.venv/bin/python \
        tools/redetect_rotated.py /usr/share/nextcloud/apps/recognize/python/nc_config.json --dry-run --limit 50

Add `--requeue-faceless` to instead queue rotated photos that have no detection at all
(the old code often found no face in them) for the daemon; no model needed.

Re-queuing a rotated photo that already has detections does not fix it:
`InternalController::results` keeps a file's existing faces (and their clusters) and
inserts nothing, so the old sideways boxes stay. This tool is the way to fix those.
Files listed as "needs review" have a new face overlapping a named or removed one that
did not match it; nothing was inserted there, so check them by hand.

## Syncing with upstream

`tools/sync-upstream.sh` merges the upstream stable branch whose `info.xml` range
covers the server's Nextcloud major (read from `/usr/share/nextcloud/version.php`).
It adds the `upstream` remote if missing and fetches it.

    tools/sync-upstream.sh --dry-run   # count new commits, list conflicts; no refs or files change
    tools/sync-upstream.sh             # clean tree only: branch sync/upstream-<branch>-<date>, merge

Conflicts on files this fork deleted (the Node/TFJS classifiers, the PHP queue,
InstallDeps, model download) are resolved by keeping them deleted, one line each.
rerere is enabled, so hand resolutions recorded once are replayed. If conflicts
remain, the script lists them and exits 2: resolve, `git add`, `git commit`.
Then check new upstream files for references to deleted classes
(`git grep -lE 'Classifiers\\|QueueService|FsActionService|InstallDeps|DownloadModelsService' -- lib appinfo`),
bump `<version>` in `appinfo/info.xml` (fork major = upstream major + 100, so the
app store never replaces the fork), and rebuild `js/` with `npm run build`.

## Measuring face clustering on real embeddings

`tools/faces_eval/` measures how well `python/clustering.py` puts faces in the right
person, on a dump of a real library. Nothing is written to the database.

    # as a user who can read nc_config.json (apache): dump one user's detections and titles
    python tools/faces_eval/dump_faces.py USER --out faces.npz
    # anywhere: hide 30% of every cluster, run the production clustering, see where they end
    python tools/faces_eval/holdout_eval.py faces.npz --people "Title A,Title B" \
        [--holdout 0.3] [--repeats 3] [--seed 0] [--out result.json]

`--people` names clusters whose members you have checked by eye; they get their own
rows, and their genuine/impostor distances give the verification rates (TAR at fixed
FAR). Each hidden face ends CORRECT (its own cluster, followed through merges),
WRONG_NAMED / WRONG_UNNAMED (another existing cluster), NEW (a cluster the run created)
or STUCK (still unassigned). Hidden faces had already been clustered once, so the result
is an upper bound for the faces that are unassigned today; for those only counts are
reported. `--holdout 0` runs the clustering on the library as it is.

The dump holds face embeddings and cluster titles: keep it out of the repo.

## Checking Photos in a real browser

`tools/browser/nc_browser.mjs` drives headless Chromium through the Photos pages and
reports, per step, what a user would see: time until the page is quiet, time until the
first tile image (`first_tile_ms`) and until every in-view tile shows its image
(`shown_ms`; taken inside the page on every frame for a full page load, polled every 50
ms for a step within a page), tiles shown or blank, frame rate while scrolling, requests
(count, bytes, slowest, failed), console errors and long tasks. Install once with `npm
ci` in `tools/browser/`.

    node tools/browser/nc_browser.mjs --scenario timeline|faces|cluster|viewer|all \
        [--runs N] [--base URL] [--user NAME] [--token-file PATH] [--viewport WxH] [--photos-dir DIR] [--trace]

It logs in with an app password read from the token file (never printed; the output is
checked for it before exit). Exit code: 0 clean, 1 login or setup failure, 2 usage, 3
the site showed a fault (a `FAULT` line says which step and why); a step other than a
scroll whose content is shown after more than 1,000 ms, or never, is a fault. Each run
writes `bench-results/<utc>-browser/` (`result.json`, a screenshot per faulty step).

The tool cannot change the site: only GET, HEAD, OPTIONS, PROPFIND, REPORT and SEARCH
requests to the base origin leave the browser; everything else is aborted and listed as
`BLOCKED`. Other hosts are unreachable (dead proxy), popups are closed, WebSockets are
replaced by a stub and the service worker is bypassed, so repeat visits use the HTTP
cache only. Run 1 starts with an empty profile; later runs of the same call reuse it.

`--photos-dir DIR` measures a locally built Photos app against the live server: requests
for `/apps/photos/js|css/...` and `/extra-apps/photos/js|css/...` (an app installed
outside the server root) are answered from `DIR/js` and `DIR/css` (so the build must
have the live app's entry names). A file missing there is answered 404, never
fetched from the site, so two builds cannot mix; the server code stays the live one.
The run prints `OVERRIDE served N missing M` and `result.json` has `photos_override`
with the missing pathnames. `served 0` means nothing was replaced and the run measured
the deployed app: it ends as a fault (exit 3).

Tests: `node --test tools/browser/nc_browser.test.mjs`.
