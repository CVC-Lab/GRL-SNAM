// pages/smoke.mjs — the assembled Pages site in a real (headless) Chrome, before it deploys. Modelled
// on libcvc's src/arigl/web/test/arigl_web_smoke.mjs, whose server and DevTools driver it follows.
//
//   node pages/smoke.mjs --site _site --chrome <chrome or chromium> [--base /GRL-SNAM/] [--shots DIR]
//        [--learn learn/] [--no-learn] [--scrub scrub/] [--city-scrub scrub-austin/]...
//        [--coph coph/live/] [--coph-native coph/native/] [--no-landing]
//
// It serves the site at --base (the project site's path on github.io) on 127.0.0.1, with an
// ordinary site's headers: no COOP/COEP, as GitHub Pages sends none (the single-threaded ariglx-web
// needs none), and a strict Content-Security-Policy (no inline code or style, no eval, nothing from
// another origin but, for a scrub page on a city, the cvcpkg registry the city comes from), so a
// pass also says the pages fetch only from their own origin, and a city's page from the registry
// too. Then:
//
//   - the landing page: every link and image on the site itself must be there (--no-landing skips
//     it, for a site whose landing page is not GRL-SNAM's), and so must the CoPH poster's
//     (coph/: its links, images and walkthrough video) when the site has one;
//   - the learn page (--learn, the path under --base; learn/ by default): grl-snam ariadne learn
//     must start in the page (main.py says so on stderr), its frames must run, and the learn-report
//     it makes in the page (?arg=--report, read back from the page's file system) must hold
//     claims; no Python traceback, no CSP violation (--no-learn skips it);
//   - the scrub page (--scrub, the path under --base; none unless given): grl-snam ariadne scrub
//     --view must start in the page, show a checkpoint of the runs it was given (its stderr says
//     which), draw a 3-D world, the one they were deployed on (it says which, or that its own
//     libcvc built another; Austin comes from cvcpkg.org), draw its cars with the Humvee's model
//     when the page ships it, run its frames, and still run 5 s later; no traceback, no CSP
//     violation. It says how many frames a second the page ran (headless Chrome's software GL
//     here, so a floor, not the figure a GPU gets);
//   - each scrub page on a city (--city-scrub, the path under --base, as many as given: the runs
//     deployed in Austin, assemble.py --scrub-austin's scrub-austin/): the same, its city fetched
//     from cvcpkg.org, so its connect-src has the registry too;
//   - the CoPH page (--coph, the path under --base: assemble.py --coph's coph/live/), once per
//     demo it has (?demo=crossing, ?demo=hazard, ?demo=coverage): grl-snam ariadne coph must
//     start in the page on that demo's run file (its stderr says which, and the size it draws
//     at), run its frames
//     with the walkthrough playing, and still run 5 s later; no traceback, no CSP violation. It
//     says the frames a second, as for scrub;
//   - the CoPH page's native arm (--coph-native, the path under --base: assemble.py
//     --coph-native's coph/native/): libcvc's crossing demo must start in the page
//     (pages/coph_native.py says so on stderr), compute the crossing as it runs (its stderr says
//     the simulated time and the packets every 150 frames: the time must move on and packets be
//     sent), and still run 5 s later; no traceback, no CSP violation.
//
// --shots writes each page as DIR/<name>.png. Exit status 0 when every case passes.
//
// Nothing waits on Chrome longer than GRL_SNAM_SMOKE_TIMEOUT_MS (600000 ms): a page that does not
// get where a check needs it, a call DevTools does not answer (a wedged main thread, a dropped
// socket), a tab Chrome does not open, each fails the checks still to come on that page, saying
// what it waited for, and the smoke goes on to the next page. A screenshot that does not come is
// said, not failed: it is not a check.
//
// A page that Chrome stops answering on is tried once more, in a Chrome started again: what wedges
// is not always the page. On CI's software GL, Chrome once (2026-12-17) stopped answering from the
// first page that draws on: every tab's main thread, every screenshot, page after page, in a
// Chrome whose own endpoint still answered. The second try's checks are the ones that count; a
// page that wedges every Chrome still fails, and the next page gets a fresh Chrome too.

import {spawn, spawnSync} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';

const argv = process.argv.slice(2);
const opt = (name, dflt) => {
  const i = argv.indexOf(name);
  return i >= 0 ? argv[i + 1] : dflt;
};
const SITE = opt('--site'), CHROME = opt('--chrome'), SHOTS = opt('--shots');
const BASE = opt('--base', '/GRL-SNAM/'), LEARN = opt('--learn', 'learn/'), SCRUB = opt('--scrub');
const CITY_SCRUBS = argv.flatMap((a, i) => a === '--city-scrub' ? [argv[i + 1]] : []);
const COPH = opt('--coph'), COPH_NATIVE = opt('--coph-native');
const LANDING = !argv.includes('--no-landing'), DO_LEARN = !argv.includes('--no-learn');
const sub = p => p === undefined || (p.endsWith('/') && !p.startsWith('/'));
if (!SITE || !CHROME || !BASE.startsWith('/') || !BASE.endsWith('/') || !sub(LEARN) ||
    !sub(SCRUB) || !sub(COPH) || !sub(COPH_NATIVE) ||
    !CITY_SCRUBS.every(p => p !== undefined && sub(p))) {
  console.error('usage: smoke.mjs --site DIR --chrome PATH [--base /PATH/] [--shots DIR] ' +
                '[--learn PATH/] [--no-learn] [--scrub PATH/] [--city-scrub PATH/]... ' +
                '[--coph PATH/] [--coph-native PATH/] [--no-landing]');
  process.exit(2);
}
const TIMEOUT_MS = Number(process.env.GRL_SNAM_SMOKE_TIMEOUT_MS || 600000);

// `promise`, or a rejection saying what it waited for once `ms` have gone by.
function within(ms, what, promise) {
  let t;
  const late = new Promise((_, rej) => {
    t = setTimeout(() => rej(new Error(`${what}: no answer in ${Math.round(ms / 1000)} s`)), ms);
  });
  return Promise.race([promise, late]).finally(() => clearTimeout(t));
}

// A scrub page on a city may also reach the registry: runs deployed on a data world (Austin) are
// drawn on the city the deploy fetched, a cvcpkg package, which the page's data store fetches from
// cvcpkg.org (it lets any origin read a public package). Every other page reaches nothing else.
const REGISTRY = 'https://cvcpkg.org';
const csp = connect => "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; " +
                       `style-src 'self'; connect-src ${connect}; img-src 'self' data: blob:`;
const CSP = csp("'self'"), CITY_CSP = csp(`'self' ${REGISTRY}`);
const TYPES = {'.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css',
               '.wasm': 'application/wasm', '.json': 'application/json', '.ari': 'text/plain',
               '.py': 'text/plain', '.zip': 'application/zip', '.png': 'image/png',
               '.jpg': 'image/jpeg', '.jsonl': 'text/plain', '.md': 'text/markdown',
               '.npz': 'application/octet-stream', '.mp4': 'video/mp4'};

function fileFor(urlPath) {
  const p = decodeURIComponent(urlPath);
  if (!p.startsWith(BASE) || p.includes('..')) return null;
  let f = path.join(SITE, p.slice(BASE.length));
  if (fs.existsSync(f) && fs.statSync(f).isDirectory()) f = path.join(f, 'index.html');
  return fs.existsSync(f) && fs.statSync(f).isFile() ? f : null;
}

const server = http.createServer((req, res) => {
  const f = fileFor(new URL(req.url, 'http://x').pathname);
  if (!f) {
    res.writeHead(404, {'Content-Type': 'text/plain'});
    res.end('not found');
    return;
  }
  const city = CITY_SCRUBS.some(p => req.url.startsWith(BASE + p));
  res.writeHead(200, {'Content-Type': TYPES[path.extname(f)] || 'application/octet-stream',
                      'Cache-Control': 'no-cache',
                      'Content-Security-Policy': city ? CITY_CSP : CSP});
  fs.createReadStream(f).pipe(res);
});
await new Promise(r => server.listen(0, '127.0.0.1', r));
const ORIGIN = `http://127.0.0.1:${server.address().port}`;

const results = [];
let held = null;  // a page's try's checks, held until it is known whether they count (tryPage)
const record = (name, ok, detail) => {
  if (held) {
    held.push([name, ok, detail]);
    return;
  }
  results.push({name, ok});
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '\n      ' + detail : ''}`);
};

// ── the landing page: its own links and images resolve ─────────────────────────────────────────
if (LANDING) {
  const html = fs.readFileSync(path.join(SITE, 'index.html'), 'utf8');
  const refs = [...html.matchAll(/(?:href|src)="([^"#]+)"/g)].map(m => m[1])
                 .filter(r => !/^[a-z]+:/i.test(r));
  const missing = [];
  for (const r of new Set(refs)) {
    const resp = await fetch(new URL(r, ORIGIN + BASE));
    if (!resp.ok) missing.push(`${r} (HTTP ${resp.status})`);
  }
  record(`the landing page's ${new Set(refs).size} links and images on the site resolve`,
         refs.length > 0 && missing.length === 0, missing.join(', '));
  // The CoPH poster (pages/site/coph/): its own links, images and video.
  const coph = path.join(SITE, 'coph', 'index.html');
  if (fs.existsSync(coph)) {
    const page = fs.readFileSync(coph, 'utf8');
    const own = [...page.matchAll(/(?:href|src|poster)="([^"#]+)"/g)].map(m => m[1])
                  .filter(r => !/^[a-z]+:/i.test(r));
    const gone = [];
    for (const r of new Set(own)) {
      const resp = await fetch(new URL(r, ORIGIN + BASE + 'coph/'));
      if (!resp.ok) gone.push(`${r} (HTTP ${resp.status})`);
    }
    record(`the CoPH poster's ${new Set(own).size} links, images and video resolve`,
           own.includes('walkthrough.mp4') && gone.length === 0, gone.join(', '));
  }
}

// ── Chrome, headless, its DevTools endpoint on a port it picks ─────────────────────────────────
// One at a time, each in a profile of its own; stopChrome ends it and deletes the profile (Chrome
// writes it until it has exited), restartChrome starts the next.
let chrome = null, profile = null, devtools = null;
let chromeGone = null;  // why Chrome stopped opening tabs: each tab after fails with it
async function startChrome() {
  profile = fs.mkdtempSync(path.join(os.tmpdir(), 'grl-snam-smoke-'));
  const proc = chrome = spawn(CHROME, [
    '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
    '--no-first-run', '--no-default-browser-check', '--no-sandbox',
    '--enable-unsafe-swiftshader', '--use-angle=swiftshader', '--ignore-gpu-blocklist',
    '--window-size=1280,860', 'about:blank'], {stdio: ['ignore', 'ignore', 'pipe']});
  devtools = await new Promise((resolve, reject) => {
    let err = '';
    const t = setTimeout(() => reject(new Error('Chrome did not start:\n' + err)), 30000);
    proc.stderr.on('data', d => {
      err += d;
      const m = /DevTools listening on (ws:\/\/[^\s]+)/.exec(err);
      if (m) { clearTimeout(t); resolve(new URL(m[1])); }
    });
    proc.on('exit', c => reject(new Error(`Chrome exited (${c}):\n` + err)));
  });
  chromeGone = null;
}
async function stopChrome() {
  const proc = chrome, dir = profile;
  chrome = profile = null;
  if (proc) {
    const ended = () => proc.exitCode !== null || proc.signalCode !== null;
    const exited = s => ended() ? Promise.resolve() : Promise.race([
      new Promise(r => proc.once('exit', r)), new Promise(r => setTimeout(r, s * 1000))]);
    // On Windows, ending the browser leaves its renderers and GPU process running: end the tree.
    const kill = signal => process.platform === 'win32'
      ? spawnSync('taskkill', ['/pid', String(proc.pid), '/t', '/f'], {stdio: 'ignore'})
      : proc.kill(signal);
    kill('SIGTERM');
    await exited(5);
    if (!ended()) {  // a wedged Chrome may not end when asked
      kill('SIGKILL');
      await exited(5);
    }
  }
  if (dir) try { fs.rmSync(dir, {recursive: true, force: true}); } catch (e) {}
}
async function restartChrome() {
  await stopChrome();
  await startChrome();
}
await startChrome();

// Why Chrome stopped answering on the page being tried, if it did: a Runtime.evaluate it left
// unanswered or failed, or a tab it would not open (tryPage tries the page once more).
let stuck = null;

// A tab driven through its own DevTools socket: it opens blank, gets a listener that records the
// page's CSP violations (injected by DevTools, so the policy does not apply to it), then goes to
// the URL. Every call has a time limit (TIMEOUT_MS unless given one). A tab that cannot be opened,
// or whose socket closes, still comes back: its calls all fail at once, saying why, so its checks
// fail rather than the smoke stopping.
async function openPage(url) {
  const where = url.slice(ORIGIN.length);
  let ws = null, target = null, id = 0;
  // Why the socket is no use (every call fails with it), and the Runtime.evaluate that went
  // unanswered (every evaluate fails with it).
  let gone = chromeGone && `Chrome opens no more tabs (${chromeGone})`;
  let wedged = null;
  const pending = new Map();
  const send = (method, params = {}, ms = TIMEOUT_MS) => {
    if (gone) return Promise.reject(new Error(gone));
    const n = ++id;
    return within(ms, `${method} on ${where}`, new Promise((res, rej) => {
      pending.set(n, {res, rej});
      ws.send(JSON.stringify({id: n, method, params}));
    })).finally(() => pending.delete(n));
  };
  // Runtime.evaluate runs on the page's main thread: once one goes unanswered, the next would
  // wait as long again, so it fails at once instead. Other calls (a screenshot) are still tried.
  const evaluate = async (expr, ms = TIMEOUT_MS) => {
    if (wedged) throw new Error(wedged);
    let m;
    try {
      m = await send('Runtime.evaluate', {expression: expr, returnByValue: true,
                                          awaitPromise: true}, ms);
    } catch (e) {
      wedged = e.message;
      stuck = stuck || e.message;
      throw e;
    }
    return m.result && m.result.result ? m.result.result.value : undefined;
  };
  if (!gone) {
    try {
      target = await within(TIMEOUT_MS, `Chrome's /json/new for ${where}`,
          fetch(`http://${devtools.host}/json/new?about:blank`, {method: 'PUT'}).then(r => r.json()));
    } catch (e) {
      gone = chromeGone = e.message;
    }
  }
  if (!gone) {
    try {
      ws = new WebSocket(target.webSocketDebuggerUrl);
      await within(TIMEOUT_MS, `the DevTools socket for ${where}`,
          new Promise((res, rej) => {
            ws.onopen = res;
            ws.onerror = () => rej(new Error(`the DevTools socket for ${where} did not open`));
          }));
      ws.onmessage = e => {
        const m = JSON.parse(e.data);
        if (m.id && pending.has(m.id)) pending.get(m.id).res(m);
      };
      ws.onclose = () => {
        gone = gone || `the DevTools socket for ${where} closed`;
        for (const p of pending.values()) p.rej(new Error(gone));
      };
      await send('Page.enable');
      await send('Page.addScriptToEvaluateOnNewDocument', {
        source: 'window.__csp = []; document.addEventListener("securitypolicyviolation", ' +
                'e => window.__csp.push(e.effectiveDirective + " " + (e.blockedURI || "inline")));'});
      await send('Page.navigate', {url});
    } catch (e) {
      gone = gone || e.message;
    }
  }
  if (gone) stuck = stuck || gone;
  const close = async () => {
    gone = gone || `${where} is closed`;
    if (ws) ws.close();
    if (target) {
      await within(TIMEOUT_MS, `Chrome's /json/close for ${where}`,
          fetch(`http://${devtools.host}/json/close/${target.id}`)).catch(() => {});
    }
  };
  // The page as a PNG, if Chrome gives one; it says so when one does not come, or comes slowly.
  const screenshot = async file => {
    const t0 = Date.now();
    try {
      const m = await send('Page.captureScreenshot', {format: 'png'});
      if (m.result && m.result.data) fs.writeFileSync(file, Buffer.from(m.result.data, 'base64'));
      else console.log(`      no ${path.basename(file)}: ${JSON.stringify(m.error || m)}`);
      if (Date.now() - t0 > 10000) {
        console.log(`      ${path.basename(file)} took ${((Date.now() - t0) / 1000).toFixed(1)} s`);
      }
    } catch (e) {
      console.log(`      no ${path.basename(file)}: ${e.message}`);
    }
  };
  return {evaluate, screenshot, close};
}

// The page's state (arigl-web.js's window.ariadneWeb) until `done` holds or the page fails. Each
// evaluate may take only what is left of TIMEOUT_MS: a page that stops answering is a timeout, with
// the last state it gave and what went unanswered as its status, not a hang.
async function watch(page, done) {
  const until = Date.now() + TIMEOUT_MS;
  let v = null;
  for (;;) {
    let s;
    try {
      s = await page.evaluate(
          'JSON.stringify(window.ariadneWeb ? {state: ariadneWeb.state, log: ariadneWeb.log,' +
          ' csp: window.__csp || [], warnings: ariadneWeb.warnings || [],' +
          ' status: document.getElementById("status").textContent} : null)',
          Math.max(until - Date.now(), 1000));
    } catch (e) {
      return {log: [], csp: [], warnings: [], ...v, state: 'timeout', status: e.message};
    }
    v = s ? JSON.parse(s) : null;
    if (v && (done(v) || v.state === 'failed' || v.state === 'ended')) return v;
    if (Date.now() > until) return v || {state: 'timeout', log: [], csp: [], warnings: []};
    await new Promise(r => setTimeout(r, 500));
  }
}

// The page's frames a second over 3 s, from its own animation frames (each runs one frame).
async function framesASecond(page, name) {
  try {
    const fps = await page.evaluate(
        'new Promise(res => { let n = 0; const t0 = performance.now(); const f = t => { ++n; ' +
        'if (t - t0 < 3000) requestAnimationFrame(f); else res(n / ((t - t0) / 1000)); }; ' +
        'requestAnimationFrame(f); })');
    console.log(`      ${name} runs at ${Number(fps).toFixed(1)} frames a second here`);
  } catch (e) {
    console.log(`      ${name}: no frames a second: ${e.message}`);
  }
}

// A "still running" check's detail: the state, and why when it is not running.
const stateOf = v => v.state === 'running' ? v.state : `${v.state}: ${v.status || ''}`;

// One page's checks, `run` (which opens the page and closes it). When Chrome stopped answering on
// it, its checks are dropped, Chrome is started again and the page tried once more; that try's
// checks count, and when Chrome stopped answering on it too, the next page gets a Chrome started
// again as well.
async function tryPage(name, run) {
  for (let tries = 1; ; ++tries) {
    stuck = null;
    held = [];
    let threw = null;
    try {
      await run();
    } catch (e) {
      threw = e;
    }
    const checks = held;
    held = null;
    if (stuck && !threw && tries === 1) {
      console.log(`TRY   ${name}: Chrome stopped answering (${stuck}), so this try's ` +
                  `${checks.length} checks do not count: the page is tried again in a new Chrome`);
      await restartChrome();
      continue;
    }
    for (const c of checks) record(...c);
    if (threw) throw threw;
    if (stuck) await restartChrome();
    return;
  }
}

if (SHOTS) fs.mkdirSync(SHOTS, {recursive: true});
let failed = false;
try {
  if (LANDING) await tryPage('the landing page', async () => {
    const landing = await openPage(ORIGIN + BASE);
    await new Promise(r => setTimeout(r, 1500));
    const csp = await landing.evaluate('JSON.stringify(window.__csp || [])')
                       .then(JSON.parse).catch(e => e);
    record('the landing page loads under a strict CSP', Array.isArray(csp) && csp.length === 0,
           Array.isArray(csp) ? csp.join(', ') : String(csp.message || csp));
    if (SHOTS) await landing.screenshot(path.join(SHOTS, 'landing.png'));
    await landing.close();
  });

  // learn/, writing its report into the page's file system (the page's own directory, since
  // main.py runs the port there; the page writes each file at its URL path).
  if (DO_LEARN) await tryPage('learn', async () => {
    const t0 = Date.now();
    const page = await openPage(`${ORIGIN}${BASE}${LEARN}?arg=--report&arg=report.json`);
    const v = await watch(page, v => v.log.some(l => /^grl-snam: learn: running/.test(l)));
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    const started = v.log.find(l => /^grl-snam: learn: started in/.test(l)) || '';
    const tb = v.log.findIndex(l => /^Traceback/.test(l));
    const running = v.state === 'running' && v.log.some(l => /^grl-snam: learn: running/.test(l));
    record(`learn starts in the page and runs its frames (${secs} s; ${started})`,
           running && tb < 0,
           running && tb < 0 ? '' : `state ${v.state}: ${v.status || ''}\n      ` +
             v.log.slice(tb >= 0 ? tb : -25).join('\n      '));
    // Its frames keep running: an exception in a frame hook would close the document.
    await new Promise(r => setTimeout(r, 5000));
    const later = await watch(page, () => true);
    record('learn is still running 5 s later, with no CSP violation',
           later.state === 'running' && later.csp.length === 0 &&
             !later.log.some(l => /^Traceback/.test(l)),
           `state ${stateOf(later)}; csp ${later.csp.join(', ')}; warnings ${later.warnings.length}`);
    const report = await page.evaluate(
        `(() => { try { return FS.readFile(${JSON.stringify(BASE + LEARN + 'report.json')}, ` +
        `{encoding: 'utf8'}); } catch (e) { return 'ERROR ' + e; } })()`)
        .catch(e => 'ERROR ' + e.message);
    let summary = null;
    try { summary = JSON.parse(report).summary; } catch (e) {}
    record('learn-report, made in the page, holds claims',
           summary !== null && summary.pass + summary.fail > 0,
           summary ? `pass ${summary.pass}, fail ${summary.fail}` : String(report).slice(0, 300));
    if (later.warnings.length) console.log('      warnings: ' + later.warnings.slice(0, 5).join(' | '));
    if (SHOTS) await page.screenshot(path.join(SHOTS, 'learn.png'));
    await page.close();
  });

  // scrub/: the runs deployed at build time, viewed. Its stderr says how many runs and data sets
  // it has ("scrub: 15 runs in 3 data sets (retrain, fixed/retrain, world-units/retrain)"), names the checkpoint it
  // shows ("scrub: retrain/seed0: checkpoint 22 of 41: step 2100, the pick; ...") and, once the
  // world is in (a frame after it starts; a city once it has been fetched), whether it is the one
  // the runs drove on ("scrub: the world is the one deployed on (... compared)", "scrub: this
  // world is not quite the one deployed on: ...") or why there is none ("scrub: no 3-D world: ...").
  // The default scrub page, then each on a city: one case each, named in its records.
  const scrubs = [...(SCRUB ? [SCRUB] : []), ...CITY_SCRUBS];
  const scrubName = where => where === SCRUB ? 'scrub' : `scrub ${where}`;
  for (const where of scrubs) await tryPage(scrubName(where), async () => {
    const name = scrubName(where);
    const t0 = Date.now();
    const page = await openPage(`${ORIGIN}${BASE}${where}`);
    const v = await watch(page, v => v.log.some(l => /^grl-snam: scrub: running/.test(l)));
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    const started = v.log.find(l => /^grl-snam: scrub: started in/.test(l)) || '';
    const tb = v.log.findIndex(l => /^Traceback/.test(l));
    const running = v.state === 'running' && v.log.some(l => /^grl-snam: scrub: running/.test(l));
    record(`${name} starts in the page and runs its frames (${secs} s; ${started})`,
           running && tb < 0,
           running && tb < 0 ? '' : `state ${v.state}: ${v.status || ''}\n      ` +
             v.log.slice(tb >= 0 ? tb : -25).join('\n      '));
    const shown = v.log.map(l => /^scrub: (.+?): checkpoint (\d+) of (\d+): step ([^,;\s]+)/.exec(l))
                       .filter(Boolean).pop();
    // A city comes a while after the page starts (fetched, then decoded): wait for the line.
    const WORLD = /^scrub: (no 3-D world|the windows alone|this world is not|the world is the one)/;
    const w = await watch(page, v => v.log.some(l => WORLD.test(l)));
    const world = w.log.find(l => WORLD.test(l)) || '';
    const came = ((Date.now() - t0) / 1000).toFixed(1);
    const sets = (v.log.find(l => /^scrub: \d+ runs in \d+ data sets/.test(l)) || '').slice(7);
    record(`${name} shows a checkpoint of the runs deployed at build time`,
           shown !== undefined && Number(shown[3]) > 1 && sets !== '',
           shown ? `${shown[1]}: checkpoint ${shown[2]} of ${shown[3]}, step ${shown[4]}; ${sets}`
                 : 'no "scrub: ...: checkpoint k of n" line');
    await framesASecond(page, name);
    await new Promise(r => setTimeout(r, 2000));
    const later = await watch(page, () => true);
    // The page builds the runs' world again with its own libcvc: it must be the one they drove on
    // (scrub --view compares its record field by field, the navigator's grid among them; a grid
    // that differs in a few cells, as the page's wasm libcvc rasterizes it, is still that world).
    const differs = later.log.find(l => /^scrub: this world is not quite the one deployed on/.test(l));
    const same = later.log.find(l => /^scrub: the world is the one deployed on/.test(l));
    record(`${name} draws the world its runs were deployed on (in ${came} s)`,
           differs === undefined && same !== undefined,
           differs ? later.log.slice(later.log.indexOf(differs), later.log.indexOf(differs) + 4)
                       .join(' / ') : same || world || 'no line says whether the 3-D world came');
    // A page that ships the Humvee's model (assemble.py --vehicle-model) draws the cars with it.
    const shipped = fs.existsSync(path.join(SITE, where, 'share/cvc-scenes/shared/Humvee.glb'));
    const cars = later.log.find(l => /^scrub: the cars are /.test(l)) || '';
    record(`${name} draws its cars${shipped ? " with the Humvee's model" : ''}`,
           shipped ? cars === "scrub: the cars are the Humvee's model" : cars !== '',
           cars || world || 'no "scrub: the cars are ..." line');
    record(`${name} is still running 5 s later, with no CSP violation`,
           later.state === 'running' && later.csp.length === 0 &&
             !later.log.some(l => /^Traceback/.test(l)),
           `state ${stateOf(later)}; csp ${later.csp.join(', ')}; warnings ${later.warnings.length}`);
    if (later.warnings.length) console.log('      warnings: ' + later.warnings.slice(0, 5).join(' | '));
    // scrub.png, as before; a city's page by its path (scrub-austin/ -> scrub-austin.png).
    const shot = where === SCRUB ? 'scrub.png' : `${where.slice(0, -1).replace(/\//g, '-')}.png`;
    if (SHOTS) await page.screenshot(path.join(SHOTS, shot));
    await page.close();
  });

  // coph/live/: grl-snam ariadne coph playing back the run files baked at build time, one case
  // per demo the page has (data/<demo>.coph.npz). Its stderr names the demo and where its run
  // comes from ("coph: hazard, none beside field, seed 79000 (run file)") and the size it draws
  // at ("coph: the view is 1280x860 pixels").
  const demos = COPH ? ['crossing', 'hazard', 'coverage', 'episodes', 'sites'].filter(
      d => fs.existsSync(path.join(SITE, COPH, 'data', `${d}.coph.npz`))) : [];
  if (COPH) record('the CoPH page has run files', demos.length > 0, path.join(SITE, COPH, 'data'));
  for (const demo of demos) await tryPage(`coph ${demo}`, async () => {
    const name = `coph ${demo}`;
    const t0 = Date.now();
    const page = await openPage(`${ORIGIN}${BASE}${COPH}?demo=${demo}`);
    const v = await watch(page, v => v.log.some(l => /^grl-snam: coph: running/.test(l)));
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    const started = v.log.find(l => /^grl-snam: coph: started in/.test(l)) || '';
    const tb = v.log.findIndex(l => /^Traceback/.test(l));
    const running = v.state === 'running' && v.log.some(l => /^grl-snam: coph: running/.test(l));
    record(`${name} starts in the page and runs its frames (${secs} s; ${started})`,
           running && tb < 0,
           running && tb < 0 ? '' : `state ${v.state}: ${v.status || ''}\n      ` +
             v.log.slice(tb >= 0 ? tb : -25).join('\n      '));
    const which = v.log.find(l => /^coph: (crossing|hazard|coverage|episodes|sites), /.test(l)) || '';
    const size = v.log.find(l => /^coph: the view is \d+x\d+ pixels/.test(l)) || '';
    record(`${name} plays back its run file`,
           which.startsWith(`coph: ${demo}, `) && which.endsWith('(run file)') && size !== '',
           `${which || 'no "coph: <demo>, ..." line'}; ${size || 'no "coph: the view is" line'}`);
    await framesASecond(page, name);
    await new Promise(r => setTimeout(r, 2000));
    const later = await watch(page, () => true);
    record(`${name} is still running 5 s later, with no CSP violation`,
           later.state === 'running' && later.csp.length === 0 &&
             !later.log.some(l => /^Traceback/.test(l)),
           `state ${stateOf(later)}; csp ${later.csp.join(', ')}; warnings ${later.warnings.length}`);
    if (later.warnings.length) console.log('      warnings: ' + later.warnings.slice(0, 5).join(' | '));
    if (SHOTS) await page.screenshot(path.join(SHOTS, `coph-${demo}.png`));
    await page.close();
  });

  // coph/native/: libcvc's crossing demo (coph.py) on pycvc's NavCophFleet, computed in the page.
  // pages/coph_native.py says when it is running, then every 150 frames the simulated time, the
  // packets and the agents' status ("grl-snam: coph-native: t = 18.0 s, packets 12 sent, 12
  // delivered (12 accepted); ...").
  if (COPH_NATIVE) await tryPage('coph native', async () => {
    const name = 'coph native';
    const t0 = Date.now();
    const page = await openPage(`${ORIGIN}${BASE}${COPH_NATIVE}`);
    const status = l => /^grl-snam: coph-native: t = ([\d.]+) s, packets (\d+) sent/.exec(l);
    const moved = v => v.log.some(l => { const m = status(l); return m && +m[1] > 0 && +m[2] > 0; });
    const v = await watch(page, moved);
    const secs = ((Date.now() - t0) / 1000).toFixed(1);
    const started = v.log.find(l => /^grl-snam: coph-native: started in/.test(l)) || '';
    const tb = v.log.findIndex(l => /^Traceback/.test(l));
    const running = v.state === 'running' &&
                    v.log.some(l => /^grl-snam: coph-native: running/.test(l));
    record(`${name} starts in the page and runs its frames (${secs} s; ${started})`,
           running && tb < 0,
           running && tb < 0 ? '' : `state ${v.state}: ${v.status || ''}\n      ` +
             v.log.slice(tb >= 0 ? tb : -25).join('\n      '));
    const last = [...v.log].reverse().find(l => status(l)) || '';
    record(`${name} computes the crossing in the page, packets and all`, moved(v),
           last || 'no "grl-snam: coph-native: t = ..." line');
    await framesASecond(page, name);
    await new Promise(r => setTimeout(r, 2000));
    const later = await watch(page, () => true);
    record(`${name} is still running 5 s later, with no CSP violation`,
           later.state === 'running' && later.csp.length === 0 &&
             !later.log.some(l => /^Traceback/.test(l)),
           `state ${stateOf(later)}; csp ${later.csp.join(', ')}; warnings ${later.warnings.length}`);
    if (later.warnings.length) console.log('      warnings: ' + later.warnings.slice(0, 5).join(' | '));
    if (SHOTS) await page.screenshot(path.join(SHOTS, 'coph-native.png'));
    await page.close();
  });
} catch (e) {
  console.error(e);
  failed = true;
} finally {
  await stopChrome();
  server.close();
}
failed = failed || results.some(r => !r.ok);
console.log(failed ? 'smoke: FAILED' : `smoke: all ${results.length} cases passed`);
process.exit(failed ? 1 : 0);
