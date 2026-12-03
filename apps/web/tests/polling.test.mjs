import test from 'node:test';
import assert from 'node:assert/strict';
import { createPollingController, createRequestScope, createRunPollingController, mergeMessages, mergeChatPage } from '../app/dashboard/polling.mjs';

const flush = async () => { for (let i = 0; i < 40; i += 1) await Promise.resolve(); };
function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return { promise, resolve, reject };
}
function clock() {
  let time = 0, id = 0;
  const pending = new Map();
  return {
    now: () => time,
    setTimeout(fn, delay) { pending.set(++id, { at: time + delay, fn }); return id; },
    clearTimeout(key) { pending.delete(key); },
    get delays() { return [...pending.values()].map((job) => job.at - time); },
    async advance(ms) {
      const end = time + ms;
      for (;;) {
        const next = [...pending.entries()].filter(([, job]) => job.at <= end).sort((a, b) => a[1].at - b[1].at)[0];
        if (!next) break;
        time = next[1].at; pending.delete(next[0]); next[1].fn(); await flush();
      }
      time = end; await flush();
    },
  };
}
function visibility(initial = false) {
  let hidden = initial;
  const listeners = new Set();
  return { hidden: () => hidden, subscribe(fn) { listeners.add(fn); return () => listeners.delete(fn); },
    set(value) { hidden = value; for (const fn of listeners) fn(); }, get listeners() { return listeners.size; } };
}
const response = (body, ok = true) => ({ ok, status: ok ? 200 : 503, json: async () => body });
const task = (id = 'a', status = 'pending', workflow_revision = 1) => ({ id, status, workflow_revision });
const full = (status = 'running', tasks = [task()]) => ({ id: 'run', objective: 'Keep this objective', status,
  tasks: tasks.map((item) => ({ ...item, objective: `Objective ${item.id}`, dependencies: [], model_profile: 'fast' })),
  final_output: status === 'succeeded' ? 'Final output' : null });
const progress = (status = 'running', tasks = [task()]) => ({ id: 'run', status, tasks, created_at: '2026-01-01', updated_at: '2026-01-02', usage: { consumed_tokens: 42 } });
const summary = { run_id: 'run', total_events: 3, truncated: false, events: [{ id: 'event', kind: 'task_settled', message: 'Done' }] };
function runHarness(route, initialRun = full()) {
  const timers = clock(), visible = visibility(), calls = [], runs = [], usages = [], traces = [], errors = [], successes = [];
  const controller = createRunPollingController({ initialRun, apiBase: '/api', timers, visibility: visible, now: timers.now,
    fetcher: async (url, options) => { calls.push({ url, options }); return route(url, calls.length); },
    onRun: (run) => runs.push(run), onUsage: (usage) => usages.push(usage), onTrace: (trace) => traces.push(trace), onError: (error) => errors.push(error),
    onSuccess: () => successes.push(calls.length),
  });
  return { timers, visible, calls, runs, usages, traces, errors, successes, controller };
}

test('slow refresh schedules from completion and never overlaps', async () => {
  const timers = clock(), gate = deferred();
  let active = 0, max = 0, calls = 0;
  const polling = createPollingController({ timers, async refresh() { calls += 1; active += 1; max = Math.max(max, active); await gate.promise; active -= 1; } });
  polling.start(); await timers.advance(20_000);
  assert.equal(calls, 1); assert.deepEqual(timers.delays, []);
  gate.resolve(); await flush(); assert.deepEqual(timers.delays, [900]);
  await timers.advance(900); assert.equal(calls, 2); assert.equal(max, 1);
  polling.dispose(); assert.deepEqual(timers.delays, []);
});

test('selection invalidation aborts old requests and rejects even a late JSON decode', async () => {
  const decode = deferred(), calls = [];
  const scope = createRequestScope(async (url, options) => { calls.push(options); return { ok: true, json: () => decode.promise }; });
  const ticket = scope.ticket();
  const old = ticket.json('/old'); await flush(); scope.invalidate();
  assert.equal(calls[0].signal.aborted, true); assert.equal(calls[0].cache, 'no-store');
  decode.resolve({ id: 'old' });
  await assert.rejects(old, { name: 'AbortError' }); assert.equal(ticket.current(), false); ticket.finish();
});

test('new selection can complete while an aborted old fetch ignores cancellation', async () => {
  const old = deferred(), result = [];
  const scope = createRequestScope(async (url) => url === '/old' ? old.promise : response({ id: 'new' }));
  const a = scope.ticket(); const pending = a.json('/old').then((body) => result.push(body.id), () => {});
  scope.invalidate(); const b = scope.ticket(); result.push((await b.json('/new')).id); b.finish();
  old.resolve(response({ id: 'old' })); await pending; a.finish();
  assert.deepEqual(result, ['new']);
});

test('unmount invalidates ticket during failed JSON decode without leaking the parser error', async () => {
  const decode = deferred();
  const scope = createRequestScope(async () => ({ ok: true, json: () => decode.promise }));
  const ticket = scope.ticket(), pending = ticket.json('/chat'); await flush();
  scope.invalidate(); decode.reject(new SyntaxError('bad json'));
  await assert.rejects(pending, { name: 'AbortError' }); ticket.finish();
});

test('hidden polling starts no requests, aborts in flight, and resumes immediately', async () => {
  const timers = clock(), visible = visibility(true), gate = deferred(), signals = [], committed = [];
  const polling = createPollingController({ timers, visibility: visible, async refresh(signal, current) {
    signals.push(signal); const value = await gate.promise; if (current()) committed.push(value);
  } });
  polling.start(); await timers.advance(30_000); assert.equal(signals.length, 0);
  visible.set(false); assert.equal(signals.length, 1);
  visible.set(true); assert.equal(signals[0].aborted, true);
  visible.set(false); assert.equal(signals.length, 2);
  gate.resolve('visible'); await flush(); assert.deepEqual(committed, ['visible']);
  polling.dispose(); assert.equal(visible.listeners, 0); await timers.advance(60_000); assert.equal(signals.length, 2);
});

test('run switch/dispose during decode suppresses every old callback', async () => {
  const decode = deferred();
  const h = runHarness(async () => ({ ok: true, json: () => decode.promise }));
  h.controller.start(); await flush(); h.controller.dispose();
  decode.resolve(progress()); await flush();
  assert.deepEqual(h.successes, []);
  assert.equal(h.calls[0].options.signal.aborted, true); assert.deepEqual(h.runs, []); assert.deepEqual(h.usages, []); assert.deepEqual(h.traces, []);
  await h.timers.advance(30_000); assert.equal(h.calls.length, 1);
});

test('progress preserves full task fields and trace advances while running at a slower cadence', async () => {
  const h = runHarness(async (url) => response(url.includes('/progress') ? progress('running', [task('a', 'running')]) : summary));
  h.controller.start(); await flush();
  assert.equal(h.runs.at(-1).objective, 'Keep this objective'); assert.equal(h.runs.at(-1).tasks[0].objective, 'Objective a');
  assert.equal(h.runs.at(-1).tasks[0].status, 'running'); assert.equal(h.usages.at(-1).consumed_tokens, 42); assert.equal(h.traces.length, 1);
  await h.timers.advance(2700); assert.equal(h.traces.length, 1);
  await h.timers.advance(900); assert.equal(h.traces.length, 2);
  assert.ok(h.calls.every((call) => call.options.cache === 'no-store'));
  assert.ok(h.calls.every((call) => !call.url.endsWith('/trace') && !call.url.endsWith('/usage')));
  h.controller.dispose();
});

test('new workflow IDs trigger one full fetch per revision, then merge by ID', async () => {
  const states = [task('b', 'running', 2), task('a', 'succeeded')];
  const h = runHarness(async (url) => response(url.endsWith('/progress') ? progress('running', states) : url.endsWith('/run') ? full('running', [task(), task('b', 'pending', 2)]) : summary));
  h.controller.start(); await flush(); await h.timers.advance(2700);
  assert.equal(h.calls.filter((call) => call.url.endsWith('/run')).length, 1);
  assert.equal(h.runs.at(-1).tasks.find((item) => item.id === 'b').status, 'running');
  assert.equal(h.runs.at(-1).tasks.find((item) => item.id === 'a').objective, 'Objective a');
  h.controller.dispose();
});

test('terminal refresh reads full outputs before fresh progress and trace then stops', async () => {
  const h = runHarness(async (url) => response(url.endsWith('/progress') ? progress('succeeded') : url.endsWith('/run') ? full('succeeded') : summary));
  h.controller.start(); await flush();
  assert.deepEqual(h.calls.map((call) => call.url), ['/api/runs/run/progress', '/api/runs/run', '/api/runs/run/progress', '/api/runs/run/trace/summary?limit=50']);
  assert.deepEqual(h.successes, [4]);
  assert.equal(h.runs.at(-1).final_output, 'Final output'); assert.equal(h.traces.length, 1); assert.deepEqual(h.timers.delays, []);
  await h.timers.advance(30_000); assert.equal(h.calls.length, 4); h.controller.dispose();
});

test('failed terminal full fetch retries instead of stopping', async () => {
  let failed = false;
  const h = runHarness(async (url) => {
    if (url.endsWith('/run') && !failed) { failed = true; throw new Error('offline'); }
    return response(url.endsWith('/progress') ? progress('failed') : url.endsWith('/run') ? full('failed') : summary);
  });
  h.controller.start(); await flush(); assert.equal(h.traces.length, 0); assert.deepEqual(h.timers.delays, [1800]);
  assert.deepEqual(h.successes, []);
  await h.timers.advance(1800); assert.equal(h.traces.length, 1); assert.deepEqual(h.timers.delays, []);
  assert.deepEqual(h.successes, [h.calls.length]); h.controller.dispose();
});

test('failed final trace retries fresh summaries without refetching full details', async () => {
  let fail = true;
  const h = runHarness(async (url) => {
    if (url.includes('/summary') && fail) { fail = false; return response({ detail: 'retry' }, false); }
    return response(url.endsWith('/progress') ? progress('succeeded') : url.endsWith('/run') ? full('succeeded') : summary);
  });
  h.controller.start(); await flush(); assert.deepEqual(h.timers.delays, [1800]);
  assert.deepEqual(h.successes, []); await h.timers.advance(1800);
  assert.deepEqual(h.successes, [h.calls.length]);
  assert.equal(h.calls.filter((call) => call.url.endsWith('/run')).length, 1); assert.equal(h.traces.length, 1); assert.deepEqual(h.timers.delays, []); h.controller.dispose();
});

test('waiting approval pauses only after fresh details; restart uses same controller', async () => {
  let state = 'waiting_approval';
  const h = runHarness(async (url) => response(url.endsWith('/progress') ? progress(state) : url.endsWith('/run') ? full(state) : summary));
  h.controller.start(); await flush(); assert.equal(h.traces.length, 1); assert.deepEqual(h.timers.delays, []);
  h.visible.set(true); h.visible.set(false); await flush(); assert.equal(h.calls.length, 4);
  state = 'running'; h.controller.restart(full('running')); await flush(); assert.deepEqual(h.timers.delays, [900]);
  state = 'succeeded'; await h.timers.advance(900);
  assert.equal(h.runs.at(-1).final_output, 'Final output'); assert.equal(h.calls.filter((call) => call.url.endsWith('/run')).length, 2); assert.deepEqual(h.timers.delays, []);
  h.controller.dispose();
});

test('capped exponential backoff resets after success and visibility resume', async () => {
  const timers = clock(), visible = visibility();
  let failing = true, calls = 0;
  const polling = createPollingController({ timers, visibility: visible, async refresh() { calls += 1; if (failing) throw new Error('offline'); }, onError() { throw new Error('observer'); } });
  polling.start(); await flush();
  for (const delay of [1800, 3600, 7200, 14400, 28800, 30000, 30000]) { assert.deepEqual(timers.delays, [delay]); await timers.advance(delay); }
  failing = false; await timers.advance(30000); assert.deepEqual(timers.delays, [900]);
  failing = true; await timers.advance(900); assert.deepEqual(timers.delays, [1800]);
  visible.set(true); assert.deepEqual(timers.delays, []); const before = calls; visible.set(false); await flush(); assert.equal(calls, before + 1); assert.deepEqual(timers.delays, [1800]);
  polling.dispose();
});

test('JSON parser errors back off and recover without unhandled timer promises', async () => {
  let broken = true;
  const h = runHarness(async (url) => broken ? { ok: true, json: async () => { throw new SyntaxError('invalid'); } } : response(url.endsWith('/progress') ? progress() : summary));
  h.controller.start(); await flush(); assert.equal(h.errors[0].name, 'SyntaxError'); assert.deepEqual(h.timers.delays, [1800]);
  broken = false; await h.timers.advance(1800); assert.equal(h.runs.length, 1); assert.deepEqual(h.timers.delays, [900]); h.controller.dispose();
});

test('catalog and run recover independently while an unrelated action error remains', async () => {
  const timers = clock();
  const errors = { catalog: '', run: '', action: 'Upload conversion failed.' };
  const failing = { catalog: true, run: true };
  const controllers = ['catalog', 'run'].map((source) => createPollingController({ timers,
    async refresh() { if (failing[source]) throw new Error('offline'); return source === 'catalog'; },
    onError: () => { errors[source] = `${source} refresh failed; retrying.`; },
    onSuccess: () => { errors[source] = ''; },
  }));
  controllers.forEach((controller) => controller.start()); await flush();
  assert.ok(errors.catalog); assert.ok(errors.run);
  failing.catalog = false; await timers.advance(1800);
  assert.equal(errors.catalog, ''); assert.ok(errors.run);
  failing.catalog = true; await timers.advance(900);
  assert.ok(errors.catalog); assert.ok(errors.run);
  failing.run = false; await timers.advance(2700);
  assert.ok(errors.catalog); assert.equal(errors.run, '');
  assert.equal(errors.action, 'Upload conversion failed.');
  // Run recovery returned false, so it remains cleared after polling stops.
  assert.equal(timers.delays.length, 1);
  controllers.forEach((controller) => controller.dispose());
  assert.deepEqual(timers.delays, []);
});

test('terminal recovery clears an error only after the entire fresh summary completes', async () => {
  const timers = clock(), trace = deferred();
  let fail = true, error = '', successes = 0;
  const polling = createRunPollingController({ initialRun: full(), apiBase: '/api', timers, now: timers.now,
    fetcher: async (url) => {
      if (url.includes('/summary')) {
        if (fail) { fail = false; throw new Error('offline'); }
        return trace.promise;
      }
      return response(url.endsWith('/progress') ? progress('succeeded') : full('succeeded'));
    },
    onRun() {}, onUsage() {}, onTrace() {},
    onError: () => { error = 'Run refresh failed; retrying.'; },
    onSuccess: () => { error = ''; successes += 1; },
  });
  polling.start(); await flush(); assert.ok(error); assert.equal(successes, 0);
  await timers.advance(1800); assert.ok(error); assert.equal(successes, 0);
  assert.deepEqual(timers.delays, []);
  trace.resolve(response(summary)); await flush();
  assert.equal(error, ''); assert.equal(successes, 1); assert.deepEqual(timers.delays, []);
  polling.dispose();
});

test('cancelled and superseded refresh completions never notify success', async () => {
  for (const cancel of ['pause', 'dispose', 'restart']) {
    const timers = clock(), old = deferred(), next = deferred();
    let calls = 0, successes = 0;
    const polling = createPollingController({ timers,
      refresh() { calls += 1; return calls === 1 ? old.promise : next.promise; },
      onSuccess: () => { successes += 1; },
    });
    polling.start(); polling[cancel](); old.resolve(false); await flush();
    assert.equal(successes, 0, cancel);
    if (cancel === 'restart') { next.resolve(false); await flush(); assert.equal(successes, 1); }
    polling.dispose(); assert.deepEqual(timers.delays, []);
  }
});

test('aborted terminal summary cannot clear the previous refresh error', async () => {
  const trace = deferred();
  let fail = true;
  const h = runHarness(async (url) => {
    if (url.includes('/summary')) {
      if (fail) { fail = false; throw new Error('offline'); }
      return trace.promise;
    }
    return response(url.endsWith('/progress') ? progress('succeeded') : full('succeeded'));
  });
  h.controller.start(); await flush(); assert.equal(h.errors.length, 1);
  await h.timers.advance(1800); assert.deepEqual(h.successes, []);
  const signal = h.calls.at(-1).options.signal;
  h.controller.dispose(); assert.equal(signal.aborted, true);
  trace.resolve(response(summary)); await flush();
  assert.deepEqual(h.successes, []); assert.deepEqual(h.traces, []);
  assert.deepEqual(h.timers.delays, []);
});

test('success observer exceptions preserve normal scheduling and terminal pause', async () => {
  const timers = clock();
  let calls = 0, successes = 0, errors = 0;
  const polling = createPollingController({ timers,
    async refresh() { calls += 1; return calls < 2; },
    onSuccess() { successes += 1; throw new Error('observer'); },
    onError() { errors += 1; },
  });
  polling.start(); await flush(); assert.deepEqual(timers.delays, [900]);
  await timers.advance(900);
  assert.equal(successes, 2); assert.equal(errors, 0); assert.deepEqual(timers.delays, []);
  polling.dispose();
});

const message = (id, created_at = '2026-01-01T00:00:00.000000') => ({ id, created_at, content: id });
const page = (messages, has_more = true, next_before = 'cursor') => ({ id: 'chat', messages, has_more, next_before, title: 'Chat' });
test('older pages prepend with timestamp/ID ties and ID deduplication', () => {
  const loaded = page([message('c'), message('d')]);
  const older = page([message('b'), message('a'), { ...message('c'), content: 'updated' }], false, null);
  const merged = mergeChatPage(loaded, older, true);
  assert.deepEqual(merged.messages.map((item) => item.id), ['a', 'b', 'c', 'd']); assert.equal(merged.messages[2].content, 'updated'); assert.equal(merged.has_more, false); assert.equal(merged.next_before, null);
  assert.deepEqual(mergeMessages([message('z', '2026-01-01')], [message('a', '2026-01-02')]).map((item) => item.id), ['z', 'a']);
});

test('bounded send response preserves loaded older history and oldest cursor without gaps', () => {
  const loaded = page([message('a'), message('b'), message('c')], true, 'oldest-loaded-cursor');
  const sent = page([message('c'), message('d'), message('e')], true, 'recent-page-cursor');
  const merged = mergeChatPage(loaded, sent);
  assert.deepEqual(merged.messages.map((item) => item.id), ['a', 'b', 'c', 'd', 'e']); assert.equal(merged.next_before, 'oldest-loaded-cursor'); assert.equal(merged.has_more, true);
  const allLoaded = mergeChatPage(page([message('a'), message('c')], false, null), sent);
  assert.equal(allLoaded.has_more, false); assert.equal(allLoaded.next_before, null);
});

test('disjoint new tail and initially empty history expose the incoming gap cursor', () => {
  const incoming = page([message('x'), message('y')], true, 'before-new-tail');
  for (const loaded of [page([message('a')], false, null), page([], false, null), page([message('a')], true, 'before-a')]) {
    const merged = mergeChatPage(loaded, incoming);
    assert.equal(merged.has_more, true); assert.equal(merged.next_before, 'before-new-tail');
    assert.ok(loaded.messages.every((item) => merged.messages.some((candidate) => candidate.id === item.id)));
    const filled = mergeChatPage(merged, page([message('a'), message('b'), message('x')], false, null), true);
    assert.deepEqual(filled.messages.map((item) => item.id), ['a', 'b', 'x', 'y']);
    assert.equal(filled.has_more, false);
  }
});

test('message order normalizes offsets and naive UTC while retaining microseconds', () => {
  const messages = [
    message('z-whole', '2026-01-01T00:00:00Z'),
    message('a-microsecond', '2026-01-01T00:00:00.000001Z'),
    message('c-offset-tie', '2025-12-31T19:00:00.000001-05:00'),
    message('b-naive-tie', '2026-01-01T00:00:00.000001'),
    message('0-later-microsecond', '2026-01-01T00:00:00.000002+00:00'),
    message('a-earlier-offset', '2026-01-01T01:00:00.999999+02:00'),
  ];
  assert.deepEqual(mergeMessages([], [...messages].reverse()).map((item) => item.id), [
    'a-earlier-offset', 'z-whole', 'a-microsecond', 'b-naive-tie', 'c-offset-tie', '0-later-microsecond',
  ]);
});
