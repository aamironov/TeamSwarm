// A selection owns all of its requests, including asynchronous JSON decoding.
export function createRequestScope(fetcher = globalThis.fetch) {
  let generation = 0;
  const requests = new Set();
  return {
    invalidate() {
      generation += 1;
      for (const controller of requests) controller.abort();
      requests.clear();
    },
    ticket() {
      const version = generation;
      const controller = new AbortController();
      requests.add(controller);
      const current = () => version === generation && !controller.signal.aborted;
      return {
        current,
        finish: () => requests.delete(controller),
        async json(url, options = {}) {
          try {
            const response = await fetcher(url, { ...options, cache: 'no-store', signal: controller.signal });
            const body = await response.json();
            if (!current()) throw new DOMException('Selection changed', 'AbortError');
            if (!response.ok) throw new Error(body.detail ?? `Request failed (${response.status}).`);
            return body;
          } catch (error) {
            if (!current()) throw new DOMException('Selection changed', 'AbortError');
            throw error;
          }
        },
      };
    },
  };
}

export function browserVisibility() {
  return {
    hidden: () => document.hidden,
    subscribe(listener) {
      document.addEventListener('visibilitychange', listener);
      return () => document.removeEventListener('visibilitychange', listener);
    },
  };
}

// Completion-based scheduling: a slow refresh never accumulates timer work.
export function createPollingController({ refresh, interval = 900, maxBackoff = 30_000,
  timers = globalThis, visibility, onError = () => {}, onSuccess = () => {} }) {
  let generation = 0;
  let timer;
  let controller;
  let disposed = false;
  let paused = true;
  let failures = 0;
  const hidden = () => visibility?.hidden() ?? false;
  function cancel() {
    generation += 1;
    if (timer !== undefined) timers.clearTimeout(timer);
    timer = undefined;
    controller?.abort();
  }
  async function cycle() {
    if (disposed || paused || hidden()) return;
    const version = generation;
    controller = new AbortController();
    const signal = controller.signal;
    const current = () => !disposed && version === generation && !signal.aborted;
    let delay = interval;
    try {
      const keepPolling = await refresh(signal, current);
      if (!current()) return;
      failures = 0;
      if (keepPolling === false) paused = true;
      // Only a complete, current refresh can clear its transient error.
      try { onSuccess(); } catch { /* observers must not disrupt polling */ }
    } catch (error) {
      if (!current()) return;
      failures += 1;
      delay = Math.min(maxBackoff, interval * 2 ** Math.min(failures, 16));
      // Error observers must not create an unhandled rejection in timer work.
      try { onError(error); } catch { /* the next retry remains scheduled */ }
    }
    if (current() && !paused && !hidden()) timer = timers.setTimeout(() => { void cycle(); }, delay);
  }
  function restart() {
    if (disposed) return;
    cancel();
    paused = false;
    failures = 0;
    void cycle();
  }
  const unsubscribe = visibility?.subscribe(() => {
    cancel();
    if (!hidden() && !paused) { failures = 0; void cycle(); }
  });
  return {
    start: restart,
    restart,
    pause() { paused = true; cancel(); },
    dispose() { disposed = true; cancel(); unsubscribe?.(); },
  };
}

export function mergeRunProgress(run, progress) {
  const states = new Map(progress.tasks.map((task) => [task.id, task]));
  return { ...run, status: progress.status, created_at: progress.created_at, updated_at: progress.updated_at,
    tasks: run.tasks.map((task) => ({ ...task, ...states.get(task.id) })) };
}

export function createRunPollingController({ initialRun, apiBase, fetcher = globalThis.fetch,
  onRun, onUsage, onTrace, now = () => performance.now(), ...options }) {
  let run = initialRun;
  let lastTrace = -Infinity;
  let finalStatus = null;
  let revisionKey = '';
  const path = `${apiBase}/runs/${initialRun.id}`;
  const stopped = (status) => !['pending', 'running'].includes(status);
  const polling = createPollingController({ ...options, interval: 900,
    async refresh(signal, current) {
      async function read(suffix) {
        const response = await fetcher(path + suffix, { cache: 'no-store', signal });
        const body = await response.json();
        if (!current()) throw new DOMException('Selection changed', 'AbortError');
        if (!response.ok) throw new Error(body.detail ?? `Refresh failed (${response.status}).`);
        return body;
      }
      let progress = await read('/progress');
      if (!current()) return;
      const known = new Set(run.tasks.map((task) => task.id));
      const newRevision = progress.tasks.some((task) => !known.has(task.id));
      const key = progress.tasks.map((task) => `${task.id}:${task.workflow_revision}`).sort().join('|');
      if ((stopped(progress.status) && finalStatus !== progress.status) || (newRevision && key !== revisionKey)) {
        run = await read('');
        if (!current()) return;
        revisionKey = key;
        finalStatus = stopped(run.status) ? run.status : null;
        onRun(run);
      }
      // Final totals/summary must follow the full-detail terminal commit read.
      if (stopped(progress.status)) progress = await read('/progress');
      if (!current()) return;
      run = mergeRunProgress(run, progress);
      onRun(run);
      onUsage(progress.usage);
      if (stopped(progress.status) || now() - lastTrace >= 3000) {
        const trace = await read('/trace/summary?limit=50');
        if (!current()) return;
        onTrace(trace);
        lastTrace = now();
      }
      if (!stopped(progress.status)) finalStatus = null;
      return !stopped(progress.status) || finalStatus !== progress.status;
    },
  });
  return { ...polling, restart(nextRun) {
    if (nextRun) { run = nextRun; finalStatus = null; lastTrace = -Infinity; }
    polling.restart();
  } };
}

// Match database instant ordering without losing PostgreSQL microseconds in Date.
function timestampOrder(value) {
  const match = /^(.*T\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})?$/.exec(value);
  if (!match) return [Date.parse(value), ''];
  // SQLite naive datetimes and the API's timezone-aware UTC values share an epoch.
  return [Date.parse(`${match[1]}${match[3] ?? 'Z'}`), (match[2] ?? '').padEnd(9, '0')];
}

export function mergeMessages(loaded, incoming) {
  const byId = new Map(loaded.map((message) => [message.id, message]));
  for (const message of incoming) byId.set(message.id, message);
  return [...byId.values()].map((message) => ({ message, time: timestampOrder(message.created_at) }))
    .sort((a, b) => a.time[0] - b.time[0] || (a.time[1] < b.time[1] ? -1 : a.time[1] > b.time[1] ? 1 : 0)
      || (a.message.id < b.message.id ? -1 : a.message.id > b.message.id ? 1 : 0))
    .map(({ message }) => message);
}

export function mergeChatPage(loaded, incoming, older = false) {
  if (!loaded || loaded.id !== incoming.id) return incoming;
  const loadedIds = new Set(loaded.messages.map((message) => message.id));
  const overlaps = incoming.messages.some((message) => loadedIds.has(message.id));
  // A disjoint newest page may hide a gap, even if all older history was loaded.
  // Traverse back from that new page before resuming the oldest loaded cursor.
  const useIncomingCursor = older || !overlaps;
  return { ...incoming, messages: mergeMessages(loaded.messages, incoming.messages),
    has_more: useIncomingCursor ? incoming.has_more : loaded.has_more,
    next_before: useIncomingCursor ? incoming.next_before : loaded.next_before };
}
