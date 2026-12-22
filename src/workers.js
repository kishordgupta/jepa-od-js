// Fitting and scoring in Web Workers (worker threads in Node.js): the calling thread stays free, and the passes over
// the windows are shared between all workers.
import { GRAIN, toSeries, TSJEPAOD } from './detector.js';
import { WORKER_CODE } from '../dist/worker-code.js';

/** A worker from the bundled code. It needs no file of its own, so it works with every bundler and from a CDN. */
function startWorker() {
  if (typeof Worker !== 'undefined' && typeof Blob !== 'undefined') {
    const url = URL.createObjectURL(new Blob([WORKER_CODE], { type: 'text/javascript' })), worker = new Worker(url);
    setTimeout(() => URL.revokeObjectURL(url), 10000);
    return worker;
  }
  const threads = globalThis.process?.getBuiltinModule?.('node:worker_threads');
  if (!threads) throw new Error('This environment has no workers. Use the methods of TSJEPAOD instead.');
  return new threads.Worker(WORKER_CODE, { eval: true });
}

function runInWorkers(start, { workers, onProgress, signal, createWorker = startWorker } = {}) {
  const cores = globalThis.navigator?.hardwareConcurrency ?? 4, count = workers ?? Math.min(8, Math.max(1, cores - 1));
  if (!Number.isInteger(count) || count < 1) throw new RangeError(`workers must be a whole number of at least 1; got ${String(workers)}.`);
  signal?.throwIfAborted();
  return new Promise((resolve, reject) => {
    const pool = [];
    let pass, next, done, sums, owners;
    const end = (settle, value) => { signal?.removeEventListener('abort', abort); for (const w of pool) w.terminate(); settle(value); };
    const abort = () => end(reject, signal.reason);
    signal?.addEventListener('abort', abort);

    // The next range for a worker. Distances go to the worker that has the embeddings of the range.
    const assign = id => {
      let from;
      if (pass.op === 'distances') from = owners[id].pop();
      else if (next < pass.n) { from = next; next += GRAIN; if (pass.op === 'moments') owners[id].push(from); }
      if (from === undefined) return pool[id].postMessage({ type: 'collect' });
      pool[id].busy = Math.min(pass.n, from + GRAIN) - from;
      pool[id].postMessage({ type: 'work', from, to: from + pool[id].busy });
    };
    const on = {
      progress: (id, { progress }) => onProgress?.(progress),
      pass(id, message) {
        ({ pass } = message);
        next = done = 0; sums = [];
        if (pass.op === 'moments') owners = pool.map(() => []);
        for (const w of pool) { w.busy = 0; w.postMessage(message); }
      },
      ready(id) {
        if (pool[id].busy) { done += pool[id].busy; pool[id].busy = 0; onProgress?.({ stage: pass.stage, done, total: pass.n }); }
        assign(id);
      },
      sum(id, { sum }) { sums.push(sum); if (sums.length === pool.length) pool[0].postMessage({ type: 'sums', sums }); },
      done: (id, { result }) => end(resolve, result),
      error(id, { name, message }) { const error = new (name === 'RangeError' ? RangeError : Error)(message); end(reject, error); }
    };
    const receive = (id, message) => { try { on[message.type](id, message); } catch (error) { end(reject, error); } };
    const broken = event => end(reject, new Error('A worker failed: ' + (event?.message || 'it could not start. ' + (createWorker === startWorker ? 'A Content-Security-Policy must allow "worker-src blob:", or pass createWorker.' : 'Check the address in createWorker.'))));
    try {
      for (let id = 0; id < count; id++) {
        const worker = createWorker();
        pool.push(worker);
        if (worker.on) { worker.on('message', message => receive(id, message)); worker.on('error', broken); }
        else { worker.onmessage = event => receive(id, event.data); worker.onerror = broken; }
      }
      pool.forEach((worker, id) => worker.postMessage({ type: 'start', ...start, lead: id === 0 }));
    } catch (error) { end(reject, error); }
  });
}

/** Fit a detector in workers. Resolves to a fitted `TSJEPAOD`. */
export async function fitInWorkers(X, options, run) {
  const detector = new TSJEPAOD(options);
  return detector.restore(await runInWorkers({ options: detector.options, series: toSeries(X) }, run));
}

/** `detector.decisionFunction(X)` in workers */
export async function scoreInWorkers(detector, X, run) {
  if (!detector.fitted) throw new Error('Call fit first.');
  return runInWorkers({ options: detector.options, series: toSeries(X), model: detector.snapshot() }, run);
}
