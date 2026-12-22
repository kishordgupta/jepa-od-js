// Runs inside a worker. The lead worker trains and evaluates the sums of the passes; all workers, the lead included,
// do ranges of windows.
import { TSJEPAOD } from './detector.js';

function serve(post) {
  let detector, steps, pass, sum, sent;
  const advance = value => {
    const { done, value: next } = steps.next(value);
    if (done) return post({ type: 'done', result: next ?? detector.snapshot() });
    // the others need the network once, and the statistics of every pass before
    const { channels, tensors, stats } = detector.snapshot();
    post({ type: 'pass', pass: next, state: { channels, stats, tensors: sent ? null : tensors } });
    sent = true;
  };
  const on = {
    start({ options, series, model, lead }) {
      detector = new TSJEPAOD(options);
      if (model) detector.restore(model);
      detector.given = series;
      if (!lead) return;
      steps = model ? detector.scoring(series) : detector.fitting(series, progress => post({ type: 'progress', progress }));
      sent = Boolean(model);
      advance();
    },
    pass({ pass: next, state }) {
      if (!steps) {
        if (state.tensors) detector.restore({ ...state, threshold: null, decisionScores: null });
        detector.stats = state.stats;
        if (!detector.series) detector.setSeries(detector.given);
      }
      pass = next;
      sum = detector.begin(pass);
      post({ type: 'ready' });
    },
    work({ from, to }) { detector.work(pass, sum, from, to); post({ type: 'ready' }); },
    collect() { post({ type: 'sum', sum }); },
    sums({ sums }) { advance(sums.reduce((a, b) => detector.merge(pass, a, b))); }
  };
  return message => { try { on[message.type](message); } catch (error) { post({ type: 'error', name: error.name, message: error.message }); } };
}

if (typeof WorkerGlobalScope !== 'undefined' && globalThis instanceof WorkerGlobalScope) {
  const receive = serve(message => globalThis.postMessage(message));
  globalThis.onmessage = event => receive(event.data);
} else { // Node.js
  const port = globalThis.process?.getBuiltinModule?.('node:worker_threads').parentPort;
  if (port) port.on('message', serve(message => port.postMessage(message)));
}
