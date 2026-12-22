import type { RunOptions, Series, TSJEPAOD, TSJEPAODOptions } from './index.js';

export interface WorkerOptions extends RunOptions {
  /** Default: one less than the number of processor cores, at most 8 */
  workers?: number;
  /** Stops the work; the promise is rejected with the reason of the signal */
  signal?: AbortSignal;
  /**
   * Makes a worker that runs the module `jepa-od-js/worker`. Only needed on pages whose Content-Security-Policy does
   * not allow `worker-src blob:`.
   */
  createWorker?: () => Worker;
}

/** Fit a detector in Web Workers, or in worker threads in Node.js. The calling thread stays free. */
export function fitInWorkers(X: Series, options?: TSJEPAODOptions, run?: WorkerOptions): Promise<TSJEPAOD>;
/** `detector.decisionFunction(X)` in workers */
export function scoreInWorkers(detector: TSJEPAOD, X: Series, run?: WorkerOptions): Promise<Float64Array>;
