import { TSJEPAOD, VARIANTS, DEFAULTS, type Progress } from 'jepa-od-js';
import { fitInWorkers, scoreInWorkers } from 'jepa-od-js/workers';
const d = new TSJEPAOD({ variant: 'lewm', windowSize: 60, variantParams: { sigregWeight: 0.2 } }).fit([[1, 2], [3, 4]]);
const s: Float64Array = d.decisionFunction([new Float32Array(2)]); const b: Uint8Array = d.toBytes();
const e: TSJEPAOD = TSJEPAOD.fromBytes(b.slice().buffer as ArrayBuffer); const n: number = DEFAULTS.dModel + VARIANTS.length;
const show = (p: Progress) => p.stage === 'train' ? p.loss : p.total;
const w = await fitInWorkers([1, 2, 3], { epochs: 1 }, { workers: 2, onProgress: show, signal: new AbortController().signal, createWorker: () => new Worker('x') }); const t: Float64Array = await scoreInWorkers(w, new Float64Array(3));
// @ts-expect-error
new TSJEPAOD({ variant: 'jepa' });
// @ts-expect-error
new TSJEPAOD({ window_size: 3 });
// @ts-expect-error
d.fit('abc', { workers: 1 });
export { s, e, n, t };
