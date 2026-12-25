// Options of the detector, with the defaults of the Python package.
import { RECIPES, VARIANTS } from './variants.js';

export const SCORES = Object.freeze(['pred', 'embed', 'combined', 'window', 'multiscale']);
export const MASK_MODES = Object.freeze(['random', 'block', 'forecast', 'mixed']);

export const DEFAULTS = Object.freeze({
  variant: 'lejepa', variantParams: Object.freeze({}), windowSize: 100, patchLen: 10, step: 1, trainStep: null, maxTrainWindows: 5000,
  dModel: 64, nHeads: 4, nLayers: 2, predLayers: 1, encoderNorm: null, maskMode: 'block', maskRatio: 0.3, nMaskSamples: null,
  sigregWeight: 0.05, sigregSlices: 128, emaMomentum: null, reconWeight: 0, score: 'multiscale', scoreAggregation: 'mean',
  epochs: 10, lr: 1e-3, weightDecay: 1e-4, batchSize: 64, gradClip: 1, randomState: 42, contamination: 0.1
});

const fail = message => { throw new RangeError(message); };

/** Fill in the defaults and check every value */
export function resolveOptions(given = {}) {
  for (const key of Object.keys(given)) if (!(key in DEFAULTS)) throw new TypeError(`Unknown option "${key}". The options are: ${Object.keys(DEFAULTS).join(', ')}.`);
  const o = { ...DEFAULTS };
  for (const [key, value] of Object.entries(given)) if (value !== undefined) o[key] = value;

  const oneOf = (key, names) => { if (!names.includes(o[key])) fail(`${key} must be one of ${names.join(', ')}; got ${String(o[key])}.`); };
  const whole = (key, min, optional) => { if (!(optional && o[key] === null) && !(Number.isSafeInteger(o[key]) && o[key] >= min)) fail(`${key} must be a whole number of at least ${min}${optional ? ' or null' : ''}; got ${String(o[key])}.`); };
  const number = (key, test, text) => { if (typeof o[key] !== 'number' || !Number.isFinite(o[key]) || !test(o[key])) fail(`${key} must be ${text}; got ${String(o[key])}.`); };

  oneOf('variant', VARIANTS); oneOf('maskMode', MASK_MODES); oneOf('score', SCORES); oneOf('scoreAggregation', ['mean', 'max']);
  for (const key of ['windowSize', 'patchLen', 'step', 'maxTrainWindows', 'dModel', 'nHeads', 'nLayers', 'predLayers', 'sigregSlices', 'batchSize']) whole(key, 1);
  whole('trainStep', 1, true); whole('nMaskSamples', 1, true); whole('epochs', 0); whole('randomState', 0);
  if (o.randomState > 0xffffffff) fail('randomState must be below 2 ** 32.');
  number('maskRatio', v => v > 0 && v < 1, 'between 0 and 1');
  number('contamination', v => v > 0 && v <= 0.5, 'above 0 and at most 0.5');
  number('lr', v => v > 0, 'positive');
  for (const key of ['weightDecay', 'sigregWeight', 'reconWeight']) number(key, v => v >= 0, 'zero or more');
  if (o.gradClip !== null) number('gradClip', v => v > 0, 'positive or null');
  if (o.emaMomentum !== null) number('emaMomentum', v => v >= 0 && v <= 1, 'between 0 and 1, or null');
  if (o.encoderNorm !== null && typeof o.encoderNorm !== 'boolean') fail('encoderNorm must be true, false or null.');
  if (o.windowSize % o.patchLen) fail(`windowSize (${o.windowSize}) must be a multiple of patchLen (${o.patchLen}).`);
  if (o.windowSize / o.patchLen < 2) fail('windowSize must hold at least 2 patches.');
  if (o.dModel % o.nHeads) fail(`dModel (${o.dModel}) must be a multiple of nHeads (${o.nHeads}).`);
  if (o.reconWeight > 0 && !['lejepa', 'ijepa'].includes(o.variant)) fail("reconWeight is only available for the variants 'lejepa' and 'ijepa'.");

  const known = RECIPES[o.variant].params ?? {};
  o.variantParams = { ...o.variantParams };
  for (const [key, value] of Object.entries(o.variantParams)) {
    if (!(key in known)) fail(`"${key}" is no constant of the variant ${o.variant}. It has ${Object.keys(known).join(', ') || 'none'}.`);
    const list = key === 'cropRatio';
    if (list ? value !== null && !(Array.isArray(value) && value.length === 2 && value[0] > 0 && value[0] <= value[1] && value[1] < 1) : !(Number.isFinite(value) || (value === null && known[key] === null)))
      fail(`variantParams.${key} must be ${list ? 'null or two rising numbers between 0 and 1' : 'a number'}; got ${String(value)}.`);
    if (['maxLevels', 'nCrops', 'nBlocks', 'latentDim'].includes(key) && value !== null && !(Number.isInteger(value) && value >= 1)) fail(`variantParams.${key} must be a whole number of at least 1; got ${String(value)}.`);
  }
  return o;
}
