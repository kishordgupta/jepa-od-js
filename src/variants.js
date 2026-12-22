// The JEPA versions: their networks and published constants.
import { CJepa, IJepa, KerJepa, LambdaJepa, LeJepa, LpJepa, Salt, SJepa, VicReg, VJepa } from './networks/jepa.js';
import { VJepa21 } from './networks/dense.js';
import { TJepa, TsJepa } from './networks/published.js';
import { LeNepa, LeWm } from './networks/next.js';
import { CfJepa } from './networks/crops.js';

const linearTo1 = momentum => ({ momentum, schedule: 'linear' });

/** network, ema (target encoder: start momentum and schedule), encoderNorm (its default), params (constants) */
export const RECIPES = {
  lejepa: { network: LeJepa },
  ijepa: { network: IJepa, ema: linearTo1(0.996) },
  tsjepa: { network: TsJepa, ema: linearTo1(0.998), encoderNorm: true },
  tjepa: { network: TJepa, ema: linearTo1(0.996), encoderNorm: true },
  vjepa: { network: VJepa, ema: linearTo1(0.998) },
  vjepa21: { network: VJepa21, ema: { momentum: 0.99925, schedule: 'fixed' }, params: { contextWeight: 0.5, warmup: 0.5, maxLevels: 4 } },
  cjepa: { network: CJepa, ema: linearTo1(0.996), params: { vicregWeight: 0.001, simWeight: 25, varWeight: 25, covWeight: 1 } },
  sjepa: { network: SJepa, ema: linearTo1(0.996), params: { klWeight: 1, latentDim: null } },
  salt: { network: Salt, params: { teacherShare: 1 / 6 } },
  vicreg: { network: VicReg, params: { varWeight: 1, covWeight: 80 } },
  kerjepa: { network: KerJepa, params: { regWeight: 7.5, priorScale: 1 } },
  lpjepa: { network: LpJepa, params: { regWeight: 5, p: 1, meanShift: 0 } },
  lambdajepa: { network: LambdaJepa, params: { regWeight: 1, eps: 1e-4 } },
  lenepa: { network: LeNepa, params: { sigregWeight: 20 } },
  lewm: { network: LeWm, params: { sigregWeight: 0.1 } },
  cfjepa: { network: CfJepa, ema: { momentum: 0.983, schedule: 'cosine' }, params: { nCrops: 4, varWeight: 0.081, covWeight: 0.076, invWeight: 1.101, nBlocks: 5, cropRatio: null } }
};

/** Names that the `variant` option accepts */
export const VARIANTS = Object.freeze(Object.keys(RECIPES));

/** Momentum of the target encoder after a share of the training steps */
export function momentumAt({ schedule }, start, share) {
  if (schedule === 'fixed') return start;
  return schedule === 'cosine' ? 1 - (1 - start) * 0.5 * (1 + Math.cos(Math.PI * share)) : start + (1 - start) * share;
}
