// Reference scores of the Python package, in a safetensors file made by the fixture script of jepa-od-rs.
import { readFileSync } from 'node:fs';

export function openFixture(name) {
  const bytes = readFileSync(new URL(`fixtures/${name}.safetensors`, import.meta.url)), length = Number(bytes.readBigUInt64LE(0)), index = JSON.parse(bytes.toString('utf8', 8, 8 + length));
  const values = key => { const { dtype, data_offsets: [a, b] } = index[key], raw = bytes.buffer.slice(bytes.byteOffset + 8 + length + a, bytes.byteOffset + 8 + length + b); return Array.from(dtype === 'F64' ? new Float64Array(raw) : new Float32Array(raw)); };
  const rows = key => { const v = values(key), C = index[key].shape[1]; return Array.from({ length: v.length / C }, (_, i) => v.slice(i * C, (i + 1) * C)); };
  return { values, rows, keys: Object.keys(index) };
}

/** Largest difference in standard deviations of the reference, where it has a value */
export function deviation(got, reference) {
  const known = reference.map((_, i) => i).filter(i => !Number.isNaN(reference[i]));
  if (got.length !== reference.length || known.length <= reference.length / 4) throw new Error('nothing to compare');
  const mean = known.reduce((s, i) => s + reference[i], 0) / known.length, std = Math.sqrt(known.reduce((s, i) => s + (reference[i] - mean) ** 2, 0) / known.length);
  return Math.max(...known.map(i => Math.abs(got[i] - reference[i]))) / std;
}
