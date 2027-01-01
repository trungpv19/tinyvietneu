// The attention cache of a layer of the codec (moss.ts).

import type { SimdArena } from './simd';

const HEADS = 4;
const HEAD = 64;
const DIM = HEADS * HEAD;

/**
 * A layer's keys and values at the positions it can still see, a row of int8 each and a scale
 * for either half (as floats, all the layers' windows would take 29 MB: they are
 * floats, transposed, only for the head at work).
 */
export class LayerCache {
  private readonly q: Int8Array;
  private readonly scales: Float32Array;
  private readonly row = new Float32Array(DIM);
  private readonly peak = new Float32Array(1);

  /** For the last `context` positions. In the arena: a short sentence touches, and takes, little of it. */
  constructor(arena: SimdArena, context: number) {
    this.q = arena.allocInt8(context * 2 * DIM);
    this.scales = arena.alloc(context * 2);
  }

  /** Bytes of the arena it takes. */
  static bytes(context: number): number {
    return context * 2 * (DIM + 4) + 2 * 16;
  }

  /** Head `hd`'s first `used` positions → `keys` [HEAD][cap] and `values` [cap][HEAD]. */
  load(hd: number, used: number, cap: number, keys: Float32Array, values: Float32Array): void {
    const { q, scales } = this;
    const o = hd * HEAD;
    // By blocks of positions: the keys' columns are far apart in memory.
    for (let p0 = 0; p0 < used; p0 += 16) {
      const p1 = Math.min(used, p0 + 16);
      for (let d = 0; d < HEAD; d++) for (let p = p0; p < p1; p++) keys[d * cap + p] = q[p * 2 * DIM + o + d] * scales[p * 2];
    }
    for (let p = 0; p < used; p++) {
      const scale = scales[p * 2 + 1];
      for (let d = 0, to = p * HEAD, at = (p * 2 + 1) * DIM + o; d < HEAD; d++) values[to + d] = q[at + d] * scale;
    }
  }

  /**
   * Drops the first `drop` positions of `used` + `rows`, and takes in the new `rows`: `keys` [HEADS · HEAD][cap] and
   * `values` [HEADS][cap][HEAD], from position 0.
   */
  store(used: number, rows: number, drop: number, cap: number, keys: Float32Array, values: Float32Array): void {
    const { q, scales, row } = this;
    if (drop) {
      q.copyWithin(0, drop * 2 * DIM, used * 2 * DIM);
      scales.copyWithin(0, drop * 2, used * 2);
    }
    for (let from = Math.max(0, drop - used), p = Math.max(0, used - drop); from < rows; from++, p++) {
      for (let d = 0; d < DIM; d++) row[d] = keys[d * cap + from];
      this.put(p * 2);
      for (let hd = 0; hd < HEADS; hd++) for (let d = 0, at = (hd * cap + from) * HEAD; d < HEAD; d++) row[hd * HEAD + d] = values[at + d];
      this.put(p * 2 + 1);
    }
  }

  /** `row` as int8, half-row `at`. Its largest value is kept in a typed array: as a variable, V8 made an object of it at every step (60 MB a sentence). */
  private put(at: number): void {
    const { q, row, scales, peak } = this;
    peak[0] = 0;
    for (let d = 0; d < DIM; d++) {
      if (row[d] > peak[0]) peak[0] = row[d];
      else if (-row[d] > peak[0]) peak[0] = -row[d];
    }
    scales[at] = peak[0] / 127 || 1;
    for (let d = 0, to = at * DIM; d < DIM; d++) q[to + d] = Math.round(row[d] / scales[at]);
  }
}
