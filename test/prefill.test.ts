// Modified from vieneu-tts-web 0.5.0 (see NOTICE).
import { describe, expect, it } from 'vitest';
import type { BackboneDecoder } from '../src/backbone';
import { Prefill } from '../src/prefill';

/** A backbone that reads in `layers` steps. */
function backboneOf(layers: number) {
  const seen: number[][] = [];
  const backbone = {
    *prefillSteps(_: Float32Array, length: number, steps?: number): Generator<void, Float32Array> {
      seen.push([length, steps ?? -1]);
      for (let i = 0; i < layers; i++) yield;
      return Float32Array.of(length);
    },
  } as unknown as BackboneDecoder;
  return { backbone, seen };
}

describe('The prefill', () => {
  it('pauses after each layer, and passes on how many steps will follow', async () => {
    const { backbone, seen } = backboneOf(12);
    let pauses = 0;
    const p = await new Prefill(backbone, async () => void pauses++).run(new Float32Array(8), 17, 90);
    expect([pauses, p.length, [...p.hidden]]).toEqual([12, 17, [17]]);
    expect(seen).toEqual([[17, 90]]);
  });

  it('gives a read up at its next layer when cancelled, not the ones asked after', async () => {
    let pauses = 0;
    const prefill: Prefill = new Prefill(backboneOf(12).backbone, async () => {
      if (++pauses === 3) prefill.cancel();
    });
    await expect(prefill.run(new Float32Array(8), 1, 1)).rejects.toThrow(/cancelled/);
    expect(pauses).toBe(3);
    await expect(prefill.run(new Float32Array(8), 2, 1)).resolves.toMatchObject({ length: 2 });
  });
});
