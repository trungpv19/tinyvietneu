// Modified from vieneu-tts-web 0.5.0 (see NOTICE).
// The backbone's prefill: reading a chunk's prompt at once (backbone.ts prefill), into the
// backbone's own cache, between the chunks. (Upstream can also read it in a worker of its own
// while the chunk before is generated: a second copy of the weights, for less than a tenth of a
// second a chunk.)

import type { BackboneDecoder } from './backbone';

/** A prompt read: the backbone's state after it, where the steps go on from. */
export interface Prefilled {
  /** The hidden state of the prompt's last position (H floats). */
  hidden: Float32Array;
  /** Positions read. */
  length: number;
  /** Time the prefill took. */
  ms: number;
}

/** What a read given up rejects with. */
export const cancelled = () => new Error('prefill: cancelled');

/** The prefill in this worker, into `backbone`'s cache, a layer at a time with `pause()` in between. */
export class Prefill {
  /** Goes up at each cancel(): a read of an earlier one stops. */
  private epoch = 0;

  constructor(
    private readonly backbone: BackboneDecoder,
    private readonly pause: () => Promise<void>,
  ) {}

  /** Reads `length` positions of prompt embeddings (length × H floats); at most `steps` steps follow. */
  async run(embeds: Float32Array, length: number, steps: number): Promise<Prefilled> {
    const t = performance.now();
    const epoch = this.epoch;
    const layers = this.backbone.prefillSteps(embeds, length, steps);
    for (;;) {
      const r = layers.next();
      if (r.done) return { hidden: r.value, length, ms: performance.now() - t };
      // Audio decoded meanwhile goes on to the page (and a cancel comes in).
      await this.pause();
      if (epoch !== this.epoch) throw cancelled();
    }
  }

  /**
   * Gives up the reads asked so far (their sentence was cancelled): each stops at its next
   * layer and rejects, rather than work on to the end for nothing.
   */
  cancel(): void {
    this.epoch++;
  }
}
