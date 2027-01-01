// Modified from vieneu-tts-web 0.5.0 (see NOTICE).
// The page side: starts the worker, hands it sentences.

import type { PackSource } from './model-pack';
import { REALTIME_LEAD, type Request, type Response, type SpeechStats } from './protocol';
import type { Int8Kernel } from './simd';
import { DEFAULT_VOICE } from './voices';
import { joinAudio } from './wav';

export interface VieneuOptions {
  /**
   * Relaxed SIMD where the browser has it (Chrome): ~1.5× faster. `false` runs the kernels of
   * browsers without it (the same results for the int8 layers), to compare. Default: true.
   */
  relaxedSimd?: boolean;
  /**
   * The int8 kernel to run rather than the fastest of this browser and CPU (ignored if it
   * cannot run here), to compare speeds: all give the same audio. 'dot16', 'extmul' or
   * 'extmul2' with plain SIMD, 'rdot7' or 'rdot8' with relaxed SIMD.
   */
  int8Kernel?: Int8Kernel;
  /**
   * Where the page keeps the model pack: a cache of Cache Storage, and the key of each of
   * MODEL_SHARDS in it, stored uncompressed. The engine itself never uses the network:
   * downloading the shards and checking them is the page's.
   */
  model: PackSource;
}

export interface SynthesizeOptions {
  /** Preset voice name (see listVoices); the default voice otherwise. */
  voice?: string;
  /** Cancels the sentence: the promise rejects with an AbortError, the model stops at the next frame. */
  signal?: AbortSignal;
  /**
   * Each piece of the speech as soon as it is generated (about 0.8 s at a time, in order),
   * before the promise resolves: play it while the rest is generated. The pieces are not kept:
   * the promise then resolves with an empty `audio`.
   */
  onAudio?: (audio: Float32Array) => void;
  /**
   * Before the first piece of audio, the speech's length in seconds: `seconds` likely (by its
   * syllables, a little more than most voices take), `maxSeconds` at most (its chunks' frame
   * caps). StreamPlayer buffers by it.
   */
  onEstimate?: (estimate: SpeechEstimate) => void;
  /**
   * For speech played while it is generated (`onAudio`, StreamPlayer): generate in step with
   * the playback rather than as fast as the device can. Once the generation is 2 seconds of
   * speech ahead of what has played (it plays in real time from its first piece), or the
   * number of seconds given, it waits, frame by frame. The same work then spreads over the
   * time the speech takes to play: less battery and heat on a phone, and nothing generated
   * for nothing when the listener stops. A device slower than speech never waits. Not for
   * speech wanted whole as soon as possible: the promise resolves about when the speech would
   * end playing. Default: false.
   */
  realtime?: boolean | number;
}

/** A sentence's length before it is generated, in seconds (SynthesizeOptions.onEstimate). */
export interface SpeechEstimate {
  seconds: number;
  maxSeconds: number;
  /** With `realtime`: the seconds of speech the generation keeps ahead of the playback. */
  lead?: number;
}

export interface Speech {
  /** Mono samples in [-1, 1]; empty if `onAudio` was given the pieces. */
  audio: Float32Array;
  /** 48000. */
  sampleRate: number;
  /** Where the time went. */
  stats: SpeechStats;
}

const abortError = () => new DOMException('The operation was aborted.', 'AbortError');

/**
 * VieNeu-TTS in a Web Worker. One instance holds one copy of the model (hundreds of MB of memory
 * once loaded): create it once and keep it.
 */
export class VieneuTTS {
  private worker: Worker | null = null;
  private nextId = 1;
  private readonly pending = new Map<
    number,
    {
      resolve: (s: Speech) => void;
      reject: (err: Error) => void;
      pieces: Float32Array[];
      onAudio?: (audio: Float32Array) => void;
      onEstimate?: (estimate: SpeechEstimate) => void;
    }
  >();
  private ready: Promise<void> | null = null;
  private settle: { resolve: () => void; reject: (err: Error) => void } | null = null;

  constructor(private readonly options: VieneuOptions) {}

  /**
   * Starts the model; `synthesize` does the same by itself. Rejects if a shard is not there;
   * calling again retries.
   */
  load(): Promise<void> {
    if (this.ready) return this.ready;
    const worker = this.ensure();
    this.ready = new Promise<void>((resolve, reject) => (this.settle = { resolve, reject }));
    this.post(worker, { type: 'load' });
    return this.ready;
  }

  /** Speech for `text`, read like VieNeu-TTS's server reads it (numbers, dates, pauses…). */
  synthesize(text: string, { voice = DEFAULT_VOICE, signal, onAudio, onEstimate, realtime = false }: SynthesizeOptions = {}): Promise<Speech> {
    if (signal?.aborted) return Promise.reject(abortError());
    let worker: Worker;
    try {
      worker = this.ensure();
    } catch (err) {
      return Promise.reject(err instanceof Error ? err : new Error(String(err)));
    }
    void this.load().catch(() => undefined); // its failure is this sentence's error too
    const id = this.nextId++;
    let onAbort = () => {};
    return new Promise<Speech>((resolve, reject) => {
      this.pending.set(id, { resolve, reject, pieces: [], onAudio, onEstimate });
      onAbort = () => {
        if (!this.pending.delete(id)) return;
        this.post(worker, { type: 'cancel', id });
        reject(abortError());
      };
      signal?.addEventListener('abort', onAbort, { once: true });
      const lead = realtime === true ? REALTIME_LEAD : realtime === false || !(realtime >= 0) ? undefined : realtime;
      this.post(worker, { type: 'synth', id, text, voice, lead });
      // The signal may outlive many sentences: left on it, the listener would keep this one's audio.
    }).finally(() => signal?.removeEventListener('abort', onAbort));
  }

  /** Stops the worker and frees the model; pending sentences reject. The instance can load again. */
  dispose(): void {
    this.reset(abortError());
  }

  private post(worker: Worker, msg: Request): void {
    worker.postMessage(msg);
  }

  private ensure(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
    worker.onmessage = (e: MessageEvent<Response>) => this.receive(e.data);
    // The worker itself broke (failed to start, or crashed, e.g. out of memory).
    worker.onerror = (e) => {
      e.preventDefault();
      this.reset(new Error(e.message || 'VieNeu worker failed'));
    };
    const { model, relaxedSimd, int8Kernel } = this.options;
    this.post(worker, { type: 'init', config: { model, relaxedSimd, int8Kernel } });
    this.worker = worker;
    return worker;
  }

  private receive(msg: Response): void {
    switch (msg.type) {
      case 'ready':
        this.settle?.resolve();
        this.settle = null;
        return;
      case 'load-error':
        this.settle?.reject(new Error(msg.message));
        this.settle = null;
        this.ready = null; // load() tries again
        return;
    }
    const job = this.pending.get(msg.id);
    if (!job) return; // cancelled meanwhile
    if (msg.type === 'estimate') {
      try {
        job.onEstimate?.({ seconds: msg.seconds, maxSeconds: msg.maxSeconds, ...(msg.lead === undefined ? {} : { lead: msg.lead }) });
      } catch (err) {
        reportError(err);
      }
      return;
    }
    if (msg.type === 'audio') {
      if (!job.onAudio) return void job.pieces.push(msg.audio);
      try {
        job.onAudio(msg.audio);
      } catch (err) {
        reportError(err); // the page's callback failed: the sentence goes on
      }
      return;
    }
    this.pending.delete(msg.id);
    if (msg.type === 'done') job.resolve({ audio: joinAudio(job.pieces), sampleRate: msg.sampleRate, stats: msg.stats });
    else job.reject(new Error(msg.message));
  }

  private reset(error: Error): void {
    this.worker?.terminate();
    this.worker = null;
    this.settle?.reject(error);
    this.settle = null;
    this.ready = null;
    for (const job of this.pending.values()) job.reject(error);
    this.pending.clear();
  }
}
