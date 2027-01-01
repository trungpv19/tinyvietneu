// The model pack (scripts/build-model-pack.py): the weights as the engine keeps them in memory, in shards the page has put
// in Cache Storage, uncompressed. Loading streams them from there straight into WebAssembly memory, in this worker: no
// shard is ever whole in memory, or passes through the page. The manifest is part of this code, never downloaded.

import type { SimdArena } from './simd';

export interface PackTensor {
  part: string;
  name: string;
  shape: number[];
  shard: number;
  offset: number;
  length: number;
}

export interface PackManifest {
  version: number;
  shards: Array<{ name: string; bytes: number; sha256: string; rawBytes: number }>;
  tensors: PackTensor[];
  /** The codec's transformers (codec.ts CodecStage). */
  codec: Array<{ layers: number; context: number }>;
}

/** Where the page keeps the shards: a cache of Cache Storage, and each shard's key in it. */
export interface PackSource {
  cache: string;
  urls: string[];
}

/** Gives a buffer's memory back now: large ones otherwise stay until a garbage collection, which may be minutes away. */
export function release(buffer: ArrayBufferLike): void {
  (buffer as ArrayBuffer & { transfer?: (length: number) => ArrayBuffer }).transfer?.(0);
}

/** Opens shard `index` as stored. */
export async function openShard({ cache, urls }: PackSource, index: number): Promise<ReadableStream<Uint8Array>> {
  const body = (await (await caches.open(cache)).match(urls[index]))?.body;
  if (!body) throw new Error(`model pack: shard ${index} not stored`);
  return body;
}

type Reader = ReadableStreamDefaultReader<Uint8Array>;

export class ModelPack {
  private index = -1;
  private reader: Reader | null = null;
  /** Bytes of the shard passed so far, and what is left of the last chunk read. */
  private position = 0;
  private chunk = new Uint8Array(0);

  constructor(
    private readonly all: PackTensor[],
    private readonly open: (index: number) => Promise<ReadableStream<Uint8Array>>,
  ) {}

  /** The tensors of `part`. */
  tensors(part: string): PackTensor[] {
    const list = this.all.filter((t) => t.part === part);
    if (!list.length) throw new Error(`model pack: no ${part}`);
    return list;
  }

  /** Every tensor of `part`, in the pack's order (parts too are read in that order), each into the bytes `place` gives for it. */
  async read(part: string, place: (tensor: PackTensor) => Uint8Array): Promise<void> {
    for (const t of this.tensors(part)) {
      if (t.shard !== this.index) await this.start(t.shard);
      if (t.offset < this.position) throw new Error(`model pack: ${t.name} read out of order`);
      await this.pass(t.offset - this.position, null);
      await this.pass(t.length, place(t));
    }
  }

  /** Lets the shard being read go. */
  close(): void {
    release(this.chunk.buffer);
    this.chunk = new Uint8Array(0);
    void this.reader?.cancel().catch(() => undefined);
    this.reader = null;
  }

  private async start(index: number): Promise<void> {
    this.close();
    this.reader = (await this.open(index)).getReader();
    [this.index, this.position] = [index, 0];
  }

  /** The next `length` bytes, into `to` or skipped. */
  private async pass(length: number, to: Uint8Array | null): Promise<void> {
    for (let at = 0; at < length; ) {
      if (!this.chunk.length) {
        const drained = this.chunk.buffer;
        this.chunk = new Uint8Array(0); // close() must not find a buffer already given back
        release(drained);
        const r = await this.reader!.read();
        if (r.done) throw new Error(`model pack: shard ${this.index} cut short`);
        this.chunk = r.value as Uint8Array<ArrayBuffer>;
      }
      const n = Math.min(length - at, this.chunk.length);
      to?.set(this.chunk.subarray(0, n), at);
      this.chunk = this.chunk.subarray(n);
      this.position += n;
      at += n;
    }
  }
}

/** Bytes an arena needs for these tensors (each aligned to 16). */
export const arenaBytes = (tensors: PackTensor[]) => tensors.reduce((n, t) => n + t.length + 16, 0);

/** A part's tensors in an arena, by name: `place` is for ModelPack.read. */
export class ArenaTensors {
  private readonly placed = new Map<string, { bytes: Uint8Array; shape: number[] }>();

  constructor(readonly arena: SimdArena) {}

  readonly place = (t: PackTensor): Uint8Array => {
    const bytes = this.arena.allocBytes(t.length);
    this.placed.set(t.name, { bytes, shape: t.shape });
    return bytes;
  };

  private get(name: string): { bytes: Uint8Array; shape: number[] } {
    const t = this.placed.get(name);
    if (!t) throw new Error(`model pack: ${name} missing`);
    return t;
  }

  shape(name: string): number[] {
    return this.get(name).shape;
  }

  bytes(name: string): Uint8Array {
    return this.get(name).bytes;
  }

  int8(name: string): Int8Array {
    const { bytes } = this.get(name);
    return new Int8Array(bytes.buffer, bytes.byteOffset, bytes.length);
  }

  int32(name: string): Int32Array {
    const { bytes } = this.get(name);
    return new Int32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  }

  float(name: string): Float32Array {
    const { bytes } = this.get(name);
    return new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  }
}
