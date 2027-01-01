import { beforeAll, describe, expect, it } from 'vitest';
import manifest from '../src/assets/model-pack.json';
import config from '../src/assets/config.json';
import voices from '../src/assets/voices.json';
import { AcousticDecoder } from '../src/acoustic';
import { BackboneDecoder } from '../src/backbone';
import type { CodecSpec } from '../src/codec';
import { Int4Embeddings, headsFromPack } from '../src/model';
import { ArenaTensors, ModelPack, arenaBytes, type PackTensor } from '../src/model-pack';
import { MossDecoder } from '../src/moss';
import { SimdArena, int4Kernel } from '../src/simd';
import { fs, testData } from './data';

const shardAt = (name: string) => new URL(`../models/${name}`, import.meta.url);
const present = fs.existsSync(shardAt(manifest.shards[0].name));
const buffer = (p: string | URL) => new Uint8Array(fs.readFileSync(p)).buffer as ArrayBuffer;
const hex = async (b: ArrayBuffer) => [...new Uint8Array(await crypto.subtle.digest('SHA-256', b))].map((x) => x.toString(16).padStart(2, '0')).join('');
const openRaw = async (i: number) => new Blob([buffer(shardAt(manifest.shards[i].name))]).stream().pipeThrough(new DecompressionStream('gzip')) as ReadableStream<Uint8Array>;
const open = () => new ModelPack(manifest.tensors, openRaw);
const partOf = (pack: ModelPack, part: string) => [pack.tensors(part), (place: ArenaTensors['place']) => pack.read(part, place)] as const;
const cosine = (a: Float32Array, b: Float32Array) => {
  let [ab, aa, bb] = [0, 0, 0];
  a.forEach((v, i) => ((ab += v * b[i]), (aa += v * v), (bb += b[i] * b[i])));
  return ab / Math.sqrt(aa * bb);
};

describe('ModelPack', () => {
  const tensor = (name: string, part: string, shard: number, offset: number, length: number): PackTensor => ({ part, name, shape: [length], shard, offset, length });
  const list = [tensor('a', 'p', 0, 0, 5), tensor('b', 'p', 0, 8, 3), tensor('c', 'other', 1, 0, 4), tensor('d', 'q', 2, 2, 2)];
  const shards = [[1, 2, 3, 4, 5, 0, 0, 0, 6, 7, 8], [9, 9, 9, 9], [0, 0, 10, 11]];
  /** Shards given in chunks of `size` bytes. */
  const packOf = (size: number, from = shards) => {
    const opened: number[] = [];
    const pack = new ModelPack(list, async (i) => {
      opened.push(i);
      let at = 0;
      return new ReadableStream<Uint8Array>({
        pull: (c) => {
          if (at >= from[i].length) return c.close();
          c.enqueue(Uint8Array.from(from[i].slice(at, (at += size))));
        },
      });
    });
    return { pack, opened };
  };
  const collect = async (pack: ModelPack, part: string) => {
    const got: Record<string, Uint8Array> = {};
    await pack.read(part, (t) => (got[t.name] = new Uint8Array(t.length)));
    return Object.fromEntries(Object.entries(got).map(([k, v]) => [k, [...v]]));
  };

  it('reads parts from shards however they are cut, opening only those it needs', async () => {
    for (const size of [1, 2, 3, 7, 100]) {
      const { pack, opened } = packOf(size);
      expect(await collect(pack, 'p')).toEqual({ a: [1, 2, 3, 4, 5], b: [6, 7, 8] });
      expect(await collect(pack, 'q')).toEqual({ d: [10, 11] });
      expect(opened).toEqual([0, 2]);
      pack.close();
    }
  });

  it('refuses a shard cut short, a part read twice and an unknown part', async () => {
    await expect(collect(packOf(4, [[1, 2, 3, 4, 5, 0, 0, 0, 6]]).pack, 'p')).rejects.toThrow(/shard 0 cut short/);
    const short = packOf(4, [[1, 2, 3, 4]]).pack; // ends just where a chunk does
    await expect(collect(short, 'p')).rejects.toThrow(/shard 0 cut short/);
    expect(() => short.close()).not.toThrow(); // it would hide the error above
    const { pack } = packOf(4);
    await collect(pack, 'p');
    await expect(collect(pack, 'p')).rejects.toThrow(/out of order/);
    expect(() => pack.tensors('x')).toThrow(/no x/);
  });

  it('puts tensors in an arena, by name', async () => {
    const t = new ArenaTensors(new SimdArena(arenaBytes(list)));
    await packOf(3).pack.read('p', t.place);
    expect([...t.bytes('a')]).toEqual([1, 2, 3, 4, 5]);
    expect(t.bytes('b').byteOffset % 16).toBe(0);
    expect(() => t.float('y')).toThrow(/y missing/);
  });
});

describe.skipIf(!present)('The published pack', () => {
  if (!present) return;

  it('has the shards its manifest describes', async () => {
    for (const s of manifest.shards) {
      const b = buffer(shardAt(s.name));
      expect([s.name, b.byteLength, await hex(b)]).toEqual([s.name, s.bytes, s.sha256]);
    }
  }, 60_000);

  describe('its codec', () => {
    const paths = [
      testData('VIENEU_CODEC', 'moss_audio_tokenizer_decode_step.onnx'),
      testData('VIENEU_CODEC_DATA', 'moss_audio_tokenizer_decode_shared.data'),
      testData('VIENEU_CODEC_META', 'codec_browser_onnx_meta.json'),
    ];
    it.skipIf(paths.includes(null))('sounds as the float one', async () => {
      const [model, data, meta] = paths.map((p) => new Uint8Array(buffer(p!)));
      const spec = (JSON.parse(new TextDecoder().decode(meta)) as { streaming_decode: CodecSpec }).streaming_decode;
      const reference = MossDecoder.load(model, data, spec, 10);
      const pack = open();
      const own = await MossDecoder.fromPack(...partOf(pack, 'codec'), manifest.codec, 10);
      const presets = voices.presets as Record<string, { codes: number[][] }>;
      for (const name of ['Mai Anh', 'Thiền Tâm Đức']) {
        const codes = [...presets[name].codes, ...presets[name].codes, ...presets[name].codes];
        reference.reset();
        own.reset();
        let [signal, noise] = [0, 0];
        const time = [0, 0];
        for (let at = 0; at < codes.length; at += 10) {
          const group = Int32Array.from(codes.slice(at, at + 10).flat());
          const [ref, got] = [reference, own].map((d, i) => {
            const t = performance.now();
            const audio = d.decode(group);
            time[i] += performance.now() - t;
            return audio;
          });
          expect(got.length).toBe(ref.length);
          ref.forEach((r, i) => ((signal += r * r), (noise += (r - got[i]) ** 2)));
        }
        const snr = 10 * Math.log10(signal / noise);
        console.log(`codec, ${name}: ${codes.length} frames, SNR ${snr.toFixed(1)} dB; float ${time[0].toFixed(0)} ms, int8 ${time[1].toFixed(0)} ms`);
        expect(snr).toBeGreaterThan(25);
      }
    }, 120_000);
  });

  describe('its int4 backbone', () => {
    const paths = [testData('VIENEU_PREFILL', 'vieneu_prefill.onnx'), testData('VIENEU_BACKBONE', 'vieneu_backbone_shared.data')];
    const [H, T] = [768, 200];
    const shape = { layers: 12, heads: 12, kvHeads: 4, headDim: 64, maxPositions: 1024, prefillRows: 128 };
    let own: BackboneDecoder;
    const embeds = Float32Array.from({ length: T * H }, (_, i) => Math.sin(i * 12.9898) * 0.2);
    beforeAll(async () => {
      own = await BackboneDecoder.fromPack(...partOf(open(), 'backbone'), shape);
    }, 60_000);

    it('gives the same states however much room a chunk is given', () => {
      const run = (steps?: number) => {
        const it = own.prefillSteps(embeds, T, steps);
        let r = it.next();
        while (!r.done) r = it.next();
        const out = [r.value.slice()];
        for (let s = 0; s < 5; s++) {
          own.step(embeds.subarray(s * H, (s + 1) * H), (out[s + 1] = new Float32Array(H)));
        }
        return out;
      };
      expect(run(5)).toEqual(run());
      expect(() => own.step(embeds.subarray(0, H), new Float32Array(H))).not.toThrow();
    }, 60_000);

    it('steps to the state that the prefill gives', () => {
      const whole = own.prefill(embeds, T).slice(-H);
      own.prefill(embeds.subarray(0, (T - 1) * H), T - 1);
      const stepped = new Float32Array(H);
      own.step(embeds.subarray((T - 1) * H), stepped);
      const c = cosine(stepped, whole);
      console.log(`backbone: cosine step / prefill ${c.toFixed(4)}`);
      expect(c).toBeGreaterThan(0.9);
    }, 60_000);

    it.skipIf(paths.includes(null))('follows the int8 one', () => {
      const [model, data] = paths.map((p) => new Uint8Array(buffer(p!)));
      const c = cosine(own.prefill(embeds, T), BackboneDecoder.load(model, data, shape).prefill(embeds, T));
      console.log(`backbone: cosine int4 / int8 ${c.toFixed(4)}`);
      expect(c).toBeGreaterThan(0.9);
    }, 60_000);
  });

  it('scores a state against the audio table as its rows do', async () => {
    const pack = open();
    const [tensors, read] = partOf(pack, 'heads');
    const [H, codes] = [config.hidden_size, config.audio_vocab_size];
    const arena = new SimdArena(arenaBytes(tensors) + (H + codes) * 4 + 64, { h: H, maxRows: config.text_vocab_size, maxK: H, int4: true, kernel: int4Kernel() });
    const t = new ArenaTensors(arena);
    await read(t.place);
    const { audioEmb } = headsFromPack(t, codes);
    expect(audioEmb).toBeInstanceOf(Int4Embeddings);
    const [hidden, out, row] = [arena.alloc(H), arena.alloc(codes), new Float32Array(H)];
    hidden.forEach((_, i) => (hidden[i] = Math.cos(i * 0.7) + 0.5)); // not centred: the columns' sums count
    for (const ch of [0, 15]) {
      audioEmb.logits(ch, hidden, out);
      for (const code of [0, 17, codes - 1]) {
        audioEmb.get(ch * codes + code, row);
        expect(Math.abs(out[code] - row.reduce((s, v, i) => s + v * hidden[i], 0))).toBeLessThan(0.2);
      }
    }
  });

  const acoustic = testData('VIENEU_ACOUSTIC', 'vieneu_acoustic_cached.onnx');
  it.skipIf(!acoustic)('has an int4 acoustic decoder that follows the int8 one', async () => {
    const heads = config.local_num_attention_heads;
    const H = config.hidden_size;
    const own = await AcousticDecoder.fromPack(...partOf(open(), 'acoustic'), heads);
    const decoders = [own, AcousticDecoder.load(new Uint8Array(buffer(acoustic!)), heads)];
    const [a, b] = decoders.map((decoder) => {
      const states = new Float32Array(16 * H);
      decoder.reset();
      for (let t = 0; t < 16; t++) decoder.run(Float32Array.from({ length: H }, (_, i) => Math.sin((t * H + i) * 12.9898) * 0.2 + 0.03), 1, states.subarray(t * H, (t + 1) * H));
      return states;
    });
    const c = cosine(a, b);
    console.log(`acoustic: cosine int4 / int8 ${c.toFixed(4)}`);
    expect(c).toBeGreaterThan(0.95);
  });
});
