# tinyvieneu

[VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo, Vietnamese text-to-speech, in the browser with as little memory as we could make it take: no server, no Python, no ONNX Runtime. A fork of [vieneu-tts-web](https://github.com/webdev-toanpham/vieneu-tts-web) 0.5.0, whose text pipeline and WebAssembly SIMD kernels do most of the work here.

> **Tiếng Việt:** Giọng đọc VieNeu-TTS v3 Turbo chạy ngay trong trình duyệt, không cần máy chủ. Tải 81.5 MB một lần, thêm khoảng 150–160 MB RAM khi đang đọc (bản gốc: 272 MB và khoảng 480–550 MB).

| Headless Chrome 158, M2 Pro, page not isolated | vieneu-tts-web 0.5.0 | tinyvieneu |
| --- | --- | --- |
| Download | 272 MB | 81.5 MB |
| Memory added, model loaded | 490 MB | 119 MB |
| Memory added, after the first three sentences | 551 MB | 154 MB |
| Memory added, after six more | 482 MB | 148 MB |

Memory is the renderer's `footprint` over that of a blank page, measured the same way for both, on a busy machine. Only this processor was measured.

## What is different

- **int4 weights** for the backbone, the acoustic decoder and the audio embeddings: a value in 4 bits, a factor for each 32 rows and column, a scale for each column (`scripts/model_pack_quantizers.py`). They stay int4 in memory. At every step a kernel multiplies them as they are and applies the factor once for 32 rows (`qlinear4` in `src/simd.ts`): about 20% less time a sentence than with int4 expanded to int8 first and the acoustic decoder in int8.
- **A model pack laid out as the engine reads it** (`models/`, `scripts/build-model-pack.py`): loading streams it from Cache Storage straight into WebAssembly memory, inside the workers. No shard is ever whole in memory.
- **The codec's weights and attention caches in int8**, as floats only for the matrix and the attention head at work.
- **The backbone's key/value cache in int8**, a scale for each head and position: a quarter of the floats' memory (up to 25 MB). Its hidden states then differ from ONNX Runtime's by about as much as ONNX Runtime's own do when its input changes by one part in a million (`test/backbone.test.ts`).
- **The phoneme dictionary searched in its compact form**: 11 MB instead of 63, with the same entries.
- **Buffers given back at once** (`ArrayBuffer.prototype.transfer`) instead of at the next garbage collection.
- **No threads, no second copy of the backbone, no downloads.** The page fetches the shards, checks them and stores them.

Quality, on 38 sentences transcribed by a speech recognizer: purely Vietnamese sentences, 3 of 1,076 words wrong here (spoken four times) and none of 538 with the original's int8 (twice); Vietnamese mixed with English terms, 17.8% of words wrong here and 18.4% with the original. Two passes of the same engine differ by 4 to 6 points.

## Usage

A browser with WebAssembly SIMD and module workers: Chrome or Edge 91+, Firefox 114+, Safari 16.4+ (only Chrome is tested here). `supportIssue()` tells whether this one will do.

The page puts the shards in Cache Storage first, **uncompressed**, after checking them against `MODEL_SHARDS`:

```ts
import { MODEL_SHARDS, VieneuTTS, toWav } from 'tinyvieneu';

const urls = MODEL_SHARDS.map((s) => `https://example.com/models/${s.name}`);
const cache = await caches.open('tinyvieneu');
for (const [i, { sha256 }] of MODEL_SHARDS.entries()) {
  if (await cache.match(urls[i])) continue;
  const gz = await (await fetch(urls[i])).arrayBuffer();
  const hash = [...new Uint8Array(await crypto.subtle.digest('SHA-256', gz))].map((b) => b.toString(16).padStart(2, '0')).join('');
  if (hash !== sha256) throw new Error('bad download');
  await cache.put(urls[i], new Response(new Blob([gz]).stream().pipeThrough(new DecompressionStream('gzip'))));
}

const tts = new VieneuTTS({ model: { cache: 'tinyvieneu', urls } });
const { audio, sampleRate } = await tts.synthesize('Xin chào! Hôm nay là ngày 12/03/2025.', { voice: 'Mai Anh' });
new Audio(URL.createObjectURL(toWav(audio, sampleRate))).play();
```

- **`synthesize(text, { voice?, signal?, onAudio?, onEstimate?, realtime? })`**: `onAudio(piece)` gets the speech as it is generated, ~0.8 s at a time, mono at 48 kHz; the pieces are then not kept, and `audio` is empty. `realtime` generates no faster than the speech plays.
- **`load()`** starts the model ahead of the first sentence; it rejects with "shard N not stored" (counted from 0) if the page has not stored it.
- **`dispose()`** stops the workers and frees everything.
- **`listVoices()`**, **`DEFAULT_VOICE`**, **`StreamPlayer`**, **`toWav`**, **`toInt16`**, **`isSupported`**: as in vieneu-tts-web.

`dist/` is plain ES modules; the workers are started with `new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })`. With Vite, set `worker: { format: 'es' }`. A strict CSP needs `wasm-unsafe-eval`: the kernels are assembled at run time.

## Development

```bash
npm install
npm test             # everything that needs only this repository
npm run test-data    # downloads VieNeu's own files (~275 MB) into .test-data/: more tests run
npm run model-pack   # rebuilds models/ and src/assets/model-pack.json from them (needs uv); the same bytes with the same numpy
npm run demo         # demo page
npm run build        # dist/
```

`scripts/sea-g2p-wasm/` rebuilds `src/g2p/` from sea-g2p's sources (Rust).

The text pipeline is checked against VieNeu-TTS's Python (chunks, pauses, phonemes, token ids), the graphs' arithmetic against ONNX Runtime, and the pack against the models it was made from (backbone, acoustic decoder, codec).

## License

Apache-2.0, as vieneu-tts-web, VieNeu-TTS and its model, sea-g2p and the MOSS Audio Tokenizer it is made from: see [NOTICE](NOTICE). The Rust crates compiled into `src/g2p/sea_g2p_bg.wasm` have licences of their own: [src/g2p/THIRD-PARTY-LICENSES](src/g2p/THIRD-PARTY-LICENSES).
