// Modified from vieneu-tts-web 0.5.0 (see NOTICE).
import { DEFAULT_VOICE, MODEL_SHARDS, StreamPlayer, VieneuTTS, listVoices, supportIssue, toWav } from '../src/index';
import { joinAudio } from '../src/wav';
import { MODEL, storeShards } from './shards';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const text = $<HTMLTextAreaElement>('text');
const voice = $<HTMLSelectElement>('voice');
const speak = $<HTMLButtonElement>('speak');
const stop = $<HTMLButtonElement>('stop');
const status = $<HTMLParagraphElement>('status');
const audio = $<HTMLAudioElement>('audio');

const issue = supportIssue();
if (issue === 'missing-api') status.textContent = 'Trình duyệt này thiếu Web Worker hoặc WebAssembly SIMD: không chạy được model.';
else if (issue === 'too-small') status.textContent = 'Máy báo dưới 2 GB bộ nhớ: có thể không đủ để chạy model; vẫn thử được.';

for (const v of await listVoices()) voice.add(new Option(`${v.name} — ${v.description}`, v.name, false, v.name === DEFAULT_VOICE));

const tts = new VieneuTTS({ model: MODEL });

// Plays the speech as it comes; on a device slower than speech, it holds back enough first.
let reading = '';
const player = new StreamPlayer({ onBuffering: (b) => (status.textContent = b ? 'Đang đệm (máy tạo giọng chậm hơn tốc độ đọc)…' : reading) });
let controller: AbortController | null = null;

speak.onclick = async () => {
  player.unlock();
  player.start();
  controller?.abort();
  controller = new AbortController();
  speak.disabled = true;
  stop.disabled = false;
  const started = performance.now();
  let firstAt = 0;
  const pieces: Float32Array[] = [];
  try {
    await storeShards((i) => (status.textContent = `Đang tải model… ${i + 1}/${MODEL_SHARDS.length}`));
    status.textContent = 'Đang tạo giọng…';
    const { sampleRate, stats } = await tts.synthesize(text.value, {
      voice: voice.value,
      signal: controller.signal,
      // Played as it is generated: no faster than it plays, which spares the battery.
      realtime: true,
      onEstimate: (e) => player.expect(e),
      onAudio: (piece) => {
        if (!firstAt) {
          firstAt = performance.now();
          status.textContent = reading = `Đang đọc (âm thanh đầu sau ${((firstAt - started) / 1000).toFixed(1)} s)…`;
        }
        pieces.push(piece);
        player.push(piece, 48000);
      },
    });
    player.end();
    const samples = joinAudio(pieces);
    const seconds = samples.length / sampleRate;
    // The device's own time: without the waits for the playback.
    const took = (stats.ms - stats.idleMs) / 1000;
    status.textContent =
      `${seconds.toFixed(1)} s âm thanh, máy tạo mất ${took.toFixed(1)} s (×${(seconds / took).toFixed(1)} thời gian thực)` +
      (stats.idleMs > 500 ? `, nghỉ ${(stats.idleMs / 1000).toFixed(1)} s theo nhịp phát` : '') +
      `; bắt đầu đọc sau ${((firstAt - started) / 1000).toFixed(1)} s.`;
    URL.revokeObjectURL(audio.src);
    audio.src = URL.createObjectURL(toWav(samples, sampleRate)); // to play again or download
  } catch (err) {
    player.end(); // nothing more is coming: what there is plays out, then the audio output rests
    status.textContent = err instanceof DOMException && err.name === 'AbortError' ? 'Đã dừng.' : `Lỗi: ${String(err)}`;
  } finally {
    speak.disabled = false;
    stop.disabled = true;
  }
};

stop.onclick = () => {
  controller?.abort();
  player.stop();
};
