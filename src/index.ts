// Modified from vieneu-tts-web 0.5.0 (see NOTICE).
// vieneu-tts-web: VieNeu-TTS v3 Turbo (Vietnamese text-to-speech) running in the browser.

import manifest from './assets/model-pack.json';

export { VieneuTTS, type VieneuOptions, type SynthesizeOptions, type Speech, type SpeechEstimate } from './tts';
export { DEFAULT_VOICE, listVoices, type VoiceInfo } from './voices';
export { hasWasmSimd, isSupported, supportIssue, type SupportIssue } from './support';
export type { PackSource } from './model-pack';
export type { SpeechStats } from './protocol';
export type { Int8Kernel } from './simd';
export { toInt16, toWav } from './wav';
export { StreamPlayer, type StreamPlayerOptions } from './player';

/** The model pack's files (in models/ of this repository, gzipped), for `VieneuOptions.model`: names, sizes and sha256. */
export const MODEL_SHARDS: ReadonlyArray<{ name: string; bytes: number; sha256: string }> = manifest.shards.map(({ name, bytes, sha256 }) => ({ name, bytes, sha256 }));
