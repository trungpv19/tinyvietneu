/// <reference lib="webworker" />
// Modified from vieneu-tts-web 0.5.0 (see NOTICE).
// The audio codec in a worker of its own (see codec.ts), started by the model's worker:
// frames in, 48 kHz audio out, in the order asked. No ONNX Runtime here: moss.ts.

import { collectGarbageNowAndThen } from './garbage';
import { LocalCodec, type CodecRequest, type CodecResponse } from './codec';
import { ModelPack, openShard } from './model-pack';
import { MossDecoder } from './moss';
import { useInt8Kernel } from './simd';

declare const self: DedicatedWorkerGlobalScope;

const post = (msg: CodecResponse, transfer: Transferable[] = []) => self.postMessage(msg, transfer);
const message = (err: unknown) => (err instanceof Error ? err.message : String(err));

let codec: LocalCodec | null = null;

self.onmessage = (e: MessageEvent<CodecRequest>) => {
  const msg = e.data;
  if (msg.type === 'init') {
    useInt8Kernel(msg.kernel);
    const pack = new ModelPack(msg.tensors, (index) => openShard(msg.source, index));
    MossDecoder.fromPack(msg.tensors, (place) => pack.read('codec', place), msg.stages, msg.maxFrames)
      .finally(() => pack.close())
      .then(
        (decoder) => {
          codec = new LocalCodec(decoder);
          post({ type: 'ready' });
        },
        (err: unknown) => post({ type: 'init-error', message: message(err) }),
      );
    return;
  }
  const { id, stream, codes } = msg;
  if (!codec) return post({ type: 'error', id, message: 'codec: not started' });
  codec.decode(stream, codes).then(
    ({ audio, ms }) => {
      post({ type: 'audio', id, audio, ms }, [audio.buffer]);
      collectGarbageNowAndThen();
    },
    (err: unknown) => post({ type: 'error', id, message: message(err) }),
  );
};
