// The model pack for the demo page: the shards of ../models, served (or built) with it, unzipped into Cache Storage.
import { MODEL_SHARDS, type PackSource } from '../src/index';

const urls = import.meta.glob<string>('../models/*.bin.gz', { query: '?url', import: 'default', eager: true });

export const MODEL: PackSource = { cache: 'tinyvieneu-demo', urls: MODEL_SHARDS.map((s) => new URL(`models/${s.sha256}`, location.href).href) };

/** `onShard`: before each shard still to be fetched. */
export async function storeShards(onShard: (index: number) => void): Promise<void> {
  const cache = await caches.open(MODEL.cache);
  for (const [i, { name }] of MODEL_SHARDS.entries()) {
    if (await cache.match(MODEL.urls[i])) continue;
    onShard(i);
    const url = urls[`../models/${name}`];
    if (!url) throw new Error(`models/${name} missing: run scripts/build-model-pack.py`);
    const res = await fetch(url);
    if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}: ${name}`);
    // A server may have unzipped it already (Content-Encoding).
    const zipped = !res.headers.has('Content-Encoding');
    await cache.put(MODEL.urls[i], new Response(zipped ? res.body.pipeThrough(new DecompressionStream('gzip')) : res.body));
  }
}
