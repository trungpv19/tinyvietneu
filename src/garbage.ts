// Garbage in a worker that runs for long. V8 collects its old objects when the heap has grown enough, which for the
// small heaps here means some 10 MB a worker that nobody uses. No web API asks for a collection, but V8 does one when
// enough has been allocated outside its heap since the last: 64 MB with little in memory, over 128 MB (measured) with a
// model there. A buffer that is never written to takes no memory, so this asks for well above that.

const EVERY_MS = 20_000;
const ENOUGH = 256 << 20;

let last = 0;

/** Between two pieces of work: has V8 collect the garbage, now and then (some ms). */
export function collectGarbageNowAndThen(): void {
  const now = performance.now();
  if (now - last < EVERY_MS) return;
  last = now;
  try {
    // let go at once; where a buffer cannot be (older browsers), nothing is asked
    if ('transfer' in ArrayBuffer.prototype) (new ArrayBuffer(ENOUGH) as ArrayBuffer & { transfer(length: number): ArrayBuffer }).transfer(0);
  } catch {
    // no room for it: V8 has collected what it could
  }
}
