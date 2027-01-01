# sea-g2p for the browser

[sea-g2p](https://github.com/pnnbao97/sea-g2p) (Apache-2.0) turns Vietnamese text into
the phonemes VieNeu-TTS reads: it normalizes numbers, dates, units, abbreviations, URLs…
and phonemizes Vietnamese with English code-switching. It is written in Rust and ships
for Python; `build.sh` builds it as WebAssembly so VieNeu-TTS can run in the browser.

`sea-g2p-wasm.patch` (against tag `v0.9.1`, the version VieNeu-TTS pins):

- the Python bindings (PyO3), the memory map and rayon become optional features
  (`python`, `mmap`; both on by default, so the Python build is unchanged);
- the dictionary can be read from bytes in memory, shared by the normalizer and the
  G2P engine without a second copy (`PhonemeDict::from_bytes`, `G2PEngine::from_bytes`);
- that dictionary can be the compact one of the model pack, searched as it is (`src/core/compact.rs`,
  written by `scripts/model_pack_dictionary.py`): 11 MB instead of 63;
- regular expressions run without DFAs, and the module is built for size: 8 MB less memory;
- `fancy-regex-short-patterns.patch` (against fancy-regex 0.13.0): short patterns, such as each unit of a list, are
  matched without a regex engine of their own. 95 engines instead of 611: 2 MB less, and a third less time;
- `src/wasm.rs` (feature `wasm`) exposes `SeaG2p` (`run`, `normalize`, `phonemize`)
  and `puncNorm` through wasm-bindgen — the same pipeline as `SEAPipeline("vi")`.

The output (`sea_g2p.js` + `sea_g2p_bg.wasm`) is committed under `src/g2p/`, so
building the library needs no Rust.

    bash scripts/sea-g2p-wasm/build.sh

Checked against the Python package on the sample book and tricky normalization cases
(numbers, dates, money, units, URLs, emails, English words): identical output.

The compact dictionary was compared with the original on every string in it (2.66 million, and variants
that are not): the same answers. The build without DFAs was compared with the one before on 1,295 texts, the one without engines for short
patterns on 14,003 (every word of the normalizer's tables with numbers, and random mixtures): the same output.
