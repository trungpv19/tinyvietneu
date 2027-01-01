#!/usr/bin/env bash
# Modified from vieneu-tts-web 0.5.0 (see NOTICE).
# Builds sea-g2p (Vietnamese text normalization + phonemizer used by VieNeu-TTS) as a
# WebAssembly module, into src/g2p/ (committed, so building the library needs no Rust).
#
# Needs: git, curl, a Rust toolchain with the wasm32-unknown-unknown target, and wasm-bindgen's
# command line in the version Cargo.lock has:
#   rustup target add wasm32-unknown-unknown && cargo install wasm-bindgen-cli --version 0.2.130
#
# The version must match the one the VieNeu-TTS model was trained and served with
# (its uv.lock pins sea-g2p 0.9.1): the phonemes it produces are the model's input.
set -euo pipefail

# Homebrew's rustup is keg-only: its cargo is not on PATH by default.
command -v cargo >/dev/null || export PATH="/opt/homebrew/opt/rustup/bin:$HOME/.cargo/bin:$PATH"

VERSION=v0.9.1
here="$(cd "$(dirname "$0")" && pwd)"
out="$here/../../src/g2p"
work="$(cd "$(mktemp -d)" && pwd -P)"
trap 'rm -rf "$work"' EXIT

git clone --quiet --depth 1 --branch "$VERSION" https://github.com/pnnbao97/sea-g2p.git "$work/sea-g2p"
cd "$work/sea-g2p"
git apply "$here/sea-g2p-wasm.patch"

# fancy-regex turns on the regex engines that build DFAs, whatever its user asks for: 8 MB of tables for
# sea-g2p's patterns. The others give the same matches.
FANCY=fancy-regex-0.13.0
curl -fsSL "https://static.crates.io/crates/fancy-regex/$FANCY.crate" -o "$work/$FANCY.crate"
echo "531e46835a22af56d1e3b66f04844bed63158bc094a628bec1d321d9b4c44bf2  $work/$FANCY.crate" | shasum -a 256 -c -
tar xzf "$work/$FANCY.crate" -C "$work"
perl -0pi -e 's/"nfa",\s*"dfa",\s*"hybrid",/"nfa-thompson", "nfa-pikevm", "nfa-backtrack",/' "$work/$FANCY/Cargo.toml"
grep -q '"nfa-pikevm"' "$work/$FANCY/Cargo.toml"
# And it gives each unit of a list ("km2", "gallon"...) an engine of its own, 500 in all: those are matched directly.
patch -p1 -s -d "$work/$FANCY" < "$here/fancy-regex-short-patterns.patch"

# No path of this machine in the module: the compiler puts the sources' in its panic messages.
export RUSTFLAGS="--remap-path-prefix=$work=/build --remap-path-prefix=${CARGO_HOME:-$HOME/.cargo}=/cargo --remap-path-prefix=${RUSTUP_HOME:-$HOME/.rustup}=/rustup"
cargo build --release --locked --target wasm32-unknown-unknown --no-default-features --features wasm
wasm-bindgen --target web --out-name sea_g2p --out-dir "$work/pkg" target/wasm32-unknown-unknown/release/sea_g2p_rs.wasm

if grep -aqF -e "$HOME" -e "$work" "$work/pkg/sea_g2p_bg.wasm"; then echo "a local path is left in the module" >&2; exit 1; fi

mkdir -p "$out"
cp "$work/pkg/sea_g2p.js" "$work/pkg/sea_g2p.d.ts" "$work/pkg/sea_g2p_bg.wasm" "$work/pkg/sea_g2p_bg.wasm.d.ts" "$out/"
cp "$work/sea-g2p/LICENSE" "$out/LICENSE"
echo "sea-g2p $VERSION (wasm) -> $out"
