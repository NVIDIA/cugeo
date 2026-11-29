#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# rustup and the toolchain rust-toolchain.toml ($1) pins, with its profile and components.
set -eu
toml=$1
case $(uname -m) in
  x86_64) sha=20a06e644b0d9bd2fbdbfd52d42540bdde820ea7df86e92e533c073da0cdd43c ;;
  aarch64) sha=e3853c5a252fca15252d07cb23a1bdd9377a8c6f3efa01531109281ae47f841c ;;
  *) echo "install-rust: unsupported machine $(uname -m)" >&2; exit 2 ;;
esac
tmp=$(mktemp -d)
curl -fsSL --retry 5 -o "$tmp/rustup-init" "https://static.rust-lang.org/rustup/archive/1.28.2/$(uname -m)-unknown-linux-gnu/rustup-init"
echo "$sha  $tmp/rustup-init" | sha256sum -c -
chmod +x "$tmp/rustup-init"
"$tmp/rustup-init" -y -q --no-modify-path --profile minimal --default-toolchain none
rm -rf "$tmp"
channel=$(sed -n 's/^channel *= *"\(.*\)"$/\1/p' "$toml")
profile=$(sed -n 's/^profile *= *"\(.*\)"$/\1/p' "$toml")
components=$(sed -n 's/^components *= *\[\(.*\)\]$/\1/p' "$toml" | tr -d '" ' | tr ',' ' ')
[ -n "$channel" ] && [ -n "$profile" ] || { echo "install-rust: no channel or profile in $toml" >&2; exit 1; }
set --
for component in $components; do set -- "$@" -c "$component"; done
rustup toolchain install "$channel" --profile "$profile" "$@"
rustup default "$channel"
cargo --version
