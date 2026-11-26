#!/usr/bin/env bash
set -euo pipefail

# TensorFlow emits these startup messages before its log level takes effect.
exec env \
  LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6${LD_PRELOAD:+:$LD_PRELOAD}" \
  python3 main.py "$@" 2> >(
    sed -u \
      -e '/^WARNING: All log messages before absl::InitializeLog() is called are written to STDERR$/d' \
      -e '/^I[0-9].* cudart_stub\.cc:[0-9]*] Could not find cuda drivers on your machine, GPU will not be used\.$/d' >&2
  )

