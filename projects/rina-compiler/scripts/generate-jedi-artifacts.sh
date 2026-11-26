#!/usr/bin/env bash
# Generate the JEDI artifacts used by the evaluation battery.
set -euo pipefail

if [[ -z "${CONDA_PREFIX:-}" ]]; then
  echo "Activate the rina-compiler Conda environment first." >&2
  exit 1
fi
for command in python alkaid; do
  if ! command -v "$command" >/dev/null; then
    echo "Missing required command: $command" >&2
    exit 1
  fi
done

cd "$(dirname "$0")/.."
bench=bench/jedi_linear_official
out="$bench/out"
mkdir -p "$out"

# Never overwrite a pre-existing project, including partial results.
generate_alkaid() {
  local model="$1" target="$2"
  if [[ -s "$target/model/comb.json.gz" && -s "$target/metadata.json" && -s "$target/mismatches.json" ]]; then
    echo "Using existing $target/model/comb.json.gz"
  elif [[ -e "$target" ]]; then
    echo "Incomplete output already exists: $target; inspect it before retrying." >&2
    return 1
  else
    alkaid convert "$model" "$target" --flavor verilog --latency-cutoff 5
  fi
}

generate_alkaid \
  "$bench/models/3feat-perminv_p8_epoch=1087-acc=66.97%-val_acc=66.60%-EBOPs=170586.keras" \
  "$out/3feat-perminv_p8_acc66.97"
generate_alkaid \
  "$bench/models/16feat-perminv_p16_epoch=1795-acc=78.62%-val_acc=78.27%-EBOPs=116699.keras" \
  "$out/16feat-perminv_p16_acc78.62"

if [[ -s "$out/graphite_emit_p8x3f/rtl/model/comb.json.gz" && \
      -s "$out/graphite_emit_p8x3f/rtl/metadata.json" && \
      -s "$out/graphite_emit_p8x3f/rtl/src/jedi_linear_graphite.v" && \
      -s "$out/graphite_emit_p8x3f/hls/metadata.json" ]]; then
  echo "Using existing $out/graphite_emit_p8x3f/rtl/model/comb.json.gz"
elif [[ -e "$out/graphite_emit_p8x3f" ]]; then
  echo "Incomplete output already exists: $out/graphite_emit_p8x3f; inspect it before retrying." >&2
  exit 1
else
  python "$bench/emit_rtl.py" "$bench/graph_p8x3f"
fi

echo "JEDI evaluation artifacts are available under $out."
