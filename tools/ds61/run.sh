#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
base=${DS61_ROOT:-"$(dirname "$src")/hyperoffload-env/perf_runs/ds61"}
device=${1:?physical NPU pair}
name=${2:?unique run name}
shift 2
if [[ ! $device =~ ^(auto|0,1|2,3|4,5|6,7)$ ]]; then
    echo "DS61 requires auto or a physical NPU pair: 0,1 / 2,3 / 4,5 / 6,7" >&2
    exit 2
fi
[[ $name =~ ^[a-zA-Z0-9_]+$ ]] || exit 2
cd "$base"
bash baseline.sh verify
work="$base/run_$name"
mkdir "$work"
cp -a runner/{.dockerignore,Dockerfile,wheels,run.sh,run_boundary.py,fsdp2.yaml,config} "$work/"
cp runner/train.sh "$work/frozen_train.sh"
cp runner/smoke.py "$work/original.py"
cp "$src"/tools/ds61/{launch.py,smoke.py,train.sh} "$work/"
cp "$src"/tools/ds61/fsdp2-dual.yaml "$work/"
cp -a "$src"/src/hyper_offload "$work/"
mkdir "$work/home"
if [[ -d runner/home/.cache ]]; then cp -a runner/home/.cache "$work/home/"; fi
export NPUS="${device#auto}" SPARSE_MODE=2 USE_FLASH_ATTN=0
export HYPER_OFFLOAD=0 HYPER_OFFLOAD_DEBUG_TRACE=0 HYPER_OFFLOAD_FAST_REPLAY=0
export CLEAR_GLOBAL_MEMORY_BUFFER=0 RELEASE_FSDP2_GATHER_BUFFERS=0 MEMORY_SNAPSHOT_TOP=0
exec bash "$work/run.sh" python /work/launch.py "$name" "$device" "$@"
