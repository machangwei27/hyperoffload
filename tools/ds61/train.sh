#!/usr/bin/env bash
set -euo pipefail

# The frozen run_boundary.py sets its own default. Override it before torchrun imports torch.
export PYTORCH_NPU_ALLOC_CONF="${DS61_ALLOC_CONF:?missing allocator policy}"
if [[ ${DS61_GC_INTERVAL:-0} != 0 ]]; then
    set -- "$@" --manual-gc --manual-gc-interval "$DS61_GC_INTERVAL"
fi
exec bash /work/frozen_train.sh "$@"
