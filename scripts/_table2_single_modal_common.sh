#!/bin/bash

print_stage1_best_video_metric() {
  local log_path="$1"
  python - "$log_path" <<'PY'
import re
import sys

path = sys.argv[1]
lines = open(path, "r", encoding="utf-8", errors="ignore").read().splitlines()

best_step = None
for line in lines:
    m = re.search(r"Best accuracy step:\s*([0-9]+)", line)
    if m:
        best_step = int(m.group(1))

current_step = None
best_v = None
for line in lines:
    m = re.search(r"Global Steps:\s*([0-9]+)", line)
    if m:
        current_step = int(m.group(1))
        continue
    m = re.search(r"Valid v Accuracy \(pair\):\s*([0-9.]+)", line)
    if m and current_step == best_step:
        best_v = float(m.group(1))

print(f"best_video_pair_accuracy: {best_v if best_v is not None else 'N/A'}")
print(f"best_step: {best_step if best_step is not None else 'N/A'}")
PY
}

print_stage2_best_audio_metric() {
  local log_path="$1"
  python - "$log_path" <<'PY'
import re
import sys

path = sys.argv[1]
lines = open(path, "r", encoding="utf-8", errors="ignore").read().splitlines()

best_audio = None
best_step = None
for line in lines:
    m = re.search(r"Best Audio Accuracy:\s*([0-9.]+)", line)
    if m:
        best_audio = float(m.group(1))
    m = re.search(r"Best accuracy step:\s*([0-9]+)", line)
    if m:
        best_step = int(m.group(1))

print(f"best_audio_pair_accuracy: {best_audio if best_audio is not None else 'N/A'}")
print(f"best_step: {best_step if best_step is not None else 'N/A'}")
PY
}

print_av_metrics_at_best_step() {
  local log_path="$1"
  python - "$log_path" <<'PY'
import re
import sys

path = sys.argv[1]
lines = open(path, "r", encoding="utf-8", errors="ignore").read().splitlines()

best_step = None
for line in lines:
    m = re.search(r"Best accuracy step:\s*([0-9]+)", line)
    if m:
        best_step = int(m.group(1))

current_step = None
best_fused = None
best_video = None
best_audio = None
for line in lines:
    m = re.search(r"Global Steps:\s*([0-9]+)", line)
    if m:
        current_step = int(m.group(1))
        continue
    if current_step != best_step:
        continue
    m = re.search(r"Valid v\+a Accuracy \(pair\):\s*([0-9.]+)", line)
    if m:
        best_fused = float(m.group(1))
    m = re.search(r"Valid v Accuracy \(pair\):\s*([0-9.]+)", line)
    if m:
        best_video = float(m.group(1))
    m = re.search(r"Valid a Accuracy \(pair\):\s*([0-9.]+)", line)
    if m:
        best_audio = float(m.group(1))

print(f"best_fused_pair_accuracy: {best_fused if best_fused is not None else 'N/A'}")
print(f"best_video_pair_accuracy: {best_video if best_video is not None else 'N/A'}")
print(f"best_audio_pair_accuracy: {best_audio if best_audio is not None else 'N/A'}")
print(f"best_step: {best_step if best_step is not None else 'N/A'}")
PY
}

remember_checkpoint_state() {
  CKPT_TARGET="$1"
  CKPT_EXISTED_BEFORE=0
  if [ -f "${CKPT_TARGET}" ]; then
    CKPT_EXISTED_BEFORE=1
  fi
}

cleanup_checkpoint_if_requested() {
  if [ "${KEEP_CKPT:-0}" = "1" ]; then
    return 0
  fi
  if [ -n "${CKPT_TARGET:-}" ] && [ "${CKPT_EXISTED_BEFORE:-0}" = "0" ] && [ -f "${CKPT_TARGET}" ]; then
    rm -f "${CKPT_TARGET}"
    echo "checkpoint_removed: ${CKPT_TARGET}"
  fi
}
