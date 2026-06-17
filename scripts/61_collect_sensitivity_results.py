#!/usr/bin/env python
import glob
import os
import re
from typing import Dict, Optional, Tuple


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
OUTPUT_ROOT = os.path.join(ROOT, 'output')


def parse_header_value(lines, key: str) -> str:
    prefix = key + ':'
    for line in lines:
        idx = line.find(prefix)
        if idx >= 0:
            return line[idx + len(prefix):].strip()
    return ''


def parse_best_fused_row(lines) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    current = None
    best_value = None
    best_row = None
    for line in lines:
        match = re.search(
            r'Validation Summary \| v\+a\(pair\)=([0-9.]+) \| v\(pair\)=([0-9.]+) \| a\(pair\)=([0-9.]+)',
            line,
        )
        if match:
            current = tuple(float(match.group(i)) for i in range(1, 4))
            continue
        match = re.search(r'Best Fused Accuracy so far:\s*([0-9.]+)', line)
        if match and current is not None:
            value = float(match.group(1))
            if best_value is None or value > best_value + 1e-12:
                best_value = value
                best_row = current
    if best_row is not None:
        return best_row
    return None, None, None


def read_result(path: str) -> Optional[Dict[str, str]]:
    with open(path, encoding='utf-8', errors='ignore') as handle:
        lines = handle.readlines()
    group = parse_header_value(lines, 'sensitivity_group')
    variant = parse_header_value(lines, 'sensitivity_variant')
    if not group or not variant:
        exp = os.path.basename(os.path.dirname(path))
        match = re.match(r'stage3_sensitivity_([^_]+(?:_[^_]+)*)_([^_]+)_([^_]+)_audio32', exp)
        if not match:
            return None
        group = match.group(1)
        variant = match.group(2)
    fused, vision, audio = parse_best_fused_row(lines)
    if fused is None:
        return None
    return {
        'group': group,
        'variant': variant,
        'vision': f'{vision:.4f}',
        'audio': f'{audio:.4f}',
        'fused': f'{fused:.4f}',
        'log': path,
    }


def main():
    paths = sorted(glob.glob(os.path.join(OUTPUT_ROOT, 'stage3_sensitivity_*', '*_log.log')))
    rows = [row for path in paths if (row := read_result(path)) is not None]
    if not rows:
        print('No completed sensitivity logs found.')
        return

    order = {
        'loss_audio': 0,
        'loss_proto': 1,
        'loss_decouple': 2,
        'visual_frames': 3,
        'audio_clips': 4,
        'vce_queries': 5,
        'audio_vce_queries': 6,
        'modules': 7,
    }
    rows.sort(key=lambda r: (order.get(r['group'], 99), r['variant']))

    print('| Group | Variant | V | A | V+A |')
    print('|---|---:|---:|---:|---:|')
    for row in rows:
        print(f"| {row['group']} | {row['variant']} | {row['vision']} | {row['audio']} | {row['fused']} |")


if __name__ == '__main__':
    main()
