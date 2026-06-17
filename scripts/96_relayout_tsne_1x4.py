#!/usr/bin/env python
# coding=utf-8

import argparse
from pathlib import Path

from PIL import Image, ImageChops


def parse_args():
    parser = argparse.ArgumentParser(
        description='Convert a 2x2 t-SNE figure image into a 1x4 horizontal layout.'
    )
    parser.add_argument(
        '--input',
        type=str,
        default='output/paper_visualization_frame_audio32/tsne/acf_joint_tsne_all.png',
        help='Input 2x2 t-SNE figure.',
    )
    parser.add_argument(
        '--output',
        type=str,
        default='',
        help='Output 1x4 figure. Defaults to <input_stem>_1x4.png beside input.',
    )
    parser.add_argument(
        '--gap',
        type=int,
        default=24,
        help='Horizontal gap in pixels between panels.',
    )
    parser.add_argument(
        '--outer_margin',
        type=int,
        default=24,
        help='White margin around the final figure.',
    )
    parser.add_argument(
        '--trim',
        type=int,
        default=8,
        help='Trim near-white outer border from each panel before composing.',
    )
    parser.add_argument(
        '--resize_height',
        type=int,
        default=0,
        help='Resize each panel to this height before composing. 0 keeps original cropped height.',
    )
    parser.add_argument(
        '--jpg',
        action='store_true',
        help='Also save a compressed JPG copy for LaTeX/Overleaf.',
    )
    return parser.parse_args()


def trim_white_border(image, pad=8, threshold=248):
    """Trim near-white border while preserving a small padding."""
    rgb = image.convert('RGB')
    bg = Image.new('RGB', rgb.size, (255, 255, 255))
    diff = ImageChops.difference(rgb, bg).convert('L')
    mask = diff.point(lambda p: 255 if p > (255 - threshold) else 0)
    bbox = mask.getbbox()
    if bbox is None:
        return image
    left, top, right, bottom = bbox
    left = max(0, left - pad)
    top = max(0, top - pad)
    right = min(image.width, right + pad)
    bottom = min(image.height, bottom + pad)
    return image.crop((left, top, right, bottom))


def split_2x2(image):
    w, h = image.size
    mid_x = w // 2
    mid_y = h // 2
    # Order matches reading order: top-left, top-right, bottom-left, bottom-right.
    boxes = [
        (0, 0, mid_x, mid_y),
        (mid_x, 0, w, mid_y),
        (0, mid_y, mid_x, h),
        (mid_x, mid_y, w, h),
    ]
    return [image.crop(box) for box in boxes]


def resize_to_height(image, height):
    if height <= 0 or image.height == height:
        return image
    width = round(image.width * height / image.height)
    return image.resize((width, height), Image.Resampling.LANCZOS)


def compose_1x4(panels, gap, outer_margin):
    max_h = max(panel.height for panel in panels)
    total_w = sum(panel.width for panel in panels) + gap * (len(panels) - 1) + outer_margin * 2
    total_h = max_h + outer_margin * 2
    canvas = Image.new('RGB', (total_w, total_h), (255, 255, 255))
    x = outer_margin
    for panel in panels:
        y = outer_margin + (max_h - panel.height) // 2
        canvas.paste(panel.convert('RGB'), (x, y))
        x += panel.width + gap
    return canvas


def main():
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output) if args.output else input_path.with_name(f'{input_path.stem}_1x4.png')

    image = Image.open(input_path).convert('RGBA')
    panels = split_2x2(image)
    if args.trim > 0:
        panels = [trim_white_border(panel, pad=args.trim) for panel in panels]
    if args.resize_height > 0:
        panels = [resize_to_height(panel, args.resize_height) for panel in panels]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    composed = compose_1x4(panels, gap=args.gap, outer_margin=args.outer_margin)
    composed.save(output_path)
    print(output_path)

    if args.jpg:
        jpg_path = output_path.with_suffix('.jpg')
        composed.save(jpg_path, quality=92, optimize=True)
        print(jpg_path)


if __name__ == '__main__':
    main()
