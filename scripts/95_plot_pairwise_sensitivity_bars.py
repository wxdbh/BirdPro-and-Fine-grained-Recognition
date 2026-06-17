#!/usr/bin/env python
# coding=utf-8

import argparse
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


CHARTS = [
    {
        'title': r'(a) Audio-Proto Weights',
        'xlabel': r'Proto loss $\lambda_p$',
        'series_label': r'$\lambda_a$',
        'xlabels': ['0.00', '0.05', '0.15', '0.30'],
        'series': ['0.3', '0.6', '0.9', '1.2', '1.5'],
        'values': np.array([
            [85.32, 85.53, 85.53, 84.89, 84.68],
            [85.32, 85.75, 85.75, 84.68, 84.68],
            [85.96, 85.96, 85.96, 84.68, 84.68],
            [85.75, 85.96, 85.96, 84.68, 84.68],
        ]),
    },
    {
        'title': r'(b) Audio-Decouple Weights',
        'xlabel': r'Decouple loss $\lambda_d$',
        'series_label': r'$\lambda_a$',
        'xlabels': ['0.00', '0.01', '0.05', '0.10'],
        'series': ['0.3', '0.6', '0.9', '1.2', '1.5'],
        'values': np.array([
            [85.75, 85.96, 86.17, 85.53, 84.47],
            [85.96, 85.96, 85.96, 85.75, 84.47],
            [85.96, 85.96, 85.96, 84.68, 84.68],
            [85.75, 85.96, 85.96, 84.89, 84.25],
        ]),
    },
    {
        'title': r'(c) Proto-Decouple Weights',
        'xlabel': r'Decouple loss $\lambda_d$',
        'series_label': r'$\lambda_p$',
        'xlabels': ['0.00', '0.01', '0.05', '0.10'],
        'series': ['0.00', '0.05', '0.15', '0.30'],
        'values': np.array([
            [85.11, 85.11, 85.53, 85.75],
            [85.11, 85.11, 85.75, 85.75],
            [84.89, 84.68, 84.68, 84.68],
            [84.89, 84.89, 84.89, 84.89],
        ]),
    },
]


def parse_args():
    parser = argparse.ArgumentParser(
        description='Plot pairwise sensitivity tables as grouped bar charts.'
    )
    parser.add_argument(
        '--output_dir',
        type=str,
        default='output/paper_visualization_frame_audio32/sensitivity',
        help='Directory for generated figures.',
    )
    parser.add_argument(
        '--layout',
        choices=['1x3', '3x1', 'both'],
        default='both',
        help='Figure layout to generate.',
    )
    parser.add_argument(
        '--formats',
        nargs='+',
        default=['png', 'pdf'],
        choices=['png', 'pdf', 'jpg'],
        help='Output file formats.',
    )
    parser.add_argument('--dpi', type=int, default=300)
    parser.add_argument('--ymin', type=float, default=84.0)
    parser.add_argument('--ymax', type=float, default=86.5)
    parser.add_argument(
        '--annotate_best',
        action='store_true',
        help='Annotate the maximum value in each subplot.',
    )
    return parser.parse_args()


def setup_style():
    plt.rcParams.update({
        'font.family': 'DejaVu Sans',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'legend.fontsize': 8.5,
        'mathtext.fontset': 'dejavusans',
    })


def draw_grouped_bar(ax, chart, ymin, ymax, show_ylabel=True, annotate_best=False):
    colors = ['#3b6fb6', '#62a85f', '#f2a541', '#d95f59', '#7b5db8']
    values = chart['values']
    num_groups, num_series = values.shape
    x = np.arange(num_groups)
    total_width = 0.76
    bar_width = total_width / num_series
    offsets = (np.arange(num_series) - (num_series - 1) / 2) * bar_width

    for idx, label in enumerate(chart['series']):
        ax.bar(
            x + offsets[idx],
            values[:, idx],
            width=bar_width * 0.92,
            label=label,
            color=colors[idx % len(colors)],
            edgecolor='white',
            linewidth=0.45,
        )

    if annotate_best:
        best_positions = np.argwhere(values == values.max())
        for row, col in best_positions:
            ax.text(
                x[row] + offsets[col],
                values[row, col] + 0.035,
                f'{values[row, col]:.2f}',
                ha='center',
                va='bottom',
                fontsize=7.5,
                rotation=90,
            )

    ax.set_title(chart['title'], pad=8)
    ax.set_xlabel(chart['xlabel'], labelpad=4)
    if show_ylabel:
        ax.set_ylabel('Accuracy (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(chart['xlabels'])
    ax.set_ylim(ymin, ymax)
    ax.set_yticks(np.arange(ymin, ymax + 1e-6, 0.5))
    ax.grid(axis='y', linestyle='--', linewidth=0.55, alpha=0.45)
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(
        title=chart['series_label'],
        title_fontsize=9,
        ncol=num_series,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.01),
        frameon=False,
        handlelength=1.0,
        columnspacing=0.7,
    )


def save_figure(fig, output_dir, stem, formats, dpi):
    output_dir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        path = output_dir / f'{stem}.{ext}'
        kwargs = {'bbox_inches': 'tight'}
        if ext in {'png', 'jpg'}:
            kwargs['dpi'] = dpi
        if ext == 'jpg':
            kwargs['pil_kwargs'] = {'quality': 92, 'optimize': True}
        fig.savefig(path, **kwargs)
        print(path)


def plot_1x3(args, output_dir):
    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9), constrained_layout=True)
    for idx, (ax, chart) in enumerate(zip(axes, CHARTS)):
        draw_grouped_bar(
            ax,
            chart,
            ymin=args.ymin,
            ymax=args.ymax,
            show_ylabel=(idx == 0),
            annotate_best=args.annotate_best,
        )
    save_figure(fig, output_dir, 'pairwise_sensitivity_bar_charts_1x3', args.formats, args.dpi)
    plt.close(fig)


def plot_3x1(args, output_dir):
    fig, axes = plt.subplots(3, 1, figsize=(6.9, 9.2), constrained_layout=True)
    for ax, chart in zip(axes, CHARTS):
        draw_grouped_bar(
            ax,
            chart,
            ymin=args.ymin,
            ymax=args.ymax,
            show_ylabel=True,
            annotate_best=args.annotate_best,
        )
    save_figure(fig, output_dir, 'pairwise_sensitivity_bar_charts_3x1', args.formats, args.dpi)
    plt.close(fig)


def main():
    args = parse_args()
    setup_style()
    output_dir = Path(args.output_dir)

    if args.layout in {'1x3', 'both'}:
        plot_1x3(args, output_dir)
    if args.layout in {'3x1', 'both'}:
        plot_3x1(args, output_dir)


if __name__ == '__main__':
    main()
