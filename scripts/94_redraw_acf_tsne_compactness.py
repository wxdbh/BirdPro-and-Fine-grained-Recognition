#!/usr/bin/env python
# coding=utf-8

import argparse
import json
import os

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')
os.environ.setdefault('XDG_CACHE_HOME', '/tmp')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def parse_args():
    parser = argparse.ArgumentParser(description='Redraw ACF t-SNE figures from saved feature npz files.')
    parser.add_argument('--tsne_dir', type=str, default='output/paper_visualization_frame_audio32/tsne')
    parser.add_argument('--pca_dim', type=int, default=50)
    parser.add_argument('--perplexity', type=int, default=30)
    parser.add_argument('--random_state', type=int, default=42)
    parser.add_argument('--point_size', type=float, default=10.0)
    return parser.parse_args()


def load_pair(tsne_dir, modality):
    raw = np.load(os.path.join(tsne_dir, f'raw_{modality}_tsne.npz'))
    acf = np.load(os.path.join(tsne_dir, f'acf_{modality}_tsne.npz'))
    raw_labels = raw['labels'].astype(np.int64)
    acf_labels = acf['labels'].astype(np.int64)
    if raw['feats'].shape[0] != acf['feats'].shape[0] or not np.array_equal(raw_labels, acf_labels):
        raise ValueError(f'raw/acf {modality} samples are not aligned.')
    return raw['feats'].astype(np.float32), acf['feats'].astype(np.float32), raw_labels


def reduce_joint_tsne(raw_feats, acf_feats, pca_dim, perplexity, random_state):
    features = np.concatenate([raw_feats, acf_feats], axis=0)
    scaled = StandardScaler().fit_transform(features)
    n_components = min(max(2, pca_dim), scaled.shape[1], scaled.shape[0] - 1)
    if n_components < scaled.shape[1]:
        scaled = PCA(n_components=n_components, random_state=random_state).fit_transform(scaled)
    safe_perplexity = min(max(2, perplexity), max(2, (scaled.shape[0] - 1) // 3), scaled.shape[0] - 1)
    xy = TSNE(
        n_components=2,
        perplexity=safe_perplexity,
        learning_rate='auto',
        init='pca',
        random_state=random_state,
        max_iter=1200,
        verbose=0,
    ).fit_transform(scaled)
    return xy[: raw_feats.shape[0]], xy[raw_feats.shape[0] :]


def compactness(feats, labels):
    scaled = StandardScaler().fit_transform(feats)
    centers = []
    radii = []
    class_radii = {}
    class_sizes = {}
    for cls_id in sorted(set(labels.tolist())):
        mask = labels == cls_id
        if int(mask.sum()) < 2:
            continue
        cls_feats = scaled[mask]
        center = cls_feats.mean(axis=0)
        dist = np.linalg.norm(cls_feats - center, axis=1)
        centers.append(center)
        radii.extend(dist.tolist())
        class_radii[int(cls_id)] = float(dist.mean())
        class_sizes[int(cls_id)] = int(mask.sum())
    centers = np.stack(centers, axis=0)
    inter = []
    for i in range(centers.shape[0]):
        for j in range(i + 1, centers.shape[0]):
            inter.append(float(np.linalg.norm(centers[i] - centers[j])))
    mean_intra = float(np.mean(radii))
    mean_inter = float(np.mean(inter))
    return {
        'num_classes': len(class_radii),
        'mean_class_size': float(np.mean(list(class_sizes.values()))),
        'mean_intra_class_distance': mean_intra,
        'mean_inter_class_center_distance': mean_inter,
        'intra_inter_ratio': mean_intra / mean_inter,
        'class_radii': class_radii,
    }


def plot_joint_panel(ax, xy, labels, title, point_size):
    cmap = plt.get_cmap('gist_ncar', max(1, int(labels.max()) + 1))
    for cls_id in sorted(set(labels.tolist())):
        mask = labels == cls_id
        ax.scatter(
            xy[mask, 0],
            xy[mask, 1],
            s=point_size,
            alpha=0.82,
            linewidths=0,
            color=cmap(cls_id),
        )
    ax.set_title(title, fontsize=14)
    ax.set_xlabel('Joint t-SNE 1')
    ax.set_ylabel('Joint t-SNE 2')
    ax.grid(alpha=0.16, linewidth=0.5)


def plot_joint_tsne(tsne_dir, results):
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 12.0), constrained_layout=True)
    layout = [
        ('video', 'Raw Video', 0, 0, 'raw_xy'),
        ('video', 'ACF Video', 0, 1, 'acf_xy'),
        ('audio', 'Raw Audio', 1, 0, 'raw_xy'),
        ('audio', 'ACF Audio', 1, 1, 'acf_xy'),
    ]
    for modality, title, row, col, xy_key in layout:
        ratio = results[modality][title.split()[0].lower()]['intra_inter_ratio']
        plot_joint_panel(
            axes[row, col],
            results[modality][xy_key],
            results[modality]['labels'],
            f'{title} (ratio={ratio:.3f})',
            results['point_size'],
        )
    fig.savefig(os.path.join(tsne_dir, 'acf_joint_tsne_all.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(tsne_dir, 'acf_joint_tsne_all.pdf'), bbox_inches='tight')
    plt.close(fig)


def plot_radius_distribution(tsne_dir, metrics):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    colors = {'raw': '#4E79A7', 'acf': '#F28E2B'}
    for ax, modality in zip(axes, ['video', 'audio']):
        raw = metrics[modality]['raw']['class_radii']
        acf = metrics[modality]['acf']['class_radii']
        common = sorted(set(raw) & set(acf))
        raw_vals = np.asarray([raw[k] for k in common], dtype=np.float32)
        acf_vals = np.asarray([acf[k] for k in common], dtype=np.float32)
        improved = int(np.sum(acf_vals < raw_vals))
        delta = float(acf_vals.mean() - raw_vals.mean())
        rel_delta = 100.0 * delta / max(1e-8, float(raw_vals.mean()))
        title_color = '#2E7D32' if delta < 0 else '#8C4A10'

        parts = ax.violinplot([raw_vals, acf_vals], positions=[1, 2], widths=0.62, showmeans=False, showextrema=False)
        for body, color in zip(parts['bodies'], [colors['raw'], colors['acf']]):
            body.set_facecolor(color)
            body.set_alpha(0.24)
            body.set_edgecolor(color)
            body.set_linewidth(1.2)

        box = ax.boxplot(
            [raw_vals, acf_vals],
            positions=[1, 2],
            widths=0.22,
            patch_artist=True,
            showfliers=False,
            medianprops={'color': '#111111', 'linewidth': 1.4},
            boxprops={'facecolor': 'white', 'edgecolor': '#333333', 'linewidth': 1.1},
            whiskerprops={'color': '#555555', 'linewidth': 0.9},
            capprops={'color': '#555555', 'linewidth': 0.9},
        )
        for patch in box['boxes']:
            patch.set_alpha(0.82)

        rng = np.random.default_rng(123)
        for xpos, vals, color in [(1.0, raw_vals, colors['raw']), (2.0, acf_vals, colors['acf'])]:
            jitter = rng.normal(0.0, 0.025, size=vals.shape[0])
            ax.scatter(np.full_like(vals, xpos) + jitter, vals, s=10, color=color, alpha=0.38, linewidths=0)

        raw_mean = float(raw_vals.mean())
        acf_mean = float(acf_vals.mean())
        ax.plot([1, 2], [raw_mean, acf_mean], color=title_color, linewidth=2.2, marker='o', markersize=4.8, zorder=5)
        ax.text(
            1.5,
            max(raw_mean, acf_mean) + 0.04 * (float(max(raw_vals.max(), acf_vals.max())) - float(min(raw_vals.min(), acf_vals.min()))),
            f'{raw_mean:.2f} -> {acf_mean:.2f} ({rel_delta:+.1f}%)',
            ha='center',
            va='bottom',
            fontsize=10,
            color=title_color,
        )

        ax.set_xticks([1, 2])
        ax.set_xticklabels(['Raw', 'ACF'])
        ax.set_ylabel('Class-wise intra-class radius')
        ax.set_title(f'{modality.title()} compactness', fontsize=12, pad=10)
        ax.text(
            0.98,
            0.96,
            f'{improved}/{len(common)} classes improved',
            transform=ax.transAxes,
            ha='right',
            va='top',
            fontsize=9,
            color='#555555',
        )
        ax.grid(axis='y', alpha=0.14, linewidth=0.5)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
    fig.savefig(os.path.join(tsne_dir, 'acf_compactness_radius_distribution.png'), dpi=300, bbox_inches='tight')
    fig.savefig(os.path.join(tsne_dir, 'acf_compactness_radius_distribution.pdf'), bbox_inches='tight')
    plt.close(fig)


def main():
    args = parse_args()
    tsne_dir = args.tsne_dir
    results = {'point_size': args.point_size}
    metrics = {}

    for modality in ['video', 'audio']:
        raw_feats, acf_feats, labels = load_pair(tsne_dir, modality)
        raw_xy, acf_xy = reduce_joint_tsne(raw_feats, acf_feats, args.pca_dim, args.perplexity, args.random_state)
        raw_metrics = compactness(raw_feats, labels)
        acf_metrics = compactness(acf_feats, labels)
        results[modality] = {
            'raw_xy': raw_xy,
            'acf_xy': acf_xy,
            'labels': labels,
            'raw': raw_metrics,
            'acf': acf_metrics,
        }
        metrics[modality] = {'raw': raw_metrics, 'acf': acf_metrics}
        np.savez_compressed(
            os.path.join(tsne_dir, f'{modality}_raw_acf_joint_tsne.npz'),
            raw_xy=raw_xy,
            acf_xy=acf_xy,
            labels=labels,
        )

    plot_joint_tsne(tsne_dir, results)
    plot_radius_distribution(tsne_dir, metrics)

    metrics_out = {}
    for modality in ['video', 'audio']:
        metrics_out[modality] = {}
        for stage in ['raw', 'acf']:
            row = dict(metrics[modality][stage])
            row.pop('class_radii')
            metrics_out[modality][stage] = row
    with open(os.path.join(tsne_dir, 'acf_redraw_metrics.json'), 'w', encoding='utf-8') as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
