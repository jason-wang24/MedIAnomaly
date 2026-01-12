import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


def plot_mask_stats(stats_csv, out_png=None, show=False):
    df = pd.read_csv(stats_csv)
    # ensure columns
    if 'name' not in df.columns or 'label' not in df.columns or 'percent_above_threshold' not in df.columns:
        raise ValueError('CSV must contain columns: name,label,percent_above_threshold')

    df['percent'] = df['percent_above_threshold'] * 100.0
    normals = df[df['label'] == 0]['percent'].values
    abnormals = df[df['label'] == 1]['percent'].values

    if out_png is None:
        out_png = os.path.join(os.path.dirname(stats_csv), 'mask_stats_summary.png')

    plt.figure(figsize=(10, 5))

    # Boxplot
    ax1 = plt.subplot(1, 2, 1)
    ax1.boxplot([normals, abnormals], labels=['normal', 'abnormal'])
    ax1.set_ylabel('Percent of pixels flagged (%)')
    ax1.set_title('Mask coverage (boxplot)')

    # Histograms
    ax2 = plt.subplot(1, 2, 2)
    bins = np.linspace(0, max(df['percent'].max(), 1.0), 50)
    ax2.hist(normals, bins=bins, alpha=0.6, label='normal')
    ax2.hist(abnormals, bins=bins, alpha=0.6, label='abnormal')
    ax2.set_xlabel('Percent of pixels flagged (%)')
    ax2.set_ylabel('Count')
    ax2.set_title('Mask coverage (histogram)')
    ax2.legend()

    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    if show:
        plt.show()
    plt.close()

    # compute simple summary stats
    def summarize(arr):
        return {'count': len(arr), 'mean': float(np.mean(arr)) if len(arr)>0 else 0.0, 'median': float(np.median(arr)) if len(arr)>0 else 0.0, 'std': float(np.std(arr)) if len(arr)>0 else 0.0}

    summary = {'normal': summarize(normals), 'abnormal': summarize(abnormals), 'out_png': out_png}
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--stats-csv', type=str, required=True, help='Path to mask_stats.csv')
    parser.add_argument('--out', type=str, default=None, help='Output PNG path')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args()

    s = plot_mask_stats(args.stats_csv, out_png=args.out, show=args.show)
    print('Saved summary to:', s['out_png'])
    print('Normal summary:', s['normal'])
    print('Abnormal summary:', s['abnormal'])
