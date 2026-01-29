"""
Visualize the distribution of anomaly scores from test results.
Generates histograms and box plots comparing normal vs abnormal images.

Usage:
    python visualize_scores.py -d brats -m vae -f 0
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from options import Options
from train import get_method
import argparse


def main():
    opt = Options(isTrain=False)
    opt.parse()
    
    # Get the worker and model
    worker = get_method(opt)
    worker.set_gpu_device()
    worker.set_seed()
    worker.set_network_loss()
    worker.set_logging(test=True)
    worker.load_checkpoint()
    worker.set_dataloader(test=True)
    
    # Run evaluation to get scores
    print("Computing anomaly scores...")
    worker.net.eval()
    worker.close_network_grad()
    
    test_scores, test_labels = [], []
    with torch.no_grad():
        for idx_batch, data_batch in enumerate(worker.test_loader):
            img, label = data_batch['img'], data_batch['label']
            img = img.to(worker.device)
            
            net_out = worker.net(img)
            anomaly_score_map = worker.criterion(img, net_out, anomaly_score=True, keepdim=True).detach().cpu()
            
            # Average score across all pixels
            avg_score = torch.mean(anomaly_score_map).item()
            test_scores.append(avg_score)
            test_labels.append(label.item())
    
    test_scores = np.array(test_scores)
    test_labels = np.array(test_labels)
    
    # Separate normal and abnormal scores
    normal_scores = test_scores[test_labels == 0]
    abnormal_scores = test_scores[test_labels == 1]
    
    print(f"\nNormal images: {len(normal_scores)}")
    print(f"  Mean: {np.mean(normal_scores):.6f}, Std: {np.std(normal_scores):.6f}")
    print(f"Abnormal images: {len(abnormal_scores)}")
    print(f"  Mean: {np.mean(abnormal_scores):.6f}, Std: {np.std(abnormal_scores):.6f}")
    
    # Create figure directory
    viz_dir = os.path.join(opt.train['save_dir'], 'vis', 'score_distributions')
    os.makedirs(viz_dir, exist_ok=True)
    
    # Set style
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['font.size'] = 11
    
    # ===== HISTOGRAMS =====
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    
    # Normal only
    axes[0].hist(normal_scores, bins=20, alpha=0.7, color='blue', edgecolor='black')
    axes[0].set_xlabel('Anomaly Score')
    axes[0].set_ylabel('Frequency')
    axes[0].set_title(f'Normal Images (n={len(normal_scores)})')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Abnormal only
    axes[1].hist(abnormal_scores, bins=20, alpha=0.7, color='red', edgecolor='black')
    axes[1].set_xlabel('Anomaly Score')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title(f'Abnormal Images (n={len(abnormal_scores)})')
    axes[1].grid(axis='y', alpha=0.3)
    
    # Combined
    axes[2].hist(normal_scores, bins=20, alpha=0.6, label='Normal', color='blue', edgecolor='black')
    axes[2].hist(abnormal_scores, bins=20, alpha=0.6, label='Abnormal', color='red', edgecolor='black')
    axes[2].set_xlabel('Anomaly Score')
    axes[2].set_ylabel('Frequency')
    axes[2].set_title('Combined Distribution')
    axes[2].legend()
    axes[2].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    hist_path = os.path.join(viz_dir, 'histograms.png')
    plt.savefig(hist_path, dpi=150, bbox_inches='tight')
    print(f"Saved histogram: {hist_path}")
    plt.close()
    
    # ===== BOX PLOTS =====
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Side-by-side box plot
    data_separate = [normal_scores, abnormal_scores]
    bp1 = axes[0].boxplot(data_separate, labels=['Normal', 'Abnormal'], patch_artist=True)
    for patch, color in zip(bp1['boxes'], ['lightblue', 'lightcoral']):
        patch.set_facecolor(color)
    axes[0].set_ylabel('Anomaly Score')
    axes[0].set_title('Box Plot: Separated')
    axes[0].grid(axis='y', alpha=0.3)
    
    # Combined box plot (alternative view)
    ax = axes[1]
    pos = [1, 2]
    bp2 = ax.boxplot([normal_scores, abnormal_scores], positions=pos, labels=['Normal', 'Abnormal'], 
                       patch_artist=True, widths=0.6)
    for patch, color in zip(bp2['boxes'], ['lightblue', 'lightcoral']):
        patch.set_facecolor(color)
    
    # Overlay individual points with jitter
    jitter_strength = 0.04
    ax.scatter(np.random.normal(1, jitter_strength, size=len(normal_scores)), 
               normal_scores, alpha=0.4, s=20, color='blue', label='Normal')
    ax.scatter(np.random.normal(2, jitter_strength, size=len(abnormal_scores)), 
               abnormal_scores, alpha=0.4, s=20, color='red', label='Abnormal')
    
    ax.set_ylabel('Anomaly Score')
    ax.set_title('Box Plot with Data Points')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    box_path = os.path.join(viz_dir, 'boxplots.png')
    plt.savefig(box_path, dpi=150, bbox_inches='tight')
    print(f"Saved box plot: {box_path}")
    plt.close()
    
    # ===== VIOLIN PLOT =====
    fig, ax = plt.subplots(figsize=(8, 6))
    
    parts = ax.violinplot([normal_scores, abnormal_scores], positions=[1, 2], 
                          showmeans=True, showmedians=True)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(['Normal', 'Abnormal'])
    ax.set_ylabel('Anomaly Score')
    ax.set_title('Violin Plot: Score Distribution')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    violin_path = os.path.join(viz_dir, 'violins.png')
    plt.savefig(violin_path, dpi=150, bbox_inches='tight')
    print(f"Saved violin plot: {violin_path}")
    plt.close()
    
    # ===== CUMULATIVE DISTRIBUTION =====
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Sort scores
    normal_sorted = np.sort(normal_scores)
    abnormal_sorted = np.sort(abnormal_scores)
    
    # Cumulative proportion
    normal_cumsum = np.arange(1, len(normal_sorted) + 1) / len(normal_sorted)
    abnormal_cumsum = np.arange(1, len(abnormal_sorted) + 1) / len(abnormal_sorted)
    
    ax.plot(normal_sorted, normal_cumsum, marker='o', linestyle='-', 
            label='Normal', color='blue', alpha=0.7, markersize=4)
    ax.plot(abnormal_sorted, abnormal_cumsum, marker='s', linestyle='-', 
            label='Abnormal', color='red', alpha=0.7, markersize=4)
    
    ax.set_xlabel('Anomaly Score')
    ax.set_ylabel('Cumulative Proportion')
    ax.set_title('Cumulative Distribution')
    ax.legend()
    ax.grid(alpha=0.3)
    
    plt.tight_layout()
    cdf_path = os.path.join(viz_dir, 'cumulative_distribution.png')
    plt.savefig(cdf_path, dpi=150, bbox_inches='tight')
    print(f"Saved CDF plot: {cdf_path}")
    plt.close()
    
    print(f"\nAll visualizations saved to: {viz_dir}")


if __name__ == "__main__":
    main()
