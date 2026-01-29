"""
Visualize the distribution of all metrics (AUC, AP, PixAUC, PixAP, Dice) per image.
Generates histograms and box plots for each metric, separated by normal vs abnormal.

Usage:
    python visualize_all_metrics.py -d brats -m vae -f 0
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import torch
from options import Options
from train import get_method
from sklearn import metrics
from utils.util import compute_best_dice
from scipy import stats
import seaborn as sns


def plot_roc_pr_curves(metrics_dict, viz_dir):
    """Plot ROC and Precision-Recall curves for image-level anomaly detection."""
    scores = metrics_dict['score']
    labels = metrics_dict['label']
    
    # Compute ROC curve
    fpr, tpr, thresholds_roc = metrics.roc_curve(labels, scores)
    roc_auc = metrics.roc_auc_score(labels, scores)
    
    # Compute PR curve
    precision, recall, thresholds_pr = metrics.precision_recall_curve(labels, scores)
    pr_auc = metrics.average_precision_score(labels, scores)
    
    # Find optimal threshold (Youden's J statistic for ROC)
    j_scores = tpr - fpr
    optimal_idx = np.argmax(j_scores)
    optimal_threshold = thresholds_roc[optimal_idx]
    optimal_tpr = tpr[optimal_idx]
    optimal_fpr = fpr[optimal_idx]
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('Image-Level Anomaly Detection Performance', fontsize=14, fontweight='bold')
    
    # ROC Curve
    axes[0].plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {roc_auc:.4f})')
    axes[0].plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    axes[0].plot(optimal_fpr, optimal_tpr, 'ro', markersize=10, 
                label=f'Optimal (thr={optimal_threshold:.3f})')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].set_title('ROC Curve')
    axes[0].legend(loc='lower right')
    axes[0].grid(alpha=0.3)
    axes[0].set_xlim([-0.02, 1.02])
    axes[0].set_ylim([-0.02, 1.02])
    
    # PR Curve
    axes[1].plot(recall, precision, 'r-', linewidth=2, label=f'PR (AP = {pr_auc:.4f})')
    baseline = np.sum(labels) / len(labels)
    axes[1].plot([0, 1], [baseline, baseline], 'k--', linewidth=1, label=f'Baseline ({baseline:.3f})')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].set_title('Precision-Recall Curve')
    axes[1].legend(loc='lower left')
    axes[1].grid(alpha=0.3)
    axes[1].set_xlim([-0.02, 1.02])
    axes[1].set_ylim([-0.02, 1.02])
    
    plt.tight_layout()
    save_path = os.path.join(viz_dir, 'roc_pr_curves.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  ROC AUC: {roc_auc:.4f}, PR AUC: {pr_auc:.4f}")
    print(f"  Optimal threshold: {optimal_threshold:.4f} (TPR={optimal_tpr:.3f}, FPR={optimal_fpr:.3f})")
    print(f"  Saved: {save_path}")


def compute_per_image_metrics(test_score_maps, test_masks, test_scores, test_labels):
    """
    Compute per-image metrics.
    
    Args:
        test_score_maps: NxCxHxW - anomaly score maps
        test_masks: NxCxHxW - ground truth masks
        test_scores: N - image-level anomaly scores
        test_labels: N - ground truth labels
    
    Returns:
        dict with per-image metrics
    """
    N = test_score_maps.shape[0]
    
    per_image_pixauc = np.zeros(N)
    per_image_pixap = np.zeros(N)
    per_image_dice = np.zeros(N)
    per_image_thresh = np.zeros(N)
    per_image_fpr = np.zeros(N)  # False positive rate
    per_image_pct_above_thresh = np.zeros(N)  # % pixels above threshold
    per_image_max_score = np.zeros(N)  # Max anomaly score
    per_image_p95_score = np.zeros(N)  # 95th percentile score
    
    # Compute best threshold globally first
    best_dice_global, best_thresh_global = compute_best_dice(
        test_score_maps.numpy(), test_masks.numpy(), num_processes=1
    )
    
    # Compute per-image metrics
    for i in range(N):
        score_map = test_score_maps[i].numpy().reshape(-1)
        mask = test_masks[i].numpy().reshape(-1)
        label = test_labels[i]
        
        # Per-image pixel-level metrics (only meaningful for abnormal images)
        try:
            per_image_pixauc[i] = metrics.roc_auc_score(mask, score_map)
        except:
            per_image_pixauc[i] = np.nan
        
        try:
            per_image_pixap[i] = metrics.average_precision_score(mask, score_map)
        except:
            per_image_pixap[i] = np.nan
        
        # Per-image Dice using global best threshold
        pred_binary = (test_score_maps[i].numpy() > best_thresh_global).astype(np.uint8)
        intersection = np.sum(pred_binary * test_masks[i].numpy())
        union = np.sum(pred_binary) + np.sum(test_masks[i].numpy())
        per_image_dice[i] = 2.0 * intersection / (union + 1e-8)
        per_image_thresh[i] = best_thresh_global
        
        # False positive metrics (especially important for normal images)
        if label == 0:  # Normal image - all predictions are false positives
            # False Positive Rate: proportion of pixels flagged as anomalous
            per_image_fpr[i] = np.sum(score_map > best_thresh_global) / len(score_map)
        else:  # Abnormal image - FP are predictions outside the true mask
            true_negatives = (mask == 0)
            per_image_fpr[i] = np.sum((score_map > best_thresh_global) & true_negatives) / np.sum(true_negatives) if np.sum(true_negatives) > 0 else 0
        
        # Percentage of pixels above threshold
        per_image_pct_above_thresh[i] = 100.0 * np.sum(score_map > best_thresh_global) / len(score_map)
        
        # Max and 95th percentile anomaly scores
        per_image_max_score[i] = np.max(score_map)
        per_image_p95_score[i] = np.percentile(score_map, 95)
    
    return {
        'score': test_scores,
        'label': test_labels,
        'pixauc': per_image_pixauc,
        'pixap': per_image_pixap,
        'dice': per_image_dice,
        'thresh': per_image_thresh,
        'fpr': per_image_fpr,
        'pct_above_thresh': per_image_pct_above_thresh,
        'max_score': per_image_max_score,
        'p95_score': per_image_p95_score
    }


def plot_metric_distributions(metric_dict, metric_name, metric_data, labels, viz_dir, abnormal_only=False):
    """Plot distribution and violin plot for a single metric."""
    normal_data = metric_data[labels == 0]
    abnormal_data = metric_data[labels == 1]
    
    # Remove NaN values
    normal_data = normal_data[~np.isnan(normal_data)]
    abnormal_data = abnormal_data[~np.isnan(abnormal_data)]
    
    print(f"\n{metric_name.upper()}:")
    if not abnormal_only:
        print(f"  Normal: n={len(normal_data)}, mean={np.mean(normal_data):.4f}, std={np.std(normal_data):.4f}, median={np.median(normal_data):.4f}")
    print(f"  Abnormal: n={len(abnormal_data)}, mean={np.mean(abnormal_data):.4f}, std={np.std(abnormal_data):.4f}, median={np.median(abnormal_data):.4f}")
    
    # Create figure with histogram+KDE and violin plot
    if abnormal_only:
        # Only plot abnormal data
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'{metric_name.upper()} Distribution (Abnormal Only)', fontsize=14, fontweight='bold')
        
        # Histogram with KDE overlay
        axes[0].hist(abnormal_data, bins=20, alpha=0.6, color='red', edgecolor='black', density=True, label='Histogram')
        if len(abnormal_data) > 1:
            kde = stats.gaussian_kde(abnormal_data)
            x_range = np.linspace(abnormal_data.min(), abnormal_data.max(), 200)
            axes[0].plot(x_range, kde(x_range), 'r-', linewidth=2, label='KDE')
        axes[0].axvline(np.mean(abnormal_data), color='darkred', linestyle='--', linewidth=2, label=f'Mean: {np.mean(abnormal_data):.3f}')
        axes[0].axvline(np.median(abnormal_data), color='orange', linestyle=':', linewidth=2, label=f'Median: {np.median(abnormal_data):.3f}')
        axes[0].set_xlabel(metric_name.upper())
        axes[0].set_ylabel('Density')
        axes[0].set_title(f'Distribution (n={len(abnormal_data)})')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # Violin plot
        parts = axes[1].violinplot([abnormal_data], positions=[1], showmeans=True, showmedians=True, widths=0.7)
        for pc in parts['bodies']:
            pc.set_facecolor('lightcoral')
            pc.set_alpha(0.7)
        axes[1].scatter(np.random.normal(1, 0.04, size=len(abnormal_data)), 
                       abnormal_data, alpha=0.3, s=15, color='red')
        axes[1].set_ylabel(metric_name.upper())
        axes[1].set_xticks([1])
        axes[1].set_xticklabels(['Abnormal'])
        axes[1].set_title('Violin Plot with Data Points')
        axes[1].grid(axis='y', alpha=0.3)
        
    else:
        # Plot both normal and abnormal
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'{metric_name.upper()} Distribution', fontsize=14, fontweight='bold')
        
        # Overlaid histogram with KDE
        axes[0].hist(normal_data, bins=20, alpha=0.5, color='blue', edgecolor='black', density=True, label='Normal')
        axes[0].hist(abnormal_data, bins=20, alpha=0.5, color='red', edgecolor='black', density=True, label='Abnormal')
        
        if len(normal_data) > 1:
            kde_normal = stats.gaussian_kde(normal_data)
            x_range = np.linspace(min(normal_data.min(), abnormal_data.min()), 
                                 max(normal_data.max(), abnormal_data.max()), 200)
            axes[0].plot(x_range, kde_normal(x_range), 'b-', linewidth=2.5, label='Normal KDE')
        
        if len(abnormal_data) > 1:
            kde_abnormal = stats.gaussian_kde(abnormal_data)
            x_range = np.linspace(min(normal_data.min(), abnormal_data.min()), 
                                 max(normal_data.max(), abnormal_data.max()), 200)
            axes[0].plot(x_range, kde_abnormal(x_range), 'r-', linewidth=2.5, label='Abnormal KDE')
        
        axes[0].axvline(np.mean(normal_data), color='darkblue', linestyle='--', linewidth=1.5, alpha=0.7)
        axes[0].axvline(np.mean(abnormal_data), color='darkred', linestyle='--', linewidth=1.5, alpha=0.7)
        axes[0].set_xlabel(metric_name.upper())
        axes[0].set_ylabel('Density')
        axes[0].set_title(f'Overlaid Distributions (N={len(normal_data)}, Abn={len(abnormal_data)})')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # Violin plot
        parts = axes[1].violinplot([normal_data, abnormal_data], positions=[1, 2], 
                                   showmeans=True, showmedians=True, widths=0.7)
        colors = ['lightblue', 'lightcoral']
        for pc, color in zip(parts['bodies'], colors):
            pc.set_facecolor(color)
            pc.set_alpha(0.7)
        
        axes[1].scatter(np.random.normal(1, 0.04, size=len(normal_data)), 
                       normal_data, alpha=0.3, s=15, color='blue')
        axes[1].scatter(np.random.normal(2, 0.04, size=len(abnormal_data)), 
                       abnormal_data, alpha=0.3, s=15, color='red')
        axes[1].set_ylabel(metric_name.upper())
        axes[1].set_xticks([1, 2])
        axes[1].set_xticklabels(['Normal', 'Abnormal'])
        axes[1].set_title('Violin Plot with Data Points')
        axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(viz_dir, f'{metric_name}_distribution.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {save_path}")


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
    
    # Run evaluation to get all scores and masks
    print("Computing metrics...")
    worker.net.eval()
    worker.close_network_grad()
    
    test_score_maps, test_scores, test_labels, test_masks = [], [], [], []
    
    with torch.no_grad():
        for idx_batch, data_batch in enumerate(worker.test_loader):
            img, label, name = data_batch['img'], data_batch['label'], data_batch['name']
            img = img.to(worker.device)
            
            net_out = worker.net(img)
            anomaly_score_map = worker.criterion(img, net_out, anomaly_score=True, keepdim=True).detach().cpu()
            
            test_score_maps.append(anomaly_score_map)
            test_scores.append(torch.mean(anomaly_score_map).item())
            test_labels.append(label.item())
            
            if worker.pixel_metric:
                mask = data_batch['mask']
                test_masks.append(mask.unsqueeze(0))  # Add channel dimension
    
    test_score_maps = torch.cat(test_score_maps, dim=0)  # Nx1xHxW
    test_scores = np.array(test_scores)
    test_labels = np.array(test_labels)
    test_masks = torch.cat(test_masks, dim=0)  # Nx1xHxW
    
    # Compute per-image metrics
    metrics_dict = compute_per_image_metrics(test_score_maps, test_masks, test_scores, test_labels)
    
    # Create visualization directory
    viz_dir = os.path.join(opt.train['save_dir'], 'vis', 'metric_distributions')
    os.makedirs(viz_dir, exist_ok=True)
    
    # Set style
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['font.size'] = 11
    
    # Plot ROC and PR curves for image-level detection
    print("\nGenerating ROC and PR curves...")
    plot_roc_pr_curves(metrics_dict, viz_dir)
    
    # Plot each metric
    print("\nGenerating distribution plots...")
    plot_metric_distributions(metrics_dict, 'anomaly_score', metrics_dict['score'], 
                             metrics_dict['label'], viz_dir)
    plot_metric_distributions(metrics_dict, 'pixauc', metrics_dict['pixauc'], 
                             metrics_dict['label'], viz_dir, abnormal_only=True)
    plot_metric_distributions(metrics_dict, 'pixap', metrics_dict['pixap'], 
                             metrics_dict['label'], viz_dir, abnormal_only=True)
    plot_metric_distributions(metrics_dict, 'dice', metrics_dict['dice'], 
                             metrics_dict['label'], viz_dir, abnormal_only=True)
    
    # False positive metrics (especially important for normal images)
    plot_metric_distributions(metrics_dict, 'fpr', metrics_dict['fpr'], 
                             metrics_dict['label'], viz_dir)
    plot_metric_distributions(metrics_dict, 'pct_above_thresh', metrics_dict['pct_above_thresh'], 
                             metrics_dict['label'], viz_dir)
    plot_metric_distributions(metrics_dict, 'max_score', metrics_dict['max_score'], 
                             metrics_dict['label'], viz_dir)
    plot_metric_distributions(metrics_dict, 'p95_score', metrics_dict['p95_score'], 
                             metrics_dict['label'], viz_dir)
    
    # Create a summary figure with all metrics together (without threshold)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('All Metrics Distribution Summary', fontsize=16, fontweight='bold')
    
    metrics_to_plot = [
        ('score', 'Anomaly Score'),
        ('pixauc', 'PixAUC'),
        ('pixap', 'PixAP'),
        ('dice', 'Dice'),
    ]
    
    positions = [(0, 0), (0, 1), (1, 0), (1, 1)]
    
    for (metric_key, metric_label), pos in zip(metrics_to_plot, positions):
        ax = axes[pos]
        data = metrics_dict[metric_key]
        normal = data[metrics_dict['label'] == 0]
        abnormal = data[metrics_dict['label'] == 1]
        
        # Remove NaN
        normal = normal[~np.isnan(normal)]
        abnormal = abnormal[~np.isnan(abnormal)]
        
        bp = ax.boxplot([normal, abnormal], tick_labels=['Normal', 'Abnormal'], patch_artist=True)
        for patch, color in zip(bp['boxes'], ['lightblue', 'lightcoral']):
            patch.set_facecolor(color)
        
        jitter_strength = 0.04
        ax.scatter(np.random.normal(1, jitter_strength, size=len(normal)), 
                   normal, alpha=0.3, s=15, color='blue')
        ax.scatter(np.random.normal(2, jitter_strength, size=len(abnormal)), 
                   abnormal, alpha=0.3, s=15, color='red')
        
        ax.set_ylabel(metric_label)
        ax.set_title(metric_label)
        ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    save_path = os.path.join(viz_dir, 'all_metrics_summary.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"  Saved: {save_path}")
    plt.close()
    
    print(f"\nAll visualizations saved to: {viz_dir}")


if __name__ == "__main__":
    main()
