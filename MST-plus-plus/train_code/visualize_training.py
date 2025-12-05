"""
Visualize training metrics from CSV file
"""
import pandas as pd
import matplotlib.pyplot as plt
import sys
import os

def visualize_training_metrics(csv_path):
    """
    Create visualizations of training metrics
    """
    # Read CSV
    df = pd.read_csv(csv_path)
    
    print(f"Loaded {len(df)} training epochs from {csv_path}")
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Metrics Over Time', fontsize=16, fontweight='bold')
    
    # Plot 1: Training Loss
    ax1 = axes[0, 0]
    ax1.plot(df['epoch'], df['train_loss'], 'b-', linewidth=2, label='Training Loss')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Training Loss (Hybrid)', fontsize=12)
    ax1.set_title('Training Loss', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot 2: Validation MRAE
    ax2 = axes[0, 1]
    ax2.plot(df['epoch'], df['val_mrae'], 'r-', linewidth=2, label='Validation MRAE')
    # Mark best MRAE
    best_idx = df['val_mrae'].idxmin()
    best_mrae = df.loc[best_idx, 'val_mrae']
    best_epoch = df.loc[best_idx, 'epoch']
    ax2.plot(best_epoch, best_mrae, 'g*', markersize=15, label=f'Best: {best_mrae:.4f} @ epoch {best_epoch}')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Validation MRAE', fontsize=12)
    ax2.set_title('Validation MRAE (Mean Relative Absolute Error)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Plot 3: Validation RMSE and PSNR
    ax3 = axes[1, 0]
    ax3_twin = ax3.twinx()
    
    line1 = ax3.plot(df['epoch'], df['val_rmse'], 'b-', linewidth=2, label='RMSE')
    line2 = ax3_twin.plot(df['epoch'], df['val_psnr'], 'g-', linewidth=2, label='PSNR')
    
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('RMSE', fontsize=12, color='b')
    ax3_twin.set_ylabel('PSNR (dB)', fontsize=12, color='g')
    ax3.set_title('Validation RMSE and PSNR', fontsize=14, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='y', labelcolor='b')
    ax3_twin.tick_params(axis='y', labelcolor='g')
    
    # Combine legends
    lines = line1 + line2
    labels = [l.get_label() for l in lines]
    ax3.legend(lines, labels, loc='best')
    
    # Plot 4: Learning Rate
    ax4 = axes[1, 1]
    ax4.plot(df['epoch'], df['learning_rate'], 'purple', linewidth=2, label='Learning Rate')
    ax4.set_xlabel('Epoch', fontsize=12)
    ax4.set_ylabel('Learning Rate', fontsize=12)
    ax4.set_title('Learning Rate Schedule (Cosine Annealing)', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    ax4.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
    
    plt.tight_layout()
    
    # Save figure
    output_dir = os.path.dirname(csv_path)
    output_path = os.path.join(output_dir, 'training_metrics_plot.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to: {output_path}")
    
    # Print summary statistics
    print("\n" + "="*70)
    print("TRAINING SUMMARY")
    print("="*70)
    print(f"Total Epochs: {len(df)}")
    print(f"Best Validation MRAE: {best_mrae:.6f} at epoch {best_epoch}")
    print(f"Best Validation RMSE: {df['val_rmse'].min():.6f} at epoch {df['val_rmse'].idxmin() + 1}")
    print(f"Best Validation PSNR: {df['val_psnr'].max():.6f} dB at epoch {df['val_psnr'].idxmax() + 1}")
    print(f"Final Training Loss: {df['train_loss'].iloc[-1]:.6f}")
    print(f"Final Learning Rate: {df['learning_rate'].iloc[-1]:.9f}")
    print("="*70)
    
    # Show plot
    plt.show()
    
    return df


if __name__ == '__main__':
    if len(sys.argv) > 1:
        csv_path = sys.argv[1]
    else:
        # Default path
        csv_path = "C:/Users/artem.chsherbakov/rgb_reconstruction/MST-plus-plus/train_code/exp/mst_plus_plus_apples_hsi/2025_11_19_18_53_05/training_metrics.csv"
    
    if not os.path.exists(csv_path):
        print(f"Error: File not found: {csv_path}")
        print(f"Usage: python visualize_training.py <path_to_training_metrics.csv>")
        sys.exit(1)
    
    df = visualize_training_metrics(csv_path)

