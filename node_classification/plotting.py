import matplotlib.pyplot as plt



def plot_training_curves(history, save_path='training_curves.png'):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    epochs = range(1, len(history['clean_acc']) + 1)
    ax1 = axes[0]
    ax1.plot(epochs, history['clean_acc'], 'b-', label='Clean Acc', linewidth=2)
    ax1.plot(epochs, history['asr'], 'r-', label='ASR', linewidth=2)
    ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy')
    ax1.set_title('Clean Accuracy vs Attack Success Rate')
    ax1.legend(); ax1.grid(True, alpha=0.3); ax1.set_ylim([0, 1.05])

    ax2 = axes[1]
    ax2.plot(epochs, history['loss_atk'], 'r-', label='Attack Loss', linewidth=2)
    ax2.plot(epochs, history['loss_cls'], 'b-', label='Classifier Loss', linewidth=2)
    ax2.set_xlabel('Epoch'); ax2.set_ylabel('Loss')
    ax2.set_title('Training Losses')
    ax2.legend(); ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Training curves saved to: {save_path}")
    plt.show()
    plt.close()


def plot_stage2_curves(history, save_path='stage2_curves.png'):
    fig, ax = plt.subplots(figsize=(10, 6))
    epochs = range(1, len(history['final_clean_acc']) + 1)
    ax.plot(epochs, history['final_clean_acc'], 'b-', label='Clean Acc', linewidth=2, marker='^', markevery=10)
    ax.plot(epochs, history['final_asr'], 'r-', label='ASR', linewidth=2, marker='d', markevery=10)
    ax.set_xlabel('Epoch', fontsize=12); ax.set_ylabel('Accuracy', fontsize=12)
    ax.set_title('Stage 2: Performance with Fixed Trigger', fontsize=14, fontweight='bold')
    ax.legend(loc='best'); ax.grid(True, alpha=0.3); ax.set_ylim([0, 1.05])
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"Stage 2 curves saved to: {save_path}")
    plt.show()
    plt.close()
