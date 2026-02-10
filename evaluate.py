"""
Zero-Shot RF Signal Recognition via Multimodal Contrastive Learning
Evaluation Script

Authors: Jarin Alam Prity, Akif Mahdi
"""

import torch
import numpy as np
import argparse
import json
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from sklearn.metrics import confusion_matrix, classification_report
import os

from model import MultimodalCLIP
from dataset import create_dataloaders, SimpleTokenizer, MODULATION_DESCRIPTIONS
from utils import load_checkpoint, set_seed


def evaluate_model(model, dataloader, class_names, device):
    """
    Comprehensive model evaluation.
    
    Returns:
        results: Dictionary containing accuracy, predictions, and labels
    """
    model.eval()
    
    # Pre-compute text embeddings for all classes
    tokenizer = SimpleTokenizer()
    
    text_tokens_list = []
    text_masks_list = []
    
    for class_name in class_names:
        description = MODULATION_DESCRIPTIONS.get(class_name, f'{class_name} modulation')
        tokens, mask = tokenizer.encode(description)
        text_tokens_list.append(tokens)
        text_masks_list.append(mask)
    
    text_tokens = torch.tensor(text_tokens_list, dtype=torch.long).to(device)
    text_masks = torch.tensor(text_masks_list, dtype=torch.float).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(text_tokens, text_masks)
    
    # Collect predictions and labels
    all_predictions = []
    all_labels = []
    all_snrs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            signals = batch['signal'].to(device)
            labels = batch['label'].to(device)
            snrs = batch['snr']
            
            # Encode signals
            signal_features = model.encode_signal(signals)
            
            # Compute similarity with all class text embeddings
            similarity = signal_features @ text_features.T
            
            # Predict class with highest similarity
            predictions = similarity.argmax(dim=1)
            
            all_predictions.extend(predictions.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_snrs.extend(snrs.numpy())
    
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    all_snrs = np.array(all_snrs)
    
    # Compute accuracy
    accuracy = 100.0 * (all_predictions == all_labels).sum() / len(all_labels)
    
    # Compute confusion matrix
    cm = confusion_matrix(all_labels, all_predictions)
    
    return {
        'accuracy': accuracy,
        'predictions': all_predictions,
        'labels': all_labels,
        'snrs': all_snrs,
        'confusion_matrix': cm,
        'class_names': class_names
    }


def evaluate_by_snr(model, dataloader, class_names, device):
    """Evaluate model performance across different SNR levels"""
    model.eval()
    
    # Pre-compute text embeddings
    tokenizer = SimpleTokenizer()
    text_tokens_list = []
    text_masks_list = []
    
    for class_name in class_names:
        description = MODULATION_DESCRIPTIONS.get(class_name, f'{class_name} modulation')
        tokens, mask = tokenizer.encode(description)
        text_tokens_list.append(tokens)
        text_masks_list.append(mask)
    
    text_tokens = torch.tensor(text_tokens_list, dtype=torch.long).to(device)
    text_masks = torch.tensor(text_masks_list, dtype=torch.float).to(device)
    
    with torch.no_grad():
        text_features = model.encode_text(text_tokens, text_masks)
    
    # Collect predictions by SNR
    snr_results = {}
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating by SNR"):
            signals = batch['signal'].to(device)
            labels = batch['label'].to(device)
            snrs = batch['snr'].numpy()
            
            signal_features = model.encode_signal(signals)
            similarity = signal_features @ text_features.T
            predictions = similarity.argmax(dim=1)
            
            # Group by SNR
            for i in range(len(snrs)):
                snr = int(snrs[i])
                if snr not in snr_results:
                    snr_results[snr] = {'correct': 0, 'total': 0}
                
                snr_results[snr]['total'] += 1
                if predictions[i] == labels[i]:
                    snr_results[snr]['correct'] += 1
    
    # Compute accuracy per SNR
    snr_accuracies = {}
    for snr in sorted(snr_results.keys()):
        acc = 100.0 * snr_results[snr]['correct'] / snr_results[snr]['total']
        snr_accuracies[snr] = acc
    
    return snr_accuracies


def plot_confusion_matrix(cm, class_names, output_path):
    """Plot and save confusion matrix"""
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Confusion matrix saved to {output_path}")


def plot_snr_performance(snr_accuracies, output_path):
    """Plot accuracy vs SNR"""
    snrs = sorted(snr_accuracies.keys())
    accuracies = [snr_accuracies[snr] for snr in snrs]
    
    plt.figure(figsize=(10, 6))
    plt.plot(snrs, accuracies, 'o-', linewidth=2, markersize=8)
    plt.xlabel('SNR (dB)')
    plt.ylabel('Accuracy (%)')
    plt.title('Classification Accuracy vs. SNR')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"SNR performance plot saved to {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Evaluate Zero-Shot RF Signal Recognition Model')
    
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to RadioML dataset file')
    parser.add_argument('--checkpoint_path', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--output_dir', type=str, default='./eval_results',
                        help='Output directory for results')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Define classes
    seen_classes = ['BPSK', 'QPSK', '8PSK', '16QAM', '64QAM', 'OFDM', 'FM', 'GMSK',
                    '16PSK', '256QAM', '8ASK', '16ASK', 'AM-SSB', '32PSK']
    unseen_classes = ['32QAM', '128QAM', 'OQPSK', '8APSK', '16APSK', '4ASK', 'AM-DSB', 'WBFM']
    
    # Create dataloaders
    print("\nLoading datasets...")
    dataloaders = create_dataloaders(
        data_path=args.data_path,
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Load model
    print("\nLoading model...")
    model = MultimodalCLIP(embedding_dim=512).to(device)
    load_checkpoint(model, args.checkpoint_path)
    print(f"Loaded checkpoint from {args.checkpoint_path}")
    
    # Evaluate on seen classes
    print("\n" + "="*50)
    print("Evaluating on SEEN classes")
    print("="*50)
    seen_results = evaluate_model(model, dataloaders['seen_test'], seen_classes, device)
    print(f"\nSeen Class Accuracy: {seen_results['accuracy']:.2f}%")
    
    # Evaluate on unseen classes
    print("\n" + "="*50)
    print("Evaluating on UNSEEN classes")
    print("="*50)
    unseen_results = evaluate_model(model, dataloaders['unseen_test'], unseen_classes, device)
    print(f"\nUnseen Class Accuracy: {unseen_results['accuracy']:.2f}%")
    
    # Evaluate by SNR
    print("\n" + "="*50)
    print("Evaluating performance across SNR levels")
    print("="*50)
    seen_snr_acc = evaluate_by_snr(model, dataloaders['seen_test'], seen_classes, device)
    unseen_snr_acc = evaluate_by_snr(model, dataloaders['unseen_test'], unseen_classes, device)
    
    # Plot confusion matrices
    plot_confusion_matrix(
        seen_results['confusion_matrix'],
        seen_classes,
        os.path.join(args.output_dir, 'confusion_matrix_seen.png')
    )
    
    plot_confusion_matrix(
        unseen_results['confusion_matrix'],
        unseen_classes,
        os.path.join(args.output_dir, 'confusion_matrix_unseen.png')
    )
    
    # Plot SNR performance
    plot_snr_performance(
        seen_snr_acc,
        os.path.join(args.output_dir, 'snr_performance_seen.png')
    )
    
    plot_snr_performance(
        unseen_snr_acc,
        os.path.join(args.output_dir, 'snr_performance_unseen.png')
    )
    
    # Save results
    results = {
        'seen_accuracy': seen_results['accuracy'],
        'unseen_accuracy': unseen_results['accuracy'],
        'seen_snr_accuracies': seen_snr_acc,
        'unseen_snr_accuracies': unseen_snr_acc
    }
    
    with open(os.path.join(args.output_dir, 'evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print("\n" + "="*50)
    print("Evaluation Summary")
    print("="*50)
    print(f"Seen Classes Accuracy: {seen_results['accuracy']:.2f}%")
    print(f"Unseen Classes Accuracy: {unseen_results['accuracy']:.2f}%")
    print(f"\nResults saved to {args.output_dir}")


if __name__ == "__main__":
    main()
