"""
Zero-Shot RF Signal Recognition via Multimodal Contrastive Learning
Training Script

Authors: Jarin Alam Prity, Akif Mahdi
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import argparse
import json
from tqdm import tqdm
from typing import Dict

from model import MultimodalCLIP, contrastive_loss
from dataset import create_dataloaders
from utils import set_seed, save_checkpoint, load_checkpoint, compute_accuracy


def train_epoch(model, dataloader, optimizer, device, epoch):
    """Train for one epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        signals = batch['signal'].to(device)
        text_tokens = batch['text_tokens'].to(device)
        text_mask = batch['text_mask'].to(device)
        
        # Forward pass
        signal_features, text_features, logits = model(signals, text_tokens, text_mask)
        
        # Compute loss
        loss = contrastive_loss(logits)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
        
        pbar.set_postfix({'loss': loss.item()})
    
    avg_loss = total_loss / num_batches
    return avg_loss


def validate(model, dataloader, device):
    """Validate the model"""
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validating"):
            signals = batch['signal'].to(device)
            text_tokens = batch['text_tokens'].to(device)
            text_mask = batch['text_mask'].to(device)
            
            # Forward pass
            signal_features, text_features, logits = model(signals, text_tokens, text_mask)
            
            # Compute loss
            loss = contrastive_loss(logits)
            
            total_loss += loss.item()
            num_batches += 1
    
    avg_loss = total_loss / num_batches
    return avg_loss


def evaluate_zero_shot(model, dataloader, class_names, device):
    """
    Evaluate zero-shot classification performance.
    
    Args:
        model: MultimodalCLIP model
        dataloader: DataLoader for evaluation
        class_names: List of class names
        device: Device to run on
    
    Returns:
        accuracy: Classification accuracy
    """
    model.eval()
    
    # Pre-compute text embeddings for all classes
    from dataset import SimpleTokenizer, MODULATION_DESCRIPTIONS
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
    
    # Evaluate
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            signals = batch['signal'].to(device)
            labels = batch['label'].to(device)
            
            # Encode signals
            signal_features = model.encode_signal(signals)
            
            # Compute similarity with all class text embeddings
            similarity = signal_features @ text_features.T
            
            # Predict class with highest similarity
            predictions = similarity.argmax(dim=1)
            
            correct += (predictions == labels).sum().item()
            total += signals.size(0)
    
    accuracy = 100.0 * correct / total
    return accuracy


def train(args):
    """Main training function"""
    
    # Set random seed
    set_seed(args.seed)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Tensorboard writer
    writer = SummaryWriter(os.path.join(args.output_dir, 'logs'))
    
    # Define seen and unseen classes
    seen_classes = ['BPSK', 'QPSK', '8PSK', '16QAM', '64QAM', 'OFDM', 'FM', 'GMSK',
                    '16PSK', '256QAM', '8ASK', '16ASK', 'AM-SSB', '32PSK']
    unseen_classes = ['32QAM', '128QAM', 'OQPSK', '8APSK', '16APSK', '4ASK', 'AM-DSB', 'WBFM']
    
    print(f"Seen classes ({len(seen_classes)}): {seen_classes}")
    print(f"Unseen classes ({len(unseen_classes)}): {unseen_classes}")
    
    # Create dataloaders
    print("\nLoading datasets...")
    dataloaders = create_dataloaders(
        data_path=args.data_path,
        seen_classes=seen_classes,
        unseen_classes=unseen_classes,
        batch_size=args.batch_size,
        num_workers=args.num_workers
    )
    
    # Create model
    print("\nCreating model...")
    model = MultimodalCLIP(
        embedding_dim=args.embedding_dim,
        temperature=args.temperature
    ).to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Optimizer
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
        eta_min=args.learning_rate / 100
    )
    
    # Training loop
    best_val_loss = float('inf')
    best_seen_acc = 0.0
    best_unseen_acc = 0.0
    
    print("\nStarting training...")
    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss = train_epoch(model, dataloaders['train'], optimizer, device, epoch)
        
        # Validate
        val_loss = validate(model, dataloaders['val'], device)
        
        # Update learning rate
        scheduler.step()
        
        # Log to tensorboard
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)
        
        print(f"Epoch {epoch}/{args.epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(
                model, optimizer, epoch,
                os.path.join(args.output_dir, 'best_model.pth')
            )
            print(f"  Saved best model (val_loss: {val_loss:.4f})")
        
        # Evaluate every N epochs
        if epoch % args.eval_every == 0:
            print("\n  Evaluating...")
            seen_acc = evaluate_zero_shot(model, dataloaders['seen_test'], seen_classes, device)
            unseen_acc = evaluate_zero_shot(model, dataloaders['unseen_test'], unseen_classes, device)
            
            writer.add_scalar('Accuracy/seen', seen_acc, epoch)
            writer.add_scalar('Accuracy/unseen', unseen_acc, epoch)
            
            print(f"  Seen class accuracy: {seen_acc:.2f}%")
            print(f"  Unseen class accuracy: {unseen_acc:.2f}%")
            
            if seen_acc > best_seen_acc:
                best_seen_acc = seen_acc
            if unseen_acc > best_unseen_acc:
                best_unseen_acc = unseen_acc
    
    # Final evaluation
    print("\n" + "="*50)
    print("Final Evaluation")
    print("="*50)
    
    # Load best model
    load_checkpoint(model, os.path.join(args.output_dir, 'best_model.pth'))
    
    seen_acc = evaluate_zero_shot(model, dataloaders['seen_test'], seen_classes, device)
    unseen_acc = evaluate_zero_shot(model, dataloaders['unseen_test'], unseen_classes, device)
    
    print(f"Best Seen class accuracy: {seen_acc:.2f}%")
    print(f"Best Unseen class accuracy: {unseen_acc:.2f}%")
    
    # Save results
    results = {
        'seen_accuracy': seen_acc,
        'unseen_accuracy': unseen_acc,
        'best_seen_accuracy': best_seen_acc,
        'best_unseen_accuracy': best_unseen_acc,
        'best_val_loss': best_val_loss,
        'args': vars(args)
    }
    
    with open(os.path.join(args.output_dir, 'results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    writer.close()
    print(f"\nTraining complete! Results saved to {args.output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Train Zero-Shot RF Signal Recognition Model')
    
    # Data arguments
    parser.add_argument('--data_path', type=str, required=True,
                        help='Path to RadioML dataset file')
    parser.add_argument('--output_dir', type=str, default='./outputs',
                        help='Output directory for checkpoints and logs')
    
    # Model arguments
    parser.add_argument('--embedding_dim', type=int, default=512,
                        help='Dimension of embedding space')
    parser.add_argument('--temperature', type=float, default=0.07,
                        help='Temperature parameter for contrastive loss')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=256,
                        help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--eval_every', type=int, default=5,
                        help='Evaluate every N epochs')
    
    # Other arguments
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loading workers')
    
    args = parser.parse_args()
    
    train(args)


if __name__ == "__main__":
    main()
