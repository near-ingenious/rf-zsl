"""
Zero-Shot RF Signal Recognition via Multimodal Contrastive Learning
Utility Functions

Authors: Jarin Alam Prity, Akif Mahdi
"""

import torch
import numpy as np
import random
import os


def set_seed(seed=42):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_checkpoint(model, optimizer, epoch, filepath):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
    }
    torch.save(checkpoint, filepath)


def load_checkpoint(model, filepath, optimizer=None):
    """Load model checkpoint"""
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint.get('epoch', 0)


def compute_accuracy(predictions, labels):
    """Compute classification accuracy"""
    correct = (predictions == labels).sum().item()
    total = labels.size(0)
    accuracy = 100.0 * correct / total
    return accuracy


def compute_top_k_accuracy(logits, labels, k=5):
    """Compute top-k classification accuracy"""
    _, top_k_preds = logits.topk(k, dim=1)
    correct = top_k_preds.eq(labels.view(-1, 1).expand_as(top_k_preds))
    correct_k = correct.any(dim=1).sum().item()
    accuracy = 100.0 * correct_k / labels.size(0)
    return accuracy


def count_parameters(model):
    """Count total and trainable parameters"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


class AverageMeter:
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def adjust_learning_rate(optimizer, epoch, initial_lr, schedule='cosine', total_epochs=100):
    """Adjust learning rate according to schedule"""
    if schedule == 'cosine':
        lr = initial_lr * 0.5 * (1 + np.cos(np.pi * epoch / total_epochs))
    elif schedule == 'step':
        lr = initial_lr * (0.1 ** (epoch // 30))
    elif schedule == 'exponential':
        lr = initial_lr * (0.95 ** epoch)
    else:
        lr = initial_lr
    
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr
    
    return lr


def get_lr(optimizer):
    """Get current learning rate"""
    for param_group in optimizer.param_groups:
        return param_group['lr']


def accuracy(output, target, topk=(1,)):
    """Computes the accuracy over the k top predictions"""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res
