"""
Zero-Shot RF Signal Recognition via Multimodal Contrastive Learning
Dataset Handling and Preprocessing

Authors: Jarin Alam Prity, Akif Mahdi
"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
from typing import List, Dict, Tuple
import random


# Text descriptions for modulation types
MODULATION_DESCRIPTIONS = {
    'BPSK': 'Binary Phase Shift Keying modulation with two phase states',
    'QPSK': 'Quadrature Phase Shift Keying modulation with four phase states',
    '8PSK': '8-ary Phase Shift Keying modulation with eight phase states',
    '16PSK': '16-ary Phase Shift Keying modulation with sixteen phase states',
    '32PSK': '32-ary Phase Shift Keying modulation with thirty-two phase states',
    '16QAM': '16-ary Quadrature Amplitude Modulation with sixteen constellation points',
    '32QAM': '32-ary Quadrature Amplitude Modulation with thirty-two constellation points',
    '64QAM': '64-ary Quadrature Amplitude Modulation with sixty-four constellation points',
    '128QAM': '128-ary Quadrature Amplitude Modulation with one hundred twenty-eight constellation points',
    '256QAM': '256-ary Quadrature Amplitude Modulation with two hundred fifty-six constellation points',
    'OQPSK': 'Offset Quadrature Phase Shift Keying modulation with offset quadrature components',
    '8APSK': '8-ary Amplitude Phase Shift Keying modulation with eight constellation points',
    '16APSK': '16-ary Amplitude Phase Shift Keying modulation with sixteen constellation points',
    '32APSK': '32-ary Amplitude Phase Shift Keying modulation with thirty-two constellation points',
    '64APSK': '64-ary Amplitude Phase Shift Keying modulation with sixty-four constellation points',
    '4ASK': '4-ary Amplitude Shift Keying modulation with four amplitude levels',
    '8ASK': '8-ary Amplitude Shift Keying modulation with eight amplitude levels',
    '16ASK': '16-ary Amplitude Shift Keying modulation with sixteen amplitude levels',
    'FM': 'Frequency Modulation with continuous frequency variation',
    'GMSK': 'Gaussian Minimum Shift Keying modulation with Gaussian pulse shaping',
    'OFDM': 'Orthogonal Frequency Division Multiplexing with multiple subcarriers',
    'AM-DSB': 'Amplitude Modulation Double Sideband with carrier transmission',
    'AM-SSB': 'Amplitude Modulation Single Sideband with suppressed carrier',
    'WBFM': 'Wideband Frequency Modulation for broadcast applications'
}


class SimpleTokenizer:
    """Simple character-level tokenizer for text descriptions"""
    
    def __init__(self, max_length=77):
        self.max_length = max_length
        self.vocab = {'<PAD>': 0, '<UNK>': 1, '<SOS>': 2, '<EOS>': 3}
        self.idx_to_token = {0: '<PAD>', 1: '<UNK>', 2: '<SOS>', 3: '<EOS>'}
        
        # Add characters to vocabulary
        chars = 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 -,.'
        for i, char in enumerate(chars, start=4):
            self.vocab[char] = i
            self.idx_to_token[i] = char
        
        self.vocab_size = len(self.vocab)
    
    def encode(self, text: str) -> Tuple[List[int], List[int]]:
        """
        Encode text to token indices and attention mask.
        
        Returns:
            tokens: List of token indices
            mask: List of attention mask values (1 for real tokens, 0 for padding)
        """
        tokens = [self.vocab['<SOS>']]
        for char in text[:self.max_length-2]:
            tokens.append(self.vocab.get(char, self.vocab['<UNK>']))
        tokens.append(self.vocab['<EOS>'])
        
        # Create attention mask
        mask = [1] * len(tokens)
        
        # Pad to max_length
        while len(tokens) < self.max_length:
            tokens.append(self.vocab['<PAD>'])
            mask.append(0)
        
        return tokens, mask
    
    def decode(self, tokens: List[int]) -> str:
        """Decode token indices to text"""
        chars = []
        for token in tokens:
            if token == self.vocab['<EOS>']:
                break
            if token > self.vocab['<SOS>']:
                chars.append(self.idx_to_token.get(token, '<UNK>'))
        return ''.join(chars)


class RFSignalDataset(Dataset):
    """
    Dataset for RF signal classification.
    Supports both supervised and zero-shot learning scenarios.
    """
    
    def __init__(self, data_path: str, modulation_classes: List[str] = None,
                 snr_range: Tuple[float, float] = None, 
                 transform=None, max_samples_per_class: int = None):
        """
        Args:
            data_path: Path to HDF5 dataset file
            modulation_classes: List of modulation classes to include (None = all)
            snr_range: Tuple of (min_snr, max_snr) to filter samples
            transform: Optional transform to apply to signals
            max_samples_per_class: Maximum samples per class (for balancing)
        """
        self.data_path = data_path
        self.modulation_classes = modulation_classes
        self.snr_range = snr_range
        self.transform = transform
        self.max_samples_per_class = max_samples_per_class
        
        self.tokenizer = SimpleTokenizer()
        
        # Load data
        self.signals, self.labels, self.snrs = self._load_data()
        
        # Create label to index mapping
        self.unique_labels = sorted(list(set(self.labels)))
        self.label_to_idx = {label: idx for idx, label in enumerate(self.unique_labels)}
        
        print(f"Loaded {len(self.signals)} samples from {len(self.unique_labels)} classes")
    
    def _load_data(self) -> Tuple[np.ndarray, List[str], np.ndarray]:
        """Load data from HDF5 file"""
        signals = []
        labels = []
        snrs = []
        
        with h5py.File(self.data_path, 'r') as f:
            # RadioML dataset structure
            # 'X': signals (N, 2, 1024)
            # 'Y': one-hot encoded labels (N, num_classes)
            # 'Z': SNR values (N,)
            # 'modulations': list of modulation names
            
            X = f['X'][:]
            Y = f['Y'][:]
            Z = f['Z'][:]
            modulations = [m.decode('utf-8') if isinstance(m, bytes) else m 
                          for m in f['modulations'][:]]
            
            # Convert one-hot to class indices
            class_indices = np.argmax(Y, axis=1)
            
            # Filter by modulation classes
            for i in range(len(X)):
                mod_label = modulations[class_indices[i]]
                snr = Z[i]
                
                # Filter by modulation class
                if self.modulation_classes is not None:
                    if mod_label not in self.modulation_classes:
                        continue
                
                # Filter by SNR
                if self.snr_range is not None:
                    if not (self.snr_range[0] <= snr <= self.snr_range[1]):
                        continue
                
                signals.append(X[i])
                labels.append(mod_label)
                snrs.append(snr)
        
        # Balance dataset if needed
        if self.max_samples_per_class is not None:
            signals, labels, snrs = self._balance_dataset(
                signals, labels, snrs, self.max_samples_per_class
            )
        
        return np.array(signals), labels, np.array(snrs)
    
    def _balance_dataset(self, signals, labels, snrs, max_samples):
        """Balance dataset by limiting samples per class"""
        from collections import defaultdict
        
        class_samples = defaultdict(list)
        for i, label in enumerate(labels):
            class_samples[label].append(i)
        
        selected_indices = []
        for label, indices in class_samples.items():
            selected = random.sample(indices, min(len(indices), max_samples))
            selected_indices.extend(selected)
        
        signals = [signals[i] for i in selected_indices]
        labels = [labels[i] for i in selected_indices]
        snrs = [snrs[i] for i in selected_indices]
        
        return signals, labels, snrs
    
    def __len__(self):
        return len(self.signals)
    
    def __getitem__(self, idx):
        signal = self.signals[idx]
        label = self.labels[idx]
        snr = self.snrs[idx]
        
        # Apply transform if provided
        if self.transform:
            signal = self.transform(signal)
        
        # Convert to tensor
        signal = torch.from_numpy(signal).float()
        
        # Get text description
        text_description = MODULATION_DESCRIPTIONS.get(label, f'{label} modulation')
        text_tokens, text_mask = self.tokenizer.encode(text_description)
        
        return {
            'signal': signal,
            'label': self.label_to_idx[label],
            'label_name': label,
            'snr': snr,
            'text_tokens': torch.tensor(text_tokens, dtype=torch.long),
            'text_mask': torch.tensor(text_mask, dtype=torch.float),
            'text_description': text_description
        }


class ZeroShotDataset(Dataset):
    """
    Dataset for zero-shot evaluation.
    Contains only unseen classes.
    """
    
    def __init__(self, base_dataset: RFSignalDataset, unseen_classes: List[str]):
        """
        Args:
            base_dataset: Base RF signal dataset
            unseen_classes: List of unseen class names
        """
        self.tokenizer = base_dataset.tokenizer
        
        # Filter samples for unseen classes
        self.samples = []
        for i in range(len(base_dataset)):
            sample = base_dataset[i]
            if sample['label_name'] in unseen_classes:
                self.samples.append(sample)
        
        # Create label mapping for unseen classes
        self.unseen_classes = sorted(unseen_classes)
        self.label_to_idx = {label: idx for idx, label in enumerate(self.unseen_classes)}
        
        print(f"Zero-shot dataset: {len(self.samples)} samples from {len(unseen_classes)} unseen classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        return self.samples[idx]


def create_dataloaders(data_path: str, 
                       seen_classes: List[str],
                       unseen_classes: List[str],
                       batch_size: int = 256,
                       num_workers: int = 4) -> Dict[str, DataLoader]:
    """
    Create dataloaders for training and evaluation.
    
    Args:
        data_path: Path to dataset file
        seen_classes: List of seen class names
        unseen_classes: List of unseen class names
        batch_size: Batch size
        num_workers: Number of data loading workers
    
    Returns:
        Dictionary containing train, val, seen_test, and unseen_test dataloaders
    """
    # Training dataset (seen classes only)
    train_dataset = RFSignalDataset(
        data_path=data_path,
        modulation_classes=seen_classes,
        snr_range=(0, 30),
        max_samples_per_class=5000
    )
    
    # Validation dataset (seen classes)
    val_dataset = RFSignalDataset(
        data_path=data_path,
        modulation_classes=seen_classes,
        snr_range=(0, 30),
        max_samples_per_class=1000
    )
    
    # Test dataset (seen classes)
    seen_test_dataset = RFSignalDataset(
        data_path=data_path,
        modulation_classes=seen_classes,
        snr_range=(-20, 30),
        max_samples_per_class=1000
    )
    
    # Test dataset (unseen classes)
    base_unseen_dataset = RFSignalDataset(
        data_path=data_path,
        modulation_classes=unseen_classes,
        snr_range=(-20, 30)
    )
    unseen_test_dataset = ZeroShotDataset(base_unseen_dataset, unseen_classes)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    seen_test_loader = DataLoader(
        seen_test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    unseen_test_loader = DataLoader(
        unseen_test_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    return {
        'train': train_loader,
        'val': val_loader,
        'seen_test': seen_test_loader,
        'unseen_test': unseen_test_loader
    }


if __name__ == "__main__":
    # Test dataset
    print("Testing RF Signal Dataset...")
    
    # Define seen and unseen classes
    seen_classes = ['BPSK', 'QPSK', '8PSK', '16QAM', '64QAM', 'OFDM', 'FM', 'GMSK']
    unseen_classes = ['32QAM', '128QAM', 'OQPSK', '8APSK', '16APSK', '4ASK', 'AM-DSB', 'WBFM']
    
    # Create dummy data for testing
    print(f"Seen classes: {seen_classes}")
    print(f"Unseen classes: {unseen_classes}")
    
    # Test tokenizer
    tokenizer = SimpleTokenizer()
    text = "Binary Phase Shift Keying modulation"
    tokens, mask = tokenizer.encode(text)
    decoded = tokenizer.decode(tokens)
    print(f"\nTokenizer test:")
    print(f"Original: {text}")
    print(f"Tokens: {tokens[:20]}...")
    print(f"Mask: {mask[:20]}...")
    print(f"Decoded: {decoded}")
    print(f"Vocab size: {tokenizer.vocab_size}")
