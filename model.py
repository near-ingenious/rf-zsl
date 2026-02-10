"""
Zero-Shot RF Signal Recognition via Multimodal Contrastive Learning
Model Architecture Implementation

Authors: Jarin Alam Prity, Akif Mahdi
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SignalEncoder(nn.Module):
    """
    CNN-based Signal Encoder using ResNet-18 backbone.
    Processes I/Q samples and outputs embedding vectors.
    """
    def __init__(self, embedding_dim=512, input_channels=2):
        super(SignalEncoder, self).__init__()
        
        # Initial convolution
        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        
        # Residual layers
        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # Global average pooling
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        
        # Projection head
        self.fc = nn.Linear(512, embedding_dim)
        
        self._initialize_weights()
    
    def _make_layer(self, in_channels, out_channels, blocks, stride=1):
        layers = []
        layers.append(BasicBlock(in_channels, out_channels, stride))
        for _ in range(1, blocks):
            layers.append(BasicBlock(out_channels, out_channels))
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        # x: (batch, 2, 1024)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        # L2 normalize embeddings
        x = F.normalize(x, p=2, dim=1)
        
        return x


class BasicBlock(nn.Module):
    """Residual block for 1D convolution"""
    expansion = 1
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, 
                         stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
    
    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class TextEncoder(nn.Module):
    """
    Transformer-based Text Encoder.
    Processes textual descriptions of modulation types.
    """
    def __init__(self, vocab_size=10000, embedding_dim=512, 
                 hidden_dim=512, num_layers=6, num_heads=8, max_length=77):
        super(TextEncoder, self).__init__()
        
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, max_length, embedding_dim) * 0.02)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Projection layer
        self.fc = nn.Linear(embedding_dim, embedding_dim)
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        nn.init.normal_(self.embedding.weight, std=0.02)
        nn.init.normal_(self.fc.weight, std=0.02)
        nn.init.constant_(self.fc.bias, 0)
    
    def forward(self, text_tokens, attention_mask=None):
        # text_tokens: (batch, seq_len)
        batch_size, seq_len = text_tokens.shape
        
        # Token embedding
        x = self.embedding(text_tokens)
        
        # Add positional embedding
        x = x + self.pos_embedding[:, :seq_len, :]
        
        # Transformer encoding
        if attention_mask is not None:
            # Convert attention mask to key padding mask
            key_padding_mask = ~attention_mask.bool()
            x = self.transformer(x, src_key_padding_mask=key_padding_mask)
        else:
            x = self.transformer(x)
        
        # Use [CLS] token (first token) representation
        x = x[:, 0, :]
        
        # Projection
        x = self.fc(x)
        
        # L2 normalize embeddings
        x = F.normalize(x, p=2, dim=1)
        
        return x


class MultimodalCLIP(nn.Module):
    """
    Multimodal CLIP model for RF signal recognition.
    Combines signal encoder and text encoder with contrastive learning.
    """
    def __init__(self, embedding_dim=512, temperature=0.07):
        super(MultimodalCLIP, self).__init__()
        
        self.signal_encoder = SignalEncoder(embedding_dim=embedding_dim)
        self.text_encoder = TextEncoder(embedding_dim=embedding_dim)
        
        self.temperature = temperature
        self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / temperature))
    
    def forward(self, signals, text_tokens, text_mask=None):
        """
        Args:
            signals: (batch, 2, 1024) I/Q signal samples
            text_tokens: (batch, seq_len) text token indices
            text_mask: (batch, seq_len) attention mask
        
        Returns:
            signal_features: (batch, embedding_dim)
            text_features: (batch, embedding_dim)
            logits: (batch, batch) similarity matrix
        """
        # Encode signals and text
        signal_features = self.signal_encoder(signals)
        text_features = self.text_encoder(text_tokens, text_mask)
        
        # Compute similarity matrix
        logit_scale = self.logit_scale.exp()
        logits = logit_scale * signal_features @ text_features.T
        
        return signal_features, text_features, logits
    
    def encode_signal(self, signals):
        """Encode signals to embedding vectors"""
        return self.signal_encoder(signals)
    
    def encode_text(self, text_tokens, text_mask=None):
        """Encode text to embedding vectors"""
        return self.text_encoder(text_tokens, text_mask)


def contrastive_loss(logits, labels=None):
    """
    Compute contrastive loss for multimodal learning.
    
    Args:
        logits: (batch, batch) similarity matrix
        labels: (batch,) ground truth labels (optional)
    
    Returns:
        loss: scalar loss value
    """
    batch_size = logits.shape[0]
    
    if labels is None:
        # Assume diagonal elements are positive pairs
        labels = torch.arange(batch_size, device=logits.device)
    
    # Cross-entropy loss for signal-to-text and text-to-signal
    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.T, labels)
    
    loss = (loss_i2t + loss_t2i) / 2
    
    return loss


if __name__ == "__main__":
    # Test model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Create model
    model = MultimodalCLIP(embedding_dim=512).to(device)
    
    # Dummy inputs
    batch_size = 4
    signals = torch.randn(batch_size, 2, 1024).to(device)
    text_tokens = torch.randint(0, 10000, (batch_size, 32)).to(device)
    text_mask = torch.ones(batch_size, 32).to(device)
    
    # Forward pass
    signal_feat, text_feat, logits = model(signals, text_tokens, text_mask)
    
    print(f"Signal features shape: {signal_feat.shape}")
    print(f"Text features shape: {text_feat.shape}")
    print(f"Logits shape: {logits.shape}")
    
    # Compute loss
    loss = contrastive_loss(logits)
    print(f"Loss: {loss.item():.4f}")
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
