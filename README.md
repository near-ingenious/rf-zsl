# Zero-Shot Radio Frequency Signal Recognition via Multimodal Contrastive Learning

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

This repository contains the implementation of our paper "Zero-Shot Radio Frequency Signal Recognition via Multimodal Contrastive Learning".

## Overview

Automatic Modulation Classification (AMC) is a critical task in wireless communication systems. Traditional deep learning approaches require extensive labeled training data for each modulation type and struggle to generalize to unseen signal classes. This project proposes a novel zero-shot RF signal recognition framework based on multimodal contrastive learning, adapting the CLIP paradigm to the RF domain.

### Key Features

- **Zero-Shot Learning**: Classify modulation types never seen during training
- **Multimodal Contrastive Learning**: Align RF signals with textual descriptions
- **ResNet-18 Signal Encoder**: Efficient CNN-based signal processing
- **Transformer Text Encoder**: Semantic understanding of modulation descriptions
- **Strong Performance**: 93.1% accuracy on seen classes, 78.4% on unseen classes

## Architecture

```
┌─────────────────┐     ┌──────────────────┐
│   I/Q Signal    │────▶│  Signal Encoder  │
│   (2×1024)      │     │   (ResNet-18)    │
└─────────────────┘     └────────┬─────────┘
                                 │
                                 ▼
                    ┌────────────────────────┐
                    │   Joint Embedding      │
                    │      Space (512-dim)   │
                    └───────────┬────────────┘
                                │
        ┌───────────────────────┴───────────────────────┐
        │                                               │
        ▼                                               ▼
┌─────────────────┐                         ┌──────────────────┐
│ Text Encoder    │                         │ Similarity       │
│ (Transformer)   │                         │ Computation      │
└────────┬────────┘                         └────────┬─────────┘
         │                                           │
         │    ┌──────────────────┐                  │
         └───▶│ Text Descriptions│◀─────────────────┘
              │ (Modulation Info)│
              └──────────────────┘
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended)

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/rf-zsl-clip.git
cd rf-zsl-clip
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Dataset

This implementation uses the RadioML 2018.01A dataset. The dataset contains 24 modulation types at various SNR levels (-20 dB to 30 dB).

### Download Dataset

Download the dataset from [DeepSig](https://www.deepsig.ai/datasets) and place it in the `data/` directory.

### Dataset Structure

```
data/
└── GOLD_XYZ_OSC.0001_1024.hdf5
```

## Usage

### Training

Train the model with default settings:

```bash
python train.py \
    --data_path data/GOLD_XYZ_OSC.0001_1024.hdf5 \
    --output_dir ./outputs \
    --epochs 50 \
    --batch_size 256 \
    --learning_rate 1e-4
```

#### Training Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--data_path` | Required | Path to RadioML dataset |
| `--output_dir` | `./outputs` | Output directory |
| `--epochs` | 50 | Number of training epochs |
| `--batch_size` | 256 | Batch size |
| `--learning_rate` | 1e-4 | Learning rate |
| `--embedding_dim` | 512 | Embedding dimension |
| `--temperature` | 0.07 | Temperature for contrastive loss |

### Evaluation

Evaluate the trained model:

```bash
python evaluate.py \
    --data_path data/GOLD_XYZ_OSC.0001_1024.hdf5 \
    --checkpoint_path outputs/best_model.pth \
    --output_dir ./eval_results
```

### Inference

For inference on new signals:

```python
import torch
from model import MultimodalCLIP
from dataset import SimpleTokenizer, MODULATION_DESCRIPTIONS

# Load model
model = MultimodalCLIP(embedding_dim=512)
model.load_state_dict(torch.load('outputs/best_model.pth')['model_state_dict'])
model.eval()

# Prepare signal (shape: [batch, 2, 1024])
signal = torch.randn(1, 2, 1024)

# Prepare text descriptions
class_names = ['BPSK', 'QPSK', '8PSK', '16QAM']
tokenizer = SimpleTokenizer()
text_tokens = []
for class_name in class_names:
    description = MODULATION_DESCRIPTIONS[class_name]
    tokens, _ = tokenizer.encode(description)
    text_tokens.append(tokens)
text_tokens = torch.tensor(text_tokens)

# Encode and classify
with torch.no_grad():
    signal_features = model.encode_signal(signal)
    text_features = model.encode_text(text_tokens)
    similarity = signal_features @ text_features.T
    predicted_class = class_names[similarity.argmax(dim=1).item()]

print(f"Predicted modulation: {predicted_class}")
```

## Results

### Classification Accuracy

| Method | Seen Classes | Unseen Classes |
|--------|--------------|----------------|
| CNN Baseline | 85.2% | 12.3% |
| ResNet Baseline | 87.5% | 15.8% |
| CLIP (No Fine-tuning) | 72.1% | 28.4% |
| **Proposed** | **93.1%** | **78.4%** |

### Performance Across SNR

Our method maintains superior performance across all SNR levels, demonstrating robustness to noise.

## Project Structure

```
.
├── model.py          # Model architecture (SignalEncoder, TextEncoder, MultimodalCLIP)
├── dataset.py        # Dataset handling and preprocessing
├── train.py          # Training script
├── evaluate.py       # Evaluation script
├── utils.py          # Utility functions
├── requirements.txt  # Python dependencies
└── README.md         # This file
```

## Model Components

### Signal Encoder

The signal encoder uses a ResNet-18 backbone adapted for 1D signal processing:
- Input: I/Q samples (2×1024)
- Architecture: Conv1D → Residual Blocks → Global Average Pooling → FC
- Output: 512-dimensional embedding vector

### Text Encoder

The text encoder is a transformer-based model:
- Input: Textual descriptions of modulation types
- Architecture: Embedding → Positional Encoding → Transformer → FC
- Output: 512-dimensional embedding vector

### Contrastive Learning

The model is trained using a contrastive loss that:
- Pulls together embeddings of matching signal-text pairs
- Pushes apart embeddings of non-matching pairs
- Uses cosine similarity in the joint embedding space

## Citation

If you use this code in your research, please cite our paper:

```bibtex
@inproceedings{prity2025zeroshot,
  title={Zero-Shot Radio Frequency Signal Recognition via Multimodal Contrastive Learning},
  author={Prity, Jarin Alam and Mahdi, Akif},
  booktitle={IEEE International Conference on Communications},
  year={2025}
}
```

## Authors

- **Jarin Alam Prity** - Department of Computer Science and Engineering, Metropolitan University, Sylhet 3104, Bangladesh
  - Email: jarinprity438@gmail.com

- **Akif Mahdi** - Department of Information and Communication Engineering, Pabna University of Science and Technology, Pabna 6600, Bangladesh
  - Email: akif2100@gmail.com

## Acknowledgments

- RadioML dataset provided by [DeepSig](https://www.deepsig.ai/)
- CLIP architecture inspired by [OpenAI](https://openai.com/research/clip)

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Future Work

- [ ] Extend to few-shot learning scenarios
- [ ] Investigate attention visualization for signal interpretation
- [ ] Apply to other wireless communication tasks (signal detection, interference classification)
- [ ] Explore other backbone architectures (Vision Transformers)

## Contact

For questions or feedback, please open an issue or contact the authors directly.
