# Model Open Source Release

> **Open Source Repository**  
> This repository contains the implementation of a multi-task recommendation model with contrastive learning for user content creation prediction. Due to privacy requirements of open-source data, we freeze the embedding of the sparse slot and concatenate them into a single feature.

## File Structure

```
.
├── config.py           # Configuration file with all hyperparameters
├── data_generator.py   # Data loading and mock data generation
├── train.py            # Main training script with checkpoint saving
├── test_model.py       # Test and evaluation script
└── README.md           # This file
```

## Requirements

- TensorFlow 1.15
- NumPy
- Python 3.6+

## Installation

```bash
pip install tensorflow==1.15 numpy
```

## Configuration

All hyperparameters are defined in `config.py`:

- **Learning rates**: `LR_SPARSE=0.0005`, `LR_DENSE=0.00001`
- **Loss weights**: `LOSS_WEIGHT=0.12`, `DETAIL_WEIGHT=0.16`, `ADVERSERIAL_WEIGHT=0.09`
- **Contrastive learning**: `MOCO_WEIGHT=0.002`, `MOCO_WEIGHT2=0.0001`, `MOCO_WEIGHT3=0.001`
- **Temperature parameters**: `TEMPERATURE1=50`, `TEMPERATURE2=3.2`, `TEMPERATURE3=2.4`, `TEMPERATURE4=18`
- **Other weights**: `TREAT_WEIGHT=40.0`, `USER_WEIGHT=0.5`, `LAMBDA_REG=1.0`

## Input Data Format

The model expects the following inputs (all pre-processed):

### Main Features
user_fea is user features.  
user_item_fea is a sequence feature of the interaction between users and items.  
| Input Name | Shape | Description |
|------------|-------|-------------|
| `user_fea` | (batch, 288) | Pre-concatenated user features |
| `user_item_fea` | (batch, seq_len, 192) | Pre-concatenated user-item features |

### Bucket Features
| Input Name | Shape | Description |
|------------|-------|-------------|
| `is_complete_play_list` | (batch, seq_len, 8) | Complete play bucket |
| `play_duration_bucket_list` | (batch, seq_len, 8) | Play duration bucket |
| `photo_duration_bucket_list` | (batch, seq_len, 8) | Photo duration bucket |
| `comment_stay_duration_bucket_list` | (batch, seq_len, 8) | Comment stay duration bucket |

### Dense Features (CTR)
| Input Name | Shape | Description |
|------------|-------|-------------|
| `client_timestamp_diff_list` | (batch, seq_len) | Time difference |
| `sjctr_list` | (batch, seq_len) | SJCTR feature |
| `mtcotr_list` | (batch, seq_len) | MTCOTR feature |
| `fjctr_list` | (batch, seq_len) | FJCTR feature |
| `mtctr_list` | (batch, seq_len) | MTCTR feature |
| `twhtr_list` | (batch, seq_len) | TWHTR feature |
| `mfctr_list` | (batch, seq_len) | MFCTR feature |
| `mtjtr_list` | (batch, seq_len) | MTJTR feature |

### Label Features
| Input Name | Shape | Description |
|------------|-------|-------------|
| `sjctr_label_list` | (batch, seq_len) | SJCTR label |
| `sjctr_label_delay_list` | (batch, seq_len) | SJCTR delay label |
| `sjctr_label_v8_list` | (batch, seq_len) | SJCTR v8 label |
| `mtcotr_label_list` | (batch, seq_len) | MTCOTR label |
| `mtcotr_label_delay_list` | (batch, seq_len) | MTCOTR delay label |
| `mtctr_label_list` | (batch, seq_len) | MTCTR label |
| `twhtr_label_list` | (batch, seq_len) | TWHTR label |
| `mtjtr_label_delay_list` | (batch, seq_len) | MTJTR delay label |
| `swplc_label_list` | (batch, seq_len) | SWPLC label |
| `swmusic_label_list` | (batch, seq_len) | SWMUSIC label |

### Upload Features
| Input Name | Shape | Description |
|------------|-------|-------------|
| `upload_last_photo_input` | (batch, 64) | Last uploaded photo embedding |
| `upload_last_music_input` | (batch, 16) | Last uploaded music embedding |
| `upload_last_magic_input` | (batch, 16) | Last uploaded magic embedding |
| `upload_last_photo_emb_input` | (batch, 64) | Last uploaded photo semantic embedding |

### Judge Features
| Input Name | Shape | Description |
|------------|-------|-------------|
| `photo_judge` | (batch, 1) | Photo upload indicator |
| `music_judge` | (batch, 1) | Music upload indicator |
| `magic_judge` | (batch, 1) | Magic upload indicator |

### Labels
| Input Name | Shape | Description |
|------------|-------|-------------|
| `label` | (batch, 1) | Target label |

## Usage

### Data Preparation

Prepare data from `../data/processed` files:

### Training

Train with real data:
```bash
python train.py --mode train --data "../data/processed/data_b/prepared_data.npz"
```

Train with mock data:
```bash
python train.py --mode train
```

Resume training from checkpoint:
```bash
python train.py --mode train --data "../data/processed/data_b/prepared_data.npz"
# Training automatically resumes from the latest checkpoint in ./checkpoints/
```

Start training from scratch (ignore existing checkpoints):
```bash
python train.py --mode train --data "../data/processed/data_b/prepared_data.npz" --no-resume
```

### Checkpoint Management

Checkpoints are saved to `./checkpoints/` directory by default. Configuration options in `config.py`:
- `CHECKPOINT_DIR`: Directory to save checkpoints (default: `./checkpoints`)
- `SAVE_INTERVAL`: Save checkpoint every N steps (default: 1000)
- `MAX_TO_KEEP`: Maximum number of checkpoints to keep (default: 5)
- `LOG_INTERVAL`: Print training log every N steps (default: 100)

### Testing

Test with real data:
```bash
python test_model.py --data "../data/processed/data_b/prepared_data.npz"
```

Test with mock data:
```bash
python test_model.py --mock
```

Test with a saved checkpoint:
```bash
python test_model.py --data "../data/processed/data_b/prepared_data.npz" --checkpoint ./checkpoints
```

### Evaluation

Evaluate model using saved checkpoint:
```bash
python test_model.py --evaluate --data "../data/processed/data_b/prepared_data.npz" --checkpoint ./checkpoints
```

### Prediction

```bash
python train.py --mode predict
```

## Model Architecture

The model consists of:

1. **Input Layer**: Processes pre-concatenated user and item features
2. **Feature Interaction**: Bilinear networks for cross-feature interactions
3. **MLP Towers**: Deep neural networks for prediction
4. **Multi-Task Learning**: Separate gates for different prediction tasks (t2-t5)
5. **Contrastive Learning**: MoCo-style contrastive loss for representation learning

### Loss Function

The total loss consists of:
- Binary Cross-Entropy Loss
- Auxiliary Loss (listwise regularization)
- User Bias Loss
- Contrastive Losses (t2, t3, t4, t5)
- Detail Losses (auxiliary task losses)
- Adversarial Loss
- Treatment Loss (MSE for debiasing)
- L2 Regularization

## Citation

If you use this code in your research, please cite:

```bibtex
@inproceedings{liu2026-almmta,
  title        = {ALM-MTA: Front-Door Causal Multi-Touch Attribution Method for Creator-Ecosystem Optimization},
  author       = {Liu, Yuguang and Xia, Luyao and Liu, Hu and Yan, Zhangxi and Liang, Jian and Li, Han and Gai, Kun},
  booktitle    = {International Conference on Learning Representations (ICLR)},
  year         = {2026}
}
```

## License


This project is released under the **MIT License**:

```text
MIT License

Copyright (c) 2026 Beijing Dajia Internet Information Technology Co., Ltd.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
