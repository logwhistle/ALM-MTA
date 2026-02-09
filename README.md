# [ALM-MTA: Front-Door Causal Multi-Touch Attribution Method for Creator-Ecosystem Optimization] (ICLR 2026)

> **Open Source Repository**  
> This repository contains the official implementation and data preparation pipeline for the ICLR 2026 paper **​"ALM-MTA"​**. All code and data necessary to reproduce the results are provided here.


## Abstract

Consumption‑Drives‑Production (CDP) on social platforms aims to deliver interpretable incentive signals for creator‑ecosystem building and resource utilization improvement, which strongly relies on attributions. In large-scale and complex recommendation system, the absence of accurate labels together with unobserved confounding renders backdoor adjustments alone insufficient for reliable attribution. To address these problems, we propose Adversarial Learning Mediator based Multi‑Touch-Attribution (ALM-MTA), an extensible causal framework that leverages front-door identification with an adversarially learned mediator: a proxy trained to distillate outcome information to strengthen causal pathway from treatment to outcome and eliminate shortcut leakage. Then, we introduce contrastive learning that conditions front door marginalization on high match consumption upload pairs for ensuring positivity in large treatment spaces. To assess causality from non‑RCT logs, we also incorporate a non‑personalized bucketed protocol, estimating grouped uplift and computing AUUC over treatment clusters. Finally, we evaluate ALM-MTA performance using a real-world recommendation system with 400 million DAU (daily active users) and 30 billion samples. ALM-MTA has increased DAU with 0.04% and 0.6% of the daily active creators, with unit exposure efficiency increased by 670%. On causal utility, ALM-MTA achieves higher grouped AUUC than the SOTA in every propensity bucket, with a maximum gain of 0.070. In terms of accuracy, ALM-MTA improves upload AUC by 40% compared to SOTA. These results demonstrate that front -door deconfounding with adversarial mediator learning provides accurate, personalized and operationally efficient attribution for creator ecosystem optimization.


## Table of Contents

- [Requirements](#requirements)  
- [Installation](#installation)  
- [Reproducibility Statement](#reproducibility-statement)  
- [Data and Preprocessing](#data-and-preprocessing)  
- [Model](#model)  
- [Experiments and Results](#experiments-and-results)  
- [Ethics Statement](#ethics-statement)  
- [Citation](#citation)  
- [License](#license)  
- [Acknowledgments](#acknowledgments)  


## Requirements

- **Python**: 3.7+ (tested on 3.7.10)  
- **Deep Learning Framework**: PyTorch 1.6.0
- **Operating System**: Linux (Ubuntu 18.04.5 LTS tested)  
- **Dependencies**: All Python dependencies are listed in `requirements.txt`.


## Installation

```bash
# Clone this (anonymous) repository
git clone https://github.com/anonymous/iclr2026-project.git
cd iclr2026-project

# Create and activate virtual environment
conda create -n tf115 python=3.7 -y
conda activate tf115

# Install Python dependencies
pip install -r requirements.txt
```


## Reproducibility Statement

This repository is designed to support the reproducibility of the results reported in the paper:

1. **Code Availability**  
   - All algorithms and models described in the paper are implemented in this repository under `model.py`.
2. **Experimental Settings**  
   - All hyperparameters and training settings for each experiment are specified in YAML configuration files under `configs/`.
3. **Data Processing**  
   - Detailed data preprocessing steps are implemented in this repository under `data/`, `processed/`.


## Data and Preprocessing

The resulting directory structure is:

```text
data/
├── raw/                          # Original downloaded data (read-only)
├──── raw/data_a                  # Criteo dataset
├──── raw/data_b                  # Dataset released in ALM-MTA
├── process/                      # Preprocess data
├──── process/prepare_a.py        # Criteo dataset
├──── process/prepare_avro.py     # Dataset (AVRO) released in ALM-MTA
├──── process/prepare_parquet.py  # Dataset (PARQUET) released in ALM-MTA
└── procesed/                     # Preprocessed data used by models/model.py scripts
```

- **Datasets**:  
  - \[Dataset_A]: Criteo dataset.
  - \[Dataset_B]: Dataset released in ALM-MTA will be updated on Kaggle later.

- **Download** (example):

  ```bash
  bash scripts/download_data_a.sh
  bash scripts/download_data_b.sh
  ```

- **Preprocessing** (example):
    - Criteo dataset
  ```bash
  python data/process/prepare_a.py --input_dir "../raw/data_a" --output_dir "../processed/data_a"
  ```
    - Dataset released in ALM-MTA (AVRO type)
  ```bash
  python prepare_avro.py --input "../raw/data_b/" --output "../processed/data_b/prepared_data.npz"
  python prepare_avro.py --input "../raw/data_b/" --output "../processed/data_b/prepared_data.npz" --pattern "part_*.avro"
  ```
    - Dataset released in ALM-MTA (PARQUET type)
  ```bash
  python prepare_parquet.py --input "../raw/data_b/" --output prepared_data.npz
  ```



## Model

Test model functionality & main pipeline is:
```bash
python model_test.py \
    --data_path ./data/processed/data_a/processed_data.pkl
```
- Key arguments (may vary by implementation): `--config`: path to the YAML configuration file  

Main model pipeline is in `models/`, please refer to the corresponding `models/README.md` for details.



## Experiments and Results

### Directory Structure
```text
├── results/loss.pdf          # Training dynamics and ablation analysis.
├── results/diff.pdf          # Attribution stability analysis across random seeds.
├── results/sensitivity.pdf   # Parameter sensitivity analysis.
├── results/case.pdf          # Cases.
```

### Main Results
|           | AUC      | logloss  | avg AUUC |
|-----------|----------|----------|----------|
| LR        | 0.5102   | 0.7833   | 0.4725   |
| deepMTA   | 0.7598   | 0.4108   | 0.6277   | 
| DML       | 0.6498   | 0.5433   | 0.8421   | 
| DESCN     | 0.5492   | 0.6920   | 0.8429   | 
| causalMTA | 0.8167   | 0.2835   | 0.8493   | 
| ALM-MTA   | 0.9070   | 0.1384   | 0.8686   | 


## Ethics Statement

This project follows the ICLR Code of Ethics regarding data usage, privacy, and potential societal impact:

- **Data Licensing and Use**  
  - All datasets used in this work are obtained from publicly available sources and are used in accordance with their respective licenses and terms of use.
- **Privacy and Personal Data**  
  - To the best of our knowledge, no personally identifiable or sensitive data is included in the processed datasets used for experiments.
- **Ethical Approvals**  
  - Where human‑annotated or human‑subject data is involved, appropriate ethical approvals or terms of use from dataset providers have been followed, as discussed in the paper.
- **Potential Societal Impact**  
  - Potential downstream impacts, limitations, and failure modes of our method are discussed in the main paper (e.g., in the “Limitations” or “Societal Impact” section). Users are encouraged to consider these aspects before deploying the method in real‑world systems.

The code and models are intended for research purposes. Users are responsible for ensuring that any application complies with local regulations, ethical standards, and the licenses of third‑party datasets.


## Citation

If you find this repository useful in your research, please cite:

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


## Acknowledgments

We thank Huidong Bai for helpful discussions. Authors Yuguang Liu, Luyao Xia and Hu Liu contributed equally to this work. We also acknowledge the authors and maintainers of the open‑source libraries and datasets used in this work.