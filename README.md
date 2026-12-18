# Alignment & Preference Optimization for LLMs

An end-to-end engineering project exploring **Reward Modeling, Proximal Policy Optimization (PPO), and Direct Preference Optimization (DPO)** for aligning pretrained Large Language Models with human preferences.

The project focuses on implementing, evaluating, and optimizing preference-alignment techniques using a pretrained GPT-2 model and the Hugging Face ecosystem.

## Overview

Large Language Models can generate fluent responses but may not consistently produce responses that align with human preferences.

This project explores preference-based alignment techniques that improve how a pretrained language model learns from preferred and rejected responses.

The implementation covers three major approaches:

- **Reward Modeling:** Learning a scalar reward function from human preference comparisons.
- **Proximal Policy Optimization (PPO):** Optimizing a language model policy using reward feedback and KL regularization.
- **Direct Preference Optimization (DPO):** Directly optimizing the policy using chosen and rejected response pairs without requiring a separately trained reward model during DPO training.

The project emphasizes both algorithmic understanding and practical ML engineering.

## Technical Architecture

```text
                  Preference Dataset
                         |
                         v
                  Data Processing
                         |
             +-----------+-----------+
             |                       |
             v                       v
       Reward Modeling          DPO Training
             |                       |
             v                       v
       Reward Model             DPO Trainer
             |                       |
             v                       v
       Reference Model          Policy Model
             |
             v
        PPO Training
             |
             v
       Policy Optimization
             |
             v
       Model Evaluation
```

## Implemented Components

### 1. Data Engineering

- Dataset loading and validation.
- Preference record processing.
- Chosen/rejected response handling.
- Custom data collators.
- Input validation and error handling.

### 2. Reward Modeling

- Pretrained transformer backbone.
- Scalar reward prediction head.
- Reward model training pipeline.
- Reward evaluation utilities.

### 3. PPO-Based Alignment

- PPO training implementation.
- Reference model integration.
- KL divergence controller.
- Policy and value optimization.
- Gradient clipping.
- Generalized Advantage Estimation (GAE).
- Configurable PPO hyperparameters.

### 4. Direct Preference Optimization

- DPO loss implementation.
- Chosen/rejected response processing.
- Policy and reference log-probability calculation.
- Configurable beta parameter.
- Gradient accumulation.
- Optimizer and checkpoint management.

### 5. Evaluation

- Alignment metrics.
- Preference accuracy.
- Safety evaluation.
- Reward-related evaluation utilities.

### 6. Engineering Infrastructure

- Configuration management using YAML.
- Reproducibility utilities.
- Structured logging.
- Model checkpointing.
- Training and evaluation scripts.
- Unit testing and benchmarking infrastructure.

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.10 |
| Deep Learning | PyTorch |
| Model Ecosystem | Hugging Face Transformers |
| Tokenization | Hugging Face Tokenizers |
| Dataset | Hugging Face Datasets |
| Configuration | YAML |
| Testing | Pytest |
| Profiling | PyTorch Profiler |
| Environment | Virtual Environment |
| Development | VS Code, Windows |

## Base Model

The project uses the pretrained GPT-2 model:

- Model: `openai-community/gpt2`
- Architecture: GPT-2
- Transformer Layers: 12
- Attention Heads: 12
- Hidden Dimension: 768
- Vocabulary Size: 50,257
- Maximum Context Length: 1,024 tokens

The project focuses on fine-tuning and alignment of a pretrained model rather than training a language model from scratch.

## Dataset

The DPO data preparation workflow uses the Anthropic HH-RLHF preference dataset.

Dataset source:

https://huggingface.co/datasets/Anthropic/hh-rlhf

The dataset contains preference comparisons with chosen and rejected responses.

A preprocessing pipeline converts preference records into the project's prompt/chosen/rejected format.

## Performance Engineering

Performance analysis is an important part of this project.

The engineering workflow includes:

- Training-step latency measurement.
- P95 latency analysis.
- Throughput measurement.
- CPU utilization monitoring.
- Memory usage analysis.
- Operator-level profiling.
- Identification of computational bottlenecks.

### DPO Profiling Findings

Initial CPU profiling identified several computationally expensive operations:

| Operation | Observed CPU Time Share |
|---|---:|
| Backward Pass | 42.13% |
| Policy Forward | 25.05% |
| Reference Forward | 17.22% |
| Optimizer Step | 13.76% |

These are preliminary measurements from a small profiling run, not production performance guarantees.

The profiling process also identified matrix multiplication, linear projections, and optimizer operations as important areas for further investigation.

Detailed profiling report:

`benchmarks/results/dpo_profiling_analysis.md`

## Testing Strategy

The project uses a structured testing approach:

- Unit testing of individual components.
- Validation of input records.
- Model and trainer behavior testing.
- Checkpoint-related testing.
- Integration testing.
- Numerical correctness checks for optimization changes.

Tests are organized under:

`tests/unit_testing/`

Run the test suite:

```bash
pytest tests/unit_testing/ -v
```

## Project Structure

```text
alignment-preference-optimization/
│
├── configs/
│   ├── model_config.yaml
│   ├── dataset_config.yaml
│   ├── reward_config.yaml
│   ├── ppo_config.yaml
│   └── dpo_config.yaml
│
├── data/
│
├── benchmarks/
│   ├── benchmark_reward.py
│   ├── benchmark_ppo.py
│   ├── benchmark_dpo.py
│   └── results/
│
├── scripts/
│   ├── download_model.py
│   ├── prepare_dataset.py
│   ├── train_reward_model.py
│   ├── train_ppo.py
│   ├── train_dpo.py
│   └── evaluate.py
│
├── src/
│   ├── data/
│   ├── models/
│   ├── reward/
│   ├── rlhf/
│   ├── dpo/
│   ├── evaluation/
│   └── utils/
│
├── tests/
│   └── unit_testing/
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/somi4085/alignment-preference-optimization.git

cd alignment-preference-optimization
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Running the Project

The project provides separate scripts for different stages of the alignment pipeline.

Download the pretrained model:

```bash
python scripts/download_model.py
```

Prepare the preference dataset:

```bash
python scripts/prepare_dataset.py
```

Train the reward model:

```bash
python scripts/train_reward_model.py
```

Run PPO training:

```bash
python scripts/train_ppo.py
```

Run DPO training:

```bash
python scripts/train_dpo.py
```

Evaluate the model:

```bash
python scripts/evaluate.py
```

These scripts use project configuration files under `configs/`.

## Current Development Environment

- Python 3.10.5
- PyTorch CPU build
- Windows
- Local development environment

The current implementation and performance measurements are CPU-oriented. GPU and distributed-training performance have not yet been established.

## Engineering Goals

The project is designed around the following engineering principles:

1. Modular and reusable architecture.
2. Separation of data processing, training, and evaluation.
3. Configurable training pipelines.
4. Reproducible experiments.
5. Numerical correctness before performance optimization.
6. Profiling-driven optimization.
7. Explicit measurement of performance trade-offs.



## Author

**AI / ML Engineering Project**

GitHub: https://github.com/somi4085

Repository: https://github.com/somi4085/alignment-preference-optimization

---

*This project is an ongoing exploration of LLM alignment algorithms and practical machine learning engineering.*
