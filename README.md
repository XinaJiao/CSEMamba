# CSEMamba

This repository contains the code and input data for the CSEMamba lithium-ion battery capacity prediction model. The release includes the complete model and the main experiments on NASA, CALCE and TJU.

## 1. Environment Setup

```bash
conda env create -f csemamba.yaml
conda activate csemamba
```

Alternatively, install the packages with `python -m pip install -r requirements.txt`. The code was tested with Python 3.10 and PyTorch 2.8.0. CPU and CUDA are supported; `mamba-ssm` is not required.

## 2. Datasets

The capacity records and extracted input features needed for training are included in `datasets/`. Filtering, missing-value handling and train-only scaling run automatically before training. Original datasets:

- [NASA](https://data.nasa.gov/dataset/li-ion-battery-aging-datasets)
- [CALCE](https://calce.umd.edu/battery-data)
- [TJU](https://github.com/wang-fujin/PINN4SOH/tree/main/data/TJU%20data/Dataset_3_NCM_NCA_battery)

Data preprocessing and loading are implemented in `data_utils.py`.

## 3. Training and Evaluation

Run the following commands from the repository root. Each command trains the complete two-stage model and evaluates it on the held-out test battery, using ten seeds (42–51):

```bash
python main.py --dataset NASA --seed 42 --count 10
python main.py --dataset CALCE --seed 42 --count 10
python main.py --dataset TJU --seed 42 --count 10
```

Use `--count 1` for a single run, `--device cpu` to run on CPU, or `--pred-len 8` for direct eight-step prediction. Hyperparameters and fixed battery splits are defined in `data_utils.py`. Results, predictions and checkpoints are saved to `output/<dataset>/<battery>/pred<H>/seed<S>/`; existing runs are not overwritten. Use a fresh `--output` directory when repeating an experiment.

The default device is CUDA when available, otherwise CPU. Short pipeline checks write to `output_smoke/`:

```bash
python main.py --dataset NASA --smoke-test
```

To evaluate a saved checkpoint:

```bash
python main.py evaluate --checkpoint output/NASA/B0005/pred1/seed42/checkpoint.pt
```

Checkpoint evaluation automatically restores the battery, model settings and training scalers; results are saved to `output_evaluation/`.

## 4. Code Structure

```text
main.py          Training, evaluation and command-line arguments
model.py         CSEMamba and network components
data_utils.py    Hyperparameters, preprocessing and data loading
utils.py         Metrics and efficiency measurements
datasets/        NASA, CALCE and TJU capacity and feature data
requirements.txt Python dependencies
csemamba.yaml    Conda environment
```

## 5. Citation

If you use this code, please cite the accompanying CSEMamba paper.
