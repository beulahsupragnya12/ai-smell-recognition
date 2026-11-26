# AI Smell Recognition System

A software-based AI smell recognition system that combines molecular odour prediction with a simulated electronic nose to classify aroma samples.

The project explores how molecular structures and simulated sensor responses can be used together for computational smell recognition — without requiring physical sensors or external hardware.

## Project Overview

The system has two independent AI components:

**1. Molecular Odour Prediction — OpenPOM**

OpenPOM analyses the SMILES representation of individual aroma molecules and predicts their associated odour descriptors from a set of 138 descriptors.

**2. Simulated Electronic Nose — Random Forest**

A software-based eight-channel sensor simulator generates sensor fingerprints from molecular properties. A Random Forest classifier uses these readings to identify the smell category.

These components have different roles: OpenPOM predicts molecular odour descriptors, while the Random Forest classifies simulated smell samples.

## System Architecture

```text
             Aroma Sample
                   |
          Molecular Composition
                   |
          +--------+--------+
          |                 |
       OpenPOM        Sensor Simulator
          |                 |
    Odour Descriptors   8 Sensor Channels
          |                 |
          |           Random Forest
          |                 |
          +--------+--------+
                   |
             Streamlit App
```

## Supported Smell Categories

The current dataset contains six representative aroma samples:

- Coffee
- Vanilla Candle
- Peppermint
- Lemon
- Banana
- Wood Smoke

Each sample is represented by a collection of aroma molecules with illustrative simulation weights.

These weights are used for computational experiments and should not be interpreted as experimentally measured concentrations.

## Technology Stack

- Python
- Streamlit
- OpenPOM
- DeepChem
- DGL and DGL-LifeSci
- PyTorch
- RDKit
- NumPy and Pandas
- Scikit-learn
- Joblib

## Project Structure

```text
smell-ai/
│
├── app.py
├── smell_model.py
├── sensor.py
├── train_nose.py
├── evaluate_robustness.py
├── evaluate_mixtures.py
├── test_molecules.py
│
├── data/
│   ├── samples.json
│   ├── sensor_training_data.csv
│   └── smell_classifier.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone this repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd smell-ai
```

### 2. Create a Python environment

The project was developed using Python 3.10.

```bash
conda create -n smell-ai python=3.10 -y
conda activate smell-ai
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

The OpenPOM dependency stack may require platform-specific installation adjustments, particularly for DGL and PyTorch.

### 4. Obtain OpenPOM

The molecular prediction component uses the OpenPOM implementation and its pretrained ensemble checkpoints.

Original implementation:

https://github.com/ARY2260/openpom

Clone the repository into the project root:

```bash
git clone https://github.com/ARY2260/openpom.git openpom-lfs
```

Download its Git LFS checkpoint files:

```bash
git lfs install
cd openpom-lfs
git lfs pull
cd ..
```

The resulting directory should contain:

```text
openpom-lfs/
└── models/
    └── ensemble_models/
        ├── experiments_1/
        ├── experiments_2/
        └── ...
```

The OpenPOM source and pretrained checkpoints are not included in this repository.

### 5. Run the application

```bash
DGLBACKEND=pytorch python -m streamlit run app.py
```

Streamlit will provide a local browser address for the application.

## Model Evaluation

The project includes experiments to evaluate the simulated electronic nose classifier.

### Initial classification experiment

The Random Forest was trained using 1,200 simulated sensor readings across six smell categories.

The initial held-out test set achieved 100% accuracy.

### Robustness evaluation

The classifier was evaluated under:

- Normal humidity and noise
- High humidity
- Increased sensor noise
- Combined high humidity and noise

### Varied-mixture evaluation

The classifier was tested on 600 newly generated synthetic mixtures with varied molecular proportions.

The experiment achieved 100% accuracy.

**Important:** These results evaluate a synthetic simulation environment. The training and evaluation readings are generated using the same underlying sensor-response equations. They do not establish real-world electronic nose accuracy or performance on independently measured samples.

## Current Limitations

- The electronic nose is entirely simulated in software.
- Sensor responses are heuristic and are not calibrated against physical gas sensor measurements.
- The dataset currently contains six representative smell categories.
- Molecular mixture weights are illustrative rather than experimentally measured.
- OpenPOM descriptor scores are model outputs, not calibrated odour intensity measurements.
- Further evaluation with independent experimental data is required.

## Future Work

- Improve the simulated sensor-response model.
- Expand the molecular and aroma dataset.
- Evaluate the system using independently measured experimental data.
- Improve the visualisation of molecular predictions and sensor responses.
- Explore more advanced classification and multimodal learning approaches.

## Project Scope

This is a software-only research prototype. No physical electronic nose, gas sensors, microcontrollers or external hardware are required.

## Acknowledgements

The project uses the OpenPOM molecular odour prediction implementation and its pretrained models.

Original repository: https://github.com/ARY2260/openpom