# Predictor: Heart Disease & Behavioral Risk Prediction

This project implements a dual-engine risk prediction system:

1. **Clinical Risk Engine**: Predicts heart disease risk using Random Forest on clinical data.
2. **Behavioral Risk Engine**: Detects driver fatigue using a CNN on eye images.

## Setup

1. **Install Dependencies**:

    ```bash
    pip install -r predictor/requirements.txt
    ```

2. **Data Preparation**:
    - The dataset should be in `predictor/data/`.
    - `heart_disease_uci.csv`
    - `eyes/` directory with `train`, `val`, `test` subdirectories.

## Training

To train the models from scratch:

**Heart Disease Model**:

```bash
python predictor/src/training/train_heart.py
```

This will save the model to `predictor/models/heart_model.joblib`.

**Fatigue Detection Model**:

```bash
python predictor/src/training/train_eyes.py
```

This will save the model to `predictor/models/drowsiness_model.h5`.

## Running the Application

To launch the dashboard:

```bash
streamlit run predictor/src/app.py
```

## Structure

- `predictor/src/training`: Training scripts.
- `predictor/src/inference`: Inference classes and utilities.
- `predictor/src/app.py`: Main Streamlit application.
- `predictor/models`: Saved models.
- `predictor/data`: Datasets.
