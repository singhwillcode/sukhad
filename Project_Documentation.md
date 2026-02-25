# Predictor: Dual-Engine Risk Prediction - Complete Project Details

## 1. Project Overview & Purpose

**Predictor** is a sophisticated, dual-engine risk prediction system designed to tackle two major interconnected health and safety problems: **Clinical Cardiovascular Risk** and **Real-Time Driver Fatigue**.

### What The Project Does

The application provides a unified Streamlit-based dashboard (`app.py`) where a user can:

1. Input their clinical body metrics (age, cholesterol, blood pressure, etc.) to receive an instant machine-learning-inferred probability of having heart disease.
2. Activate their device's webcam to undergo real-time monitoring of their facial features, where the system tracks their eyes to detect drowsiness or sudden loss of consciousness.

### How The Project Helps

The project is highly applicable in **occupational health and fleet management** safety protocols. By bridging long-term clinical health with real-time immediate safety:

- It acts as an **early warning system** for undiagnosed cardiovascular conditions that may manifest as daytime sleepiness or sudden fatigue.
- It acts as an **immediate safety switch** for commercial drivers, ensuring they are alert on the road and waking them up or alerting supervisors if they fall asleep at the wheel.

---

## 2. The Machine Learning Models Used

The system is powered by distinct AI approaches tailored to their specific tasks:

### A. Heart Disease Risk Engine (Clinical Data)

- **Algorithm**: `RandomForestClassifier` (from `scikit-learn`).
- **Dataset**: UCI Heart Disease dataset (`heart_disease_uci.csv`), comprising various personal and medical metrics (like `age`, `sex`, `cp`, `trestbps`, `chol`, `fbs`, `restecg`, `thalach`, etc.).
- **How it Works**:
  - The script (`train_heart.py`) loads the data, cleans missing values using Median and Most-Frequent SimpleImputers, scales numeric data with `StandardScaler`, and encodes categorical data with `OneHotEncoder`.
  - The Random Forest model is trained with `n_estimators=100` and `class_weight='balanced'` to prevent bias toward the majority class (handling inherent medical data imbalance).
  - It outputs a raw percentage probability of cardiovascular risk.

### B. Real-Time Fatigue Detector (Computer Vision)

- **Algorithm**: **MediaPipe Face Mesh** combined with **Eye Aspect Ratio (EAR)** math.
- **How it Works**:
  - Instead of running a heavy Neural Network on every single video frame (which causes extreme lag), the system uses Google's highly optimized MediaPipe (`face_mesh.py`) to instantly locate 468 3D facial landmarks.
  - The `FatigueDetector` (`fatigue_detector.py`) extracts the specific coordinates surrounding the Left Eye and Right Eye.
  - It calculates the **Eye Aspect Ratio (EAR)** by dividing the vertical distance between eyelids by the horizontal length of the eye.
  - If the EAR drops below a critical threshold (`0.25`) for several consecutive frames, it means the eyes are closed, and it triggers the "⚠️ DROWSY ALERT! ⚠️".

### C. Experimental CNN Model (Deep Learning)

- **Algorithm**: Convolutional Neural Network (CNN) built with `TensorFlow/Keras`.
- **How it Works**:
  - Found in `train_eyes.py`, a CNN was designed to classify raw cropped eye images into "open" or "closed" binary states. It uses multiple blocks of `Conv2D`, `BatchNormalization`, `MaxPooling2D`, and `Dropout` layers, outputting a sigmoid probability.
  - Using `ImageDataGenerator`, it dynamically augments images (rotation, shift, shear) so the model becomes robust to wildly different webcam angles and lighting.
  - *Context*: While this Deep Learning model is fully trained and saved as `drowsiness_model.h5`, the production Streamlit app opts for the MediaPipe EAR approach because EAR is mathematically lighter and faster for real-time, browser-based webcam feeds without needing specialized GPU hardware.

---

## 3. Project Architecture

1. **`data/`**: Holds the raw CSV data and original dataset constraints.
2. **`models/`**: Stores the exported, fully trained models (`heart_model.joblib` and `drowsiness_model.h5`).
3. **`src/training/`**: Contains the pipeline scripts (`train_heart.py`, `train_eyes.py`) meant to be run once to generate the models.
4. **`src/inference/`**: Pure Object-Oriented wrapper classes (`heart_predictor.py`, `fatigue_detector.py`, `face_mesh.py`) that cleanly load the models and expose a simple `.predict()` function.
5. **`src/app.py`**: The main Streamlit deployment script that wires the inference classes into a beautiful frontend.

---

## 4. Difficulties, Challenges & Learnings

Building this dual-engine system presented several sophisticated engineering challenges:

1. **Dependency Hell & Compatibility**: As seen during development, mixing complex machine learning libraries (`tensorflow`, `mediapipe`, `scikit-learn`) often leads to version conflicts (e.g., protobuf version mismatch errors). Carefully locking down verified versions in `requirements.txt` was crucial.
2. **Real-Time Video in Streamlit**: Streamlit is inherently "stateless" and re-runs the entire Python script from top to bottom every time a user clicks a button. Capturing an infinite `while` loop for webcam frames (`cv2.VideoCapture`) inside a Streamlit app without freezing the server required clever state management and dropping frames into a `st.empty()` placeholder to update the UI dynamically.
3. **Missing Imports in Production**: We encountered a classic runtime bug when Streamlit was launched. The `heart_predictor.py` script crashed because standard utility libraries (`joblib` to load the model and `pandas` for DataFrame conversion) were used but not imported at the top of the inference script. Recognizing the stack trace and tracking the missing imports fixed the crash instantly.
4. **Handling Edge Cases in Vision**: Simply checking "are eyes closed?" generates false positives when people blink naturally. The logical challenge was mitigated by creating a **dynamic frame threshold**. The system only triggers "DROWSY" if the eyes remain closed for *multiple consecutive frames*, filtering out simple blinks and ensuring high alert accuracy.

---

## 5. How to Run (Summary)

*(Note: A quick-start command is also available in `how-to-run.txt`)*

**1. Install Dependencies:**

```bash
pip install -r predictor/requirements.txt
```

**2. Train the Models (Optional, if not already in `models/`):**

```bash
python predictor/src/training/train_heart.py
python predictor/src/training/train_eyes.py
```

**3. Launch the Application:**

```bash
streamlit run predictor/src/app.py
```
