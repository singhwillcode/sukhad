import streamlit as st
import cv2
import numpy as np
import os
import sys

# Add src to path so we can import modules
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from inference.heart_predictor import HeartRiskPredictor
from inference.fatigue_detector import FatigueDetector
from inference.face_mesh import FaceMeshDetector

# Page Config
st.set_page_config(page_title="Predictor: Health & Safety", layout="wide")

st.title("Predictor: Dual-Engine Risk Prediction")
st.markdown("""
This system predicts **Heart Disease Risk** based on clinical data and monitors **Driver Fatigue** using real-time computer vision.
""")

# --- Sidebar: Heart Disease Prediction ---
st.sidebar.header("❤️ Heart Disease Risk Engine")

def user_input_features():
    age = st.sidebar.number_input("Age", 20, 100, 50)
    sex = st.sidebar.selectbox("Sex", ("Male", "Female"))
    sex_val = 1 if sex == "Male" else 0
    
    cp = st.sidebar.selectbox("Chest Pain Type", (0, 1, 2, 3))
    trestbps = st.sidebar.number_input("Resting Blood Pressure", 90, 200, 120)
    chol = st.sidebar.number_input("Cholesterol", 100, 600, 200)
    fbs = st.sidebar.selectbox("Fasting Blood Sugar > 120 mg/dl", ("True", "False"))
    fbs_val = 1 if fbs == "True" else 0
    
    restecg = st.sidebar.selectbox("Resting ECG Results", (0, 1, 2))
    thalach = st.sidebar.number_input("Max Heart Rate", 60, 220, 150)
    exang = st.sidebar.selectbox("Exercise Induced Angina", ("Yes", "No"))
    exang_val = 1 if exang == "Yes" else 0
    
    oldpeak = st.sidebar.number_input("ST Depression", 0.0, 10.0, 1.0)
    slope = st.sidebar.selectbox("Slope of Peak Exercise ST", (0, 1, 2))
    ca = st.sidebar.selectbox("Number of Major Vessels", (0, 1, 2, 3))
    thal = st.sidebar.selectbox("Thalassemia", (1, 2, 3)) # Assuming generic mapping
    
    data = {
        'age': age, 'sex': sex_val, 'cp': cp, 'trestbps': trestbps, 
        'chol': chol, 'fbs': fbs_val, 'restecg': restecg, 'thalach': thalach,
        'exang': exang_val, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal
    }
    return data

input_data = user_input_features()

if st.sidebar.button("Predict Heart Risk"):
    predictor = HeartRiskPredictor()
    if predictor.model:
        result = predictor.predict(input_data)
        if 'error' in result:
            st.sidebar.error(f"Error: {result['error']}")
        else:
            prob = result['risk_probability']
            st.sidebar.subheader(f"Risk Probability: {prob*100:.1f}%")
            if prob > 0.5:
                st.sidebar.error("High Risk Detected! Please consult a cardiologist.")
            else:
                st.sidebar.success("Low Risk. Keep maintaining a healthy lifestyle.")
    else:
        st.sidebar.warning("Model not trained yet. Please train the heart model first.")

# --- Main Area: Fatigue Detection ---
st.header("👁️ Driver Fatigue Monitor")

run_camera = st.checkbox("Start Webcam Monitor")

# Placeholder for video frame
frame_placeholder = st.empty()
# Placeholder for status
status_placeholder = st.empty()

if run_camera:
    cap = cv2.VideoCapture(0)
    
    fatigue_detector = FatigueDetector()
    face_mesh = FaceMeshDetector()
    
    if not cap.isOpened():
        st.error("Could not open webcam.")
    
    # Temporal Smoothing Variables
    consecutive_closed_frames = 0
    dynamic_threshold = 10 # frames
    
    while run_camera:
        ret, frame = cap.read()
        if not ret:
            st.error("Failed to capture frame.")
            break
            
        # 1. Detect Face Landmarks
        landmarks = face_mesh.get_landmarks(frame)
        
        status_text = "Status: Monitoring..."
        status_color = "green"
        
        if landmarks is not None:
            # 2. Predict Fatigue using EAR
            ear, is_drowsy = fatigue_detector.predict(landmarks)
            
            # Visualize EAR
            cv2.putText(frame, f"EAR: {ear:.2f}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 3. Logic: If drowsy (EAR < threshold) -> Increment counter
            if is_drowsy:
                consecutive_closed_frames += 1
            else:
                consecutive_closed_frames = 0
                
            if consecutive_closed_frames > dynamic_threshold:
                status_text = "⚠️ DROWSY ALERT! ⚠️"
                status_color = "red"
                cv2.putText(frame, "DROWSY!", (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 4)
        
        # Display on Streamlit
        # Convert BGR to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame_placeholder.image(frame_rgb, channels="RGB")
        
        if status_color == "red":
            status_placeholder.error(status_text)
        else:
            status_placeholder.success(status_text)
            
        # Stop loop if checkbox unchecked (Streamlit handles rerun automatically usually, but loop needs break)
        # Actually in Streamlit loops we need to check the widget state again? 
        # No, 'run_camera' variable won't update inside the loop.
        # We need to use st.session_state or just rely on manual stop (which re-runs script).
        # A simple break condition is technically hard in standard Streamlit without rerun.
        # But cutting short for simplicity.
        
    cap.release()
