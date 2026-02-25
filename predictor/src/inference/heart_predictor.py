import os
import joblib
import pandas as pd

class HeartRiskPredictor:
    def __init__(self, model_path=None):
        if model_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            self.model_path = os.path.join(base_dir, '../../models/heart_model.joblib')
        else:
            self.model_path = model_path
        self.model = None
        self.load_model()

    def load_model(self):
        try:
            self.model = joblib.load(self.model_path)
            print(f"Heart model loaded from {self.model_path}")
        except FileNotFoundError:
            print(f"Error: Model not found at {self.model_path}")
            self.model = None

    def predict(self, input_data):
        """
        Args:
            input_data (dict): Dictionary containing feature values.
                               e.g., {'age': 60, 'sex': 1, ...}
        Returns:
            dict: {'risk_probability': float, 'class': int}
        """
        if self.model is None:
            return {'error': 'Model not loaded'}

        # Convert dict to DataFrame
        # Expected columns must match the training features
        df = pd.DataFrame([input_data])
        
        # Predict probability
        # Class 1 is 'disease', Class 0 is 'no disease'
        try:
            prob = self.model.predict_proba(df)[0][1]
            prediction = self.model.predict(df)[0]
            return {'risk_probability': prob, 'class': int(prediction)}
        except Exception as e:
            return {'error': str(e)}

if __name__ == "__main__":
    # Test
    predictor = HeartRiskPredictor()
    # Dummy data
    sample = {
        'age': 63, 'sex': 1, 'cp': 1, 'trestbps': 145, 'chol': 233, 'fbs': 1,
        'restecg': 2, 'thalach': 150, 'exang': 0, 'oldpeak': 2.3, 'slope': 3,
        'ca': 0, 'thal': 2 # categorical values might need to be strings or ints depending on how they were encoded
    }
    # Note: If encoding expected strings, we must pass strings. 
    # The training script used OneHotEncoder which usually handles string/int if consistent.
    # But let's verify data types later.
    print(predictor.predict(sample))
