import pickle
import torch
import numpy as np
import shap
from models.train import LSTMAnomalyDetector

class EnsembleScorer:
    def __init__(self):
        self.load_models()
    
    def load_models(self):
        # Load Isolation Forest
        with open('models/iso_forest.pkl', 'rb') as f:
            self.iso_forest = pickle.load(f)
        
        # Load LSTM
        with open('models/action_encoder.pkl', 'rb') as f:
            self.action_encoder = pickle.load(f)
        
        vocab_size = len(self.action_encoder.classes_) + 1
        self.lstm_model = LSTMAnomalyDetector(vocab_size)
        self.lstm_model.load_state_dict(torch.load('models/lstm.pt'))
        self.lstm_model.eval()
        
        # Load threshold and scaler
        with open('models/threshold.txt', 'r') as f:
            self.threshold = float(f.read().strip())
        
        with open('models/iso_scaler.pkl', 'rb') as f:
            self.iso_scaler = pickle.load(f)
        
        # Initialize SHAP explainer for Isolation Forest only
        sample_data = np.array([[9, 45, 30, 0.67]])  # Normal behavior sample
        self.explainer = shap.Explainer(self.iso_forest.score_samples, sample_data)
    
    def prepare_features(self, event):
        return np.array([[
            event['login_hour'],
            event['session_duration'], 
            event['actions_count'],
            event['actions_per_minute']
        ]])
    
    def prepare_sequence(self, event):
        actions = event['action_sequence'].split(',')
        # Encode and pad to length 10
        try:
            encoded = self.action_encoder.transform(actions)
        except ValueError:
            # Handle unknown actions
            encoded = [0] * len(actions)
        
        if len(encoded) < 10:
            encoded = np.pad(encoded, (0, 10-len(encoded)), constant_values=0)
        else:
            encoded = encoded[:10]
        
        return torch.LongTensor([encoded])
    
    def score_behavior(self, event):
        # Isolation Forest score
        features = self.prepare_features(event)
        iso_score_raw = self.iso_forest.decision_function(features)[0]
        iso_score = self.iso_scaler.transform([[iso_score_raw]])[0][0]
        
        # LSTM score
        sequence = self.prepare_sequence(event)
        with torch.no_grad():
            lstm_score = self.lstm_model(sequence).item()
        
        # Ensemble: average normalized scores
        ensemble_score = (iso_score + lstm_score) / 2
        
        is_anomaly = ensemble_score > self.threshold
        
        result = {
            'score': float(ensemble_score),
            'is_anomaly': bool(is_anomaly),
            'iso_score': float(iso_score),
            'lstm_score': float(lstm_score)
        }
        
        # Add explanations for anomalies
        if is_anomaly:
            result['explanations'] = self.explain_anomaly(features)
        
        return result
    
    def explain_anomaly(self, features):
        # Use SHAP to explain Isolation Forest decision
        shap_values = self.explainer(features)
        
        feature_names = ['login_hour', 'session_duration', 'actions_count', 'actions_per_minute']
        impacts = shap_values.values[0]
        
        # Get top 3 contributing features
        feature_impacts = list(zip(feature_names, features[0], impacts))
        feature_impacts.sort(key=lambda x: abs(x[2]), reverse=True)
        
        explanations = []
        for name, value, impact in feature_impacts[:3]:
            explanations.append({
                'feature': name,
                'value': float(value),
                'impact': float(impact)
            })
        
        return explanations

# Global scorer instance - lazy initialization
scorer = None

def get_scorer():
    global scorer
    if scorer is None:
        scorer = EnsembleScorer()
    return scorer
