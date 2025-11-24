import pandas as pd
import numpy as np
import pickle
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

class LSTMAnomalyDetector(nn.Module):
    def __init__(self, vocab_size, embed_dim=32, hidden_dim=64):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, 1)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        embedded = self.embedding(x)
        lstm_out, _ = self.lstm(embedded)
        # Use last output
        last_output = lstm_out[:, -1, :]
        score = self.classifier(last_output)
        return self.sigmoid(score)

def prepare_lstm_data(df):
    # Encode action sequences
    action_encoder = LabelEncoder()
    all_actions = []
    for seq in df['action_sequence']:
        all_actions.extend(seq.split(','))
    action_encoder.fit(all_actions)
    
    sequences = []
    for seq in df['action_sequence']:
        encoded = action_encoder.transform(seq.split(','))
        # Pad to length 10
        if len(encoded) < 10:
            encoded = np.pad(encoded, (0, 10-len(encoded)), constant_values=0)
        else:
            encoded = encoded[:10]
        sequences.append(encoded)
    
    return np.array(sequences), action_encoder

def train_models():
    df = pd.read_csv('data/events.csv')
    
    # Features for Isolation Forest
    features = ['login_hour', 'session_duration', 'actions_count', 'actions_per_minute']
    X = df[features]
    y = df['is_anomaly']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train Isolation Forest on normal data only
    X_normal = X_train[y_train == 0]
    iso_forest = IsolationForest(contamination=0.1, random_state=42)
    iso_forest.fit(X_normal)
    
    # Save Isolation Forest
    with open('models/iso_forest.pkl', 'wb') as f:
        pickle.dump(iso_forest, f)
    
    # Train LSTM
    sequences, action_encoder = prepare_lstm_data(df)
    seq_train, seq_test = train_test_split(sequences, test_size=0.2, random_state=42)
    
    vocab_size = len(action_encoder.classes_) + 1  # +1 for padding
    model = LSTMAnomalyDetector(vocab_size)
    
    # Simple training loop
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.BCELoss()
    
    X_tensor = torch.LongTensor(seq_train)
    y_tensor = torch.FloatTensor(y_train.values).unsqueeze(1)
    
    for epoch in range(50):
        optimizer.zero_grad()
        outputs = model(X_tensor)
        loss = criterion(outputs, y_tensor)
        loss.backward()
        optimizer.step()
        
        if epoch % 10 == 0:
            print(f'Epoch {epoch}, Loss: {loss.item():.4f}')
    
    # Save LSTM model and encoder
    torch.save(model.state_dict(), 'models/lstm.pt')
    with open('models/action_encoder.pkl', 'wb') as f:
        pickle.dump(action_encoder, f)
    
    # Find optimal threshold for ensemble
    iso_scores = iso_forest.decision_function(X_test)
    
    with torch.no_grad():
        lstm_scores = model(torch.LongTensor(seq_test)).numpy().flatten()
    
    # Normalize scores before ensemble
    from sklearn.preprocessing import MinMaxScaler
    
    # Normalize Isolation Forest scores to 0-1
    iso_scaler = MinMaxScaler()
    iso_scores_norm = iso_scaler.fit_transform(iso_scores.reshape(-1, 1)).flatten()
    
    # LSTM scores already 0-1 from sigmoid
    
    # Ensemble: average normalized scores
    ensemble_scores = (iso_scores_norm + lstm_scores) / 2
    
    # Grid search for threshold targeting 93% precision
    best_threshold = 0
    best_precision = 0
    
    for threshold in np.linspace(ensemble_scores.min(), ensemble_scores.max(), 100):
        predictions = (ensemble_scores > threshold).astype(int)
        tp = ((predictions == 1) & (y_test == 1)).sum()
        fp = ((predictions == 1) & (y_test == 0)).sum()
        
        if tp + fp > 0:
            precision = tp / (tp + fp)
            if precision >= 0.93 and precision > best_precision:
                best_precision = precision
                best_threshold = threshold
    
    print(f"Optimal threshold: {best_threshold:.4f}")
    print(f"Precision at threshold: {best_precision:.3f}")
    
    # Save threshold and scaler
    with open('models/threshold.txt', 'w') as f:
        f.write(str(best_threshold))
    
    with open('models/iso_scaler.pkl', 'wb') as f:
        pickle.dump(iso_scaler, f)
    
    print("Models trained and saved")

if __name__ == "__main__":
    train_models()
