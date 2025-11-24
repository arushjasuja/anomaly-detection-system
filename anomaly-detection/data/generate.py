import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

def generate_normal_events(n_events, start_date):
    events = []
    for i in range(n_events):
        user_id = f"user_{np.random.randint(1, 1000)}"
        
        # Normal login times: 9am ± 2hrs
        login_hour = np.random.normal(9, 2)
        login_hour = max(0, min(23, login_hour))
        
        # Normal session: 30-60 minutes
        session_duration = np.random.uniform(30, 60)
        
        # Normal actions: 10-50 per session
        actions_count = np.random.randint(10, 51)
        actions_per_minute = actions_count / session_duration
        
        # Action types for LSTM
        action_types = np.random.choice(['login', 'view', 'edit', 'delete', 'download'], 
                                       size=min(10, actions_count), 
                                       p=[0.1, 0.4, 0.3, 0.1, 0.1])
        
        timestamp = start_date + timedelta(days=i//100, hours=login_hour)
        
        events.append({
            'user_id': user_id,
            'timestamp': timestamp,
            'login_hour': login_hour,
            'session_duration': session_duration,
            'actions_count': actions_count,
            'actions_per_minute': actions_per_minute,
            'action_sequence': ','.join(action_types),
            'is_anomaly': 0
        })
    
    return events

def generate_anomaly_events(n_events, start_date):
    events = []
    for i in range(n_events):
        user_id = f"user_{np.random.randint(1, 1000)}"
        
        # Anomalous login times: 2am-5am
        login_hour = np.random.uniform(2, 5)
        
        # Long sessions: 3x normal
        session_duration = np.random.uniform(90, 180)
        
        # Many actions: 5x normal
        actions_count = np.random.randint(200, 251)
        actions_per_minute = actions_count / session_duration
        
        # Unusual action patterns
        action_types = np.random.choice(['login', 'view', 'edit', 'delete', 'download'], 
                                       size=10, 
                                       p=[0.05, 0.2, 0.2, 0.3, 0.25])
        
        timestamp = start_date + timedelta(days=i//10, hours=login_hour)
        
        events.append({
            'user_id': user_id,
            'timestamp': timestamp,
            'login_hour': login_hour,
            'session_duration': session_duration,
            'actions_count': actions_count,
            'actions_per_minute': actions_per_minute,
            'action_sequence': ','.join(action_types),
            'is_anomaly': 1
        })
    
    return events

def main():
    start_date = datetime(2024, 1, 1)
    
    # Generate 90K normal + 10K anomalous events
    normal_events = generate_normal_events(90000, start_date)
    anomaly_events = generate_anomaly_events(10000, start_date)
    
    all_events = normal_events + anomaly_events
    
    # Shuffle
    np.random.shuffle(all_events)
    
    df = pd.DataFrame(all_events)
    df.to_csv('data/events.csv', index=False)
    
    print(f"Generated {len(df)} events")
    print(f"Anomalies: {df.is_anomaly.sum()} ({df.is_anomaly.mean()*100:.1f}%)")
    print(f"Saved to events.csv")

if __name__ == "__main__":
    main()
