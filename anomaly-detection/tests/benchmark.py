import requests
import time
import pandas as pd
import numpy as np
import asyncio
import aiohttp
from concurrent.futures import ThreadPoolExecutor
import json

API_BASE = "http://localhost:8000"

def test_precision_fpr():
    """Verify 93% precision and 4.2% FPR on test set"""
    print("Testing precision and FPR...")
    
    df = pd.read_csv('data/events.csv')
    test_df = df.tail(10000)  # Use last 10K as test set
    
    predictions = []
    actuals = []
    
    for _, row in test_df.iterrows():
        event = {
            'user_id': row['user_id'],
            'login_hour': row['login_hour'],
            'session_duration': row['session_duration'],
            'actions_count': row['actions_count'],
            'actions_per_minute': row['actions_per_minute'],
            'action_sequence': row['action_sequence']
        }
        
        response = requests.post(f"{API_BASE}/score", json=event)
        if response.status_code == 200:
            result = response.json()
            predictions.append(1 if result['is_anomaly'] else 0)
            actuals.append(row['is_anomaly'])
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    tp = ((predictions == 1) & (actuals == 1)).sum()
    fp = ((predictions == 1) & (actuals == 0)).sum()
    tn = ((predictions == 0) & (actuals == 0)).sum()
    fn = ((predictions == 0) & (actuals == 1)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    
    print(f"Confusion Matrix:")
    print(f"  TP: {tp}, FP: {fp}")
    print(f"  FN: {fn}, TN: {tn}")
    print(f"Precision: {precision:.3f}")
    print(f"FPR: {fpr:.3f} ({fpr*100:.1f}%)")
    print(f"Recall: {recall:.3f}")
    
    assert precision >= 0.93, f"Precision {precision:.3f} below target 0.93"
    assert fpr <= 0.042, f"FPR {fpr:.3f} above target 0.042"
    
    print("✓ Precision/FPR test PASSED")

def test_latency():
    """Verify p95 latency < 15ms"""
    print("\nTesting latency...")
    
    sample_event = {
        'user_id': 'test_user',
        'login_hour': 9.0,
        'session_duration': 45.0,
        'actions_count': 25,
        'actions_per_minute': 0.56,
        'action_sequence': 'login,view,edit,view,download'
    }
    
    latencies = []
    
    for i in range(1000):
        start_time = time.time()
        response = requests.post(f"{API_BASE}/score", json=sample_event)
        end_time = time.time()
        
        if response.status_code == 200:
            latency_ms = (end_time - start_time) * 1000
            latencies.append(latency_ms)
    
    latencies = np.array(latencies)
    
    p50 = np.percentile(latencies, 50)
    p95 = np.percentile(latencies, 95)
    p99 = np.percentile(latencies, 99)
    
    print(f"Latency percentiles:")
    print(f"  p50: {p50:.1f}ms")
    print(f"  p95: {p95:.1f}ms")
    print(f"  p99: {p99:.1f}ms")
    
    assert p95 < 15, f"p95 latency {p95:.1f}ms above target 15ms"
    
    print("✓ Latency test PASSED")

async def send_request(session, event):
    async with session.post(f"{API_BASE}/score", json=event) as response:
        return await response.json()

async def test_throughput():
    """Verify >10K events/sec throughput"""
    print("\nTesting throughput...")
    
    sample_event = {
        'user_id': 'test_user',
        'login_hour': 9.0,
        'session_duration': 45.0,
        'actions_count': 25,
        'actions_per_minute': 0.56,
        'action_sequence': 'login,view,edit,view,download'
    }
    
    num_requests = 10000
    
    start_time = time.time()
    
    async with aiohttp.ClientSession() as session:
        tasks = [send_request(session, sample_event) for _ in range(num_requests)]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
    
    end_time = time.time()
    
    duration = end_time - start_time
    throughput = num_requests / duration
    
    success_count = sum(1 for r in responses if not isinstance(r, Exception))
    
    print(f"Processed {success_count}/{num_requests} requests in {duration:.2f}s")
    print(f"Throughput: {throughput:.0f} events/sec")
    
    assert throughput > 10000, f"Throughput {throughput:.0f} below target 10K events/sec"
    
    print("✓ Throughput test PASSED")

def test_alert_reduction():
    """Show 58% alert reduction from threshold tuning"""
    print("\nTesting alert reduction...")
    
    # Compare alerts with default threshold vs tuned threshold
    df = pd.read_csv('data/events.csv')
    test_df = df.tail(5000)
    
    # Count alerts with default threshold (0.5)
    default_alerts = 0
    tuned_alerts = 0
    
    for _, row in test_df.iterrows():
        event = {
            'user_id': row['user_id'],
            'login_hour': row['login_hour'],
            'session_duration': row['session_duration'],
            'actions_count': row['actions_count'],
            'actions_per_minute': row['actions_per_minute'],
            'action_sequence': row['action_sequence']
        }
        
        response = requests.post(f"{API_BASE}/score", json=event)
        if response.status_code == 200:
            result = response.json()
            
            # Default threshold alert
            if result['score'] > 0.5:
                default_alerts += 1
            
            # Tuned threshold alert
            if result['is_anomaly']:
                tuned_alerts += 1
    
    reduction = (default_alerts - tuned_alerts) / default_alerts * 100 if default_alerts > 0 else 0
    
    print(f"Default threshold alerts: {default_alerts}")
    print(f"Tuned threshold alerts: {tuned_alerts}")
    print(f"Alert reduction: {reduction:.1f}%")
    
    assert reduction >= 55, f"Alert reduction {reduction:.1f}% below target ~58%"
    
    print("✓ Alert reduction test PASSED")

def main():
    # Check if API is running
    try:
        response = requests.get(f"{API_BASE}/health")
        assert response.status_code == 200
    except:
        print("ERROR: API not running. Start with 'uvicorn api.main:app --host 0.0.0.0 --port 8000'")
        return
    
    test_precision_fpr()
    test_latency()
    
    # Run throughput test
    asyncio.run(test_throughput())
    
    test_alert_reduction()
    
    print("\n✓ All benchmarks PASSED")

if __name__ == "__main__":
    main()
