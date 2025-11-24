import sys
import os
sys.path.append('/app')

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import redis
import json
import time
from datetime import datetime
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
import psycopg2
from api.scoring import get_scorer

app = FastAPI()

# Redis connection
redis_client = redis.Redis(host=os.getenv('REDIS_HOST', 'redis'), port=6379, decode_responses=True)

# PostgreSQL connection
def get_db():
    return psycopg2.connect(
        host=os.getenv('POSTGRES_HOST', 'postgres'),
        database=os.getenv('POSTGRES_DB', 'anomaly_db'),
        user=os.getenv('POSTGRES_USER', 'postgres'),
        password=os.getenv('POSTGRES_PASSWORD', 'password')
    )

# Metrics
request_latency = Histogram('request_latency_seconds', 'Request latency')
predictions_total = Counter('predictions_total', 'Total predictions')
anomalies_detected = Counter('anomalies_detected', 'Anomalies detected')
false_positive_rate = Histogram('false_positive_rate', 'False positive rate')

class Event(BaseModel):
    user_id: str
    login_hour: float
    session_duration: float
    actions_count: int
    actions_per_minute: float
    action_sequence: str

@app.post("/ingest")
async def ingest_event(event: Event):
    start_time = time.time()
    
    try:
        # Store in Redis (last 10 events per user)
        user_key = f"user_events:{event.user_id}"
        event_data = event.dict()
        event_data['timestamp'] = datetime.now().isoformat()
        
        # Add to list and trim to last 10
        redis_client.lpush(user_key, json.dumps(event_data))
        redis_client.ltrim(user_key, 0, 9)
        
        # Store user baseline
        baseline_key = f"user_baseline:{event.user_id}"
        baseline = redis_client.hgetall(baseline_key)
        
        if not baseline:
            baseline = {
                'median_login_hour': str(event.login_hour),
                'typical_session_length': str(event.session_duration),
                'event_count': '1'
            }
        else:
            # Simple running average for baseline
            count = int(baseline['event_count'])
            baseline['median_login_hour'] = str((float(baseline['median_login_hour']) * count + event.login_hour) / (count + 1))
            baseline['typical_session_length'] = str((float(baseline['typical_session_length']) * count + event.session_duration) / (count + 1))
            baseline['event_count'] = str(count + 1)
        
        redis_client.hset(baseline_key, mapping=baseline)
        
        # Store in PostgreSQL for historical data
        conn = get_db()
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO events (user_id, timestamp, login_hour, session_duration, actions_count, actions_per_minute, action_sequence)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
        """, (event.user_id, datetime.now(), event.login_hour, event.session_duration, 
              event.actions_count, event.actions_per_minute, event.action_sequence))
        conn.commit()
        cur.close()
        conn.close()
        
        latency = time.time() - start_time
        request_latency.observe(latency)
        
        return {"status": "ingested", "latency_ms": latency * 1000}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/score")
async def score_event(event: Event):
    start_time = time.time()
    
    try:
        result = get_scorer().score_behavior(event.dict())
        
        # Update metrics
        predictions_total.inc()
        if result['is_anomaly']:
            anomalies_detected.inc()
        
        latency = time.time() - start_time
        request_latency.observe(latency)
        result['latency_ms'] = latency * 1000
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
async def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/health")
async def health():
    return {"status": "healthy"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
