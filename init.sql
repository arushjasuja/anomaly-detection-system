CREATE TABLE IF NOT EXISTS events (
    id SERIAL PRIMARY KEY,
    user_id VARCHAR(255),
    timestamp TIMESTAMP,
    login_hour FLOAT,
    session_duration FLOAT,
    actions_count INTEGER,
    actions_per_minute FLOAT,
    action_sequence TEXT
);

CREATE INDEX idx_user_timestamp ON events(user_id, timestamp);
CREATE INDEX idx_timestamp ON events(timestamp);
