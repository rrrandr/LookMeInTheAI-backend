from kafka import KafkaConsumer
import json
from concurrent.futures import ThreadPoolExecutor

# Initialize Kafka consumer
consumer = KafkaConsumer(
    'test-topic',
    bootstrap_servers='localhost:9092',
    auto_offset_reset='earliest',  # Start from the earliest message
    enable_auto_commit=False,  # Manual offset commit
    value_deserializer=lambda v: json.loads(v.decode('utf-8')),  # Deserialize JSON
    fetch_min_bytes=1048576,  # Minimum size of data to fetch (1MB)
    fetch_max_bytes=52428800,  # Maximum size of data per request (50MB)
    fetch_max_wait_ms=100,  # Reduce latency
    max_poll_records=1000,  # Fetch up to 1000 records in a single poll
)

# Thread pool for parallel processing
executor = ThreadPoolExecutor(max_workers=4)

def process_message(message):
    """Process a single message."""
    try:
        print(f"Processing message: {message}")
        # Add your message processing logic here
    except Exception as e:
        print(f"Error processing message: {e}")

# Start consuming messages continuously
print("Consumer started. Waiting for messages...")
while True:
    try:
        # Poll for messages in batches
        records = consumer.poll(timeout_ms=1000, max_records=1000)
        if not records:
            continue  # No messages, keep polling

        # Process messages in parallel
        for topic_partition, messages in records.items():
            for message in messages:
                executor.submit(process_message, message.value)

        # Commit offsets after processing
        consumer.commit_async()

    except Exception as e:
        print(f"Error in consumer loop: {e}")
