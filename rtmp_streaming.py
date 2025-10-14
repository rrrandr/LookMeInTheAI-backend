import cv2
import redis
import json
import time
import os
from main_sockets import main_processing
from dotenv import load_dotenv

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")

REDIS_KEY = "rtmp_json_queue"

def process_rtmp_stream(rtmp_url):
    redis_client = redis.Redis(host='localhost', port=6379, db=0)

    while True:
        print("Attempting to connect to the RTMP stream...")
        cap = cv2.VideoCapture(rtmp_url)

        if not cap.isOpened():
            print("RTMP stream unavailable. Retrying in 2 seconds...")
            time.sleep(2)
            continue

        print("RTMP stream opened successfully. Processing frames...")
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                print("Failed to read frame. Retrying...")
                cap.release()
                break

            # Process the frame
            json_response = main_processing(frame)  # Replace with actual processing logic
            json_response.update({"status": "Processed frame"})

            # Push JSON response to Redis
            redis_client.rpush(REDIS_KEY, json.dumps(json_response))

            print(f"Processed and saved JSON: {json_response}")

if __name__ == "__main__":
    process_rtmp_stream(rtmp_url)
