import asyncio
import websockets
import cv2
import json
import base64
import os

from multiprocessing import Process, Queue
from main_sockets import main_processing
from dotenv import load_dotenv

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")


def process_rtmp_stream(queue, rtmp_url):

    while True:
        print("Attempting to connect to the RTMP stream...")
        cap = cv2.VideoCapture(rtmp_url)

        if not cap.isOpened():
            print("RTMP stream unavailable. Retrying in 2 seconds...")
            asyncio.sleep(1)
            continue

        print("RTMP stream opened successfully. Processing frames...")
        while cap.isOpened():
            ret, frame = cap.read()
            # print("Frame shape:", frame.shape)


            if not ret or frame is None:
                print("Failed to read frame. Retrying...")
                cap.release()
                break

            # Process the frame (implement your actual logic here)
            json_response = main_processing(frame)  # Replace with actual processing logic

            print(f"Processed JSON: {json_response}")
            # frames = frame.tobytes()
            
            ret, jpeg_buffer = cv2.imencode('.jpg', frame)
            # frame_base64 = base64.b64encode(frames).decode('utf-8')
            
            frame_bytes = jpeg_buffer.tobytes()
    
            # Step 3: Convert the byte array to a base64 string
            frame_base64 = base64.b64encode(frame_bytes).decode('utf-8')

            json_response.update({"frame": frame_base64})

            # Add processed JSON to the queue
            queue.put(json_response)


async def websocket_server(queue):
    async def handler(websocket, path):
        print(f"Client connected: {websocket.remote_address}")
        try:
            while True:
                if not queue.empty():
                    data = queue.get()
                    # print(f"Sending data to WebSocket client: {data}")
                    await websocket.send(json.dumps(data))
                else:
                    await asyncio.sleep(0.1)  # Avoid busy waiting
        except websockets.exceptions.ConnectionClosed:
            print(f"Client disconnected: {websocket.remote_address}")
        except Exception as e:
            print(f"WebSocket server error: {e}")

    print("WebSocket server started on ws://127.0.0.1:8888")
    async with websockets.serve(handler, "127.0.0.1", 8888):
        await asyncio.Future()  # Keep the server running

def start_websocket(queue):
    asyncio.run(websocket_server(queue))



if __name__ == "__main__":
    queue = Queue()

    # Start RTMP processing in a separate process
    rtmp_process = Process(target=process_rtmp_stream, args=(queue, rtmp_url))
    rtmp_process.start()

    # Start WebSocket server in a separate process
    websocket_process = Process(target=start_websocket, args=(queue,))
    websocket_process.start()

    # Wait for both processes to complete (or handle termination)
    rtmp_process.join()
    websocket_process.join()
