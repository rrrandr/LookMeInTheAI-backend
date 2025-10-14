import ffmpeg
import numpy as np
import asyncio
from queue import Queue
import cv2
import websockets
import json
import os
import base64
from multiprocessing import Process, Queue
from main_sockets import main_processing
from dotenv import load_dotenv

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")

def process_rtmp_stream(queue, rtmp_url):
    while True:
        print("Attempting to connect to the RTMP stream...")

        # Use FFmpeg to capture and resize video frames from the RTMP stream
        process = (
            ffmpeg
            .input(rtmp_url)
            .output('pipe:1', format='rawvideo', pix_fmt='bgr24')  # Original resolution (no scaling)
            .global_args('-f', 'tee')
            .run_async(pipe_stdout=True, pipe_stderr=True)
        )

        print("RTMP stream opened successfully. Processing frames...")
        while True:
            # Read the original frame (no resizing)
            in_bytes_original = process.stdout.read(1280 * 720 * 3)  # Assuming original resolution is larger, adjust as needed
            if not in_bytes_original:
                print("Failed to read original frame. Retrying...")
                break

            
            # Convert bytes to NumPy arrays (frames)
            frame_original = np.frombuffer(in_bytes_original, np.uint8).reshape([720, 1280, 3])  # Adjust shape as needed
            # Ensure the frame is writable
            frame_original = np.copy(frame_original) 
            # # Convert byte data to a NumPy array (frame)
            # frame2 = np.frombuffer(in_bytes, np.uint8).reshape([360, 640, 3])  # Adjust shape based on the resized resolution
            # print(f"Frame shape: {frame2.shape}")
            
            # Process the frame (implement your actual logic here)
            json_response = main_processing(frame_original)
            # print("Json :", json_response)
            # Convert the frame to JPEG format
            frame_resized = cv2.resize(frame_original, (854, 480))
            ret, jpeg_buffer = cv2.imencode('.jpg', frame_resized)
            if ret:
                frame_bytes = jpeg_buffer.tobytes()

                # Convert the byte array to base64 string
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
