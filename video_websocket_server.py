import cv2
import numpy as np
import websockets
import asyncio
import json
import struct
import base64
import os
from dotenv import load_dotenv
from main_sockets import main_processing

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")
unity_video_client = None


async def send_json_response(data, frame): 
    try:
        if unity_video_client:
            frame_base64 = base64.b64encode(frame).decode('utf-8')
            data.update({"frame": frame_base64})
            json_data = json.dumps(data)

            await unity_video_client.send(json_data)
    except Exception as e:
        print(f"Error sending JSON to Unity: {e}")


async def receive_frames(websocket):
    try:
        # First message is expected to be a JSON with bot_id
        initial_message = await websocket.recv()

        bot_info = json.loads(initial_message)
        print(f"Connected to bot with ID: {bot_info['bot_id']}")

        while True:
            binary_data = await websocket.recv()

            participant_id = struct.unpack('<I', binary_data[:4])[0]
            timestamp = struct.unpack('<I', binary_data[4:8])[0]
            
            # Remaining data: PNG encoded frame
            frame_data = binary_data[8:]

            # Decode PNG frame to a NumPy array
            frame = cv2.imdecode(np.frombuffer(frame_data, np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                print("No frame found in the received data")
                continue

            print(f"Participant ID: {participant_id}, Timestamp: {timestamp}")

            json_response = main_processing(frame)
            await send_json_response(json_response, frame_data)

            if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to quit
                break

    except websockets.ConnectionClosedError:
        print("Connection closed by client")
    except Exception as e:
        print(f"Error:{e}")


# Unity WebSocket connection handler for video
async def handle_unity_video_connection(websocket, path):
    global unity_video_client
    print("Unity video client connected.")
    unity_video_client = websocket
    try:
        async for message in websocket:
            print("Received a message from Unity (optional handling).")
    except websockets.ConnectionClosed:
        print("Unity video client disconnected.")


async def main():
    unity_video_server = await websockets.serve(handle_unity_video_connection, "0.0.0.0", 8888)
    video_server = await websockets.serve(receive_frames, "0.0.0.0", 8081, max_size=None)
    print("Video server is listening on ws://localhost:8081 and Unity server on ws://localhost:8888")
    await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
