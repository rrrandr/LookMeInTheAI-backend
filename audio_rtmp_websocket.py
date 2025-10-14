import asyncio
import websockets
import json
import av  # Ensure av is imported
import os
from ML_Modules.speech_detection import speech_recognition
from multiprocessing import Process, Queue


from dotenv import load_dotenv

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")


def process_audio_rtmp_stream(queue, rtmp_url, rate=16000, chunk=512):
    counter = 0
    while True:
        print("Attempting to connect to the RTMP stream...")
        container = av.open(rtmp_url)

        for packet in container.demux(audio=0):  # Only process audio
            for frame in packet.decode():
                if counter == 2:
                    # Convert AudioFrame to raw PCM data
                    audio_data = frame.to_ndarray()  # Get audio as a NumPy array
                    
                    # Convert to int16 format if needed
                    if frame.format.name != "s16":
                        audio_data = (audio_data * 32768).astype("int16")

                    # Process the raw audio data
                    audio_bytes = audio_data.tobytes()
                    is_speaking = speech_recognition(audio_bytes, rate)
                    print("Is Speaking:", is_speaking)
                    
                    queue.put(is_speaking)
                
                    counter = 0
                else:
                    counter += 1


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

    print("Audio WebSocket server started on ws://127.0.0.1:8000")
    async with websockets.serve(handler, "127.0.0.1", 8000):
        await asyncio.Future()  # Keep the server running

def start_websocket(queue):
    asyncio.run(websocket_server(queue))



if __name__ == "__main__":
    queue = Queue()  # Multiprocessing-safe queue

    rtmp_process = Process(target=process_audio_rtmp_stream, args=(queue, rtmp_url))
    rtmp_process.start()

    websocket_process = Process(target=start_websocket, args=(queue,))
    websocket_process.start()

    # Wait for both processes to complete (or handle termination)
    rtmp_process.join()
    websocket_process.join()
