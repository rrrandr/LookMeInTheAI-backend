
import websockets
import json
import os
from multiprocessing import Process, Queue
from main_sockets import main_processing
import ffmpeg
import numpy as np
import asyncio
from dotenv import load_dotenv

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")


async def read_frame_from_ffmpeg(process):
    try:
        in_bytes_original = await asyncio.wait_for(
            asyncio.to_thread(process.stdout.read, 1280 * 720 * 3), timeout=5
        )
        return in_bytes_original
    except asyncio.TimeoutError:
        print("Timeout reading frame. FFmpeg might be stuck.")
        return None


async def process_rtmp_stream_async(queue, rtmp_url):
    print("RTMP Stream Processing Started...")
    while True:
        print("Attempting to connect to the RTMP stream...")
        process = (
            ffmpeg
            .input(rtmp_url)
            .output('pipe:1', format='rawvideo', pix_fmt='bgr24')
            .run_async(pipe_stdout=True, pipe_stderr=True)
        )

        try:
            while True:
                in_bytes_original = await read_frame_from_ffmpeg(process)
                if not in_bytes_original:
                    print("No frame data. Reconnecting...")
                    break

                frame_original = np.frombuffer(in_bytes_original, np.uint8).reshape([720, 1280, 3])
                json_response = main_processing(frame_original)
                print("Json Response:", json_response)
                queue.put(json_response)
                await asyncio.sleep(0.04)  # Maintain ~25 FPS
        except Exception as e:
            print(f"Error in frame processing: {e}")
        finally:
            print("Restarting the RTMP processing loop...")
            process.terminate()


def process_rtmp_stream(queue, rtmp_url):
    asyncio.run(process_rtmp_stream_async(queue, rtmp_url))


async def websocket_server(queue):
    async def handler(websocket, path):
        print(f"Client connected: {websocket.remote_address}")
        try:
            while True:
                if not queue.empty():
                    data = queue.get()
                    await websocket.send(json.dumps(data))
                else:
                    await asyncio.sleep(0.1)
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

    # Wait for both processes to complete
    rtmp_process.join()
    websocket_process.join()
