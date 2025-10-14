import ffmpeg
import numpy as np
import asyncio
import os
import json
from main_sockets import main_processing
from dotenv import load_dotenv
from kafka import KafkaProducer

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")

producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

async def read_frame_from_ffmpeg(process):
    # Read a frame from FFmpeg's stdout (raw video)

    try:
        # Set a timeout to detect if the stream hangs
        in_bytes_original = await asyncio.wait_for(
            asyncio.to_thread(process.stdout.read, 1280 * 720 * 3), timeout=5
        )
        return in_bytes_original
    except asyncio.TimeoutError:
        print("Timeout reading frame. FFmpeg might be stuck.")
        return None
        
    # in_bytes_original = await asyncio.to_thread(process.stdout.read, 1280 * 720 * 3)
    # return in_bytes_original


async def process_rtmp_stream(rtmp_url):
    frame_counter = 0  # Initialize a frame counter

    while True:
        print("Attempting to connect to the RTMP stream...")
        process = (
            ffmpeg
            .input(rtmp_url)
            .output('pipe:1', format='rawvideo', pix_fmt='bgr24')
            .run_async(pipe_stdout=True, pipe_stderr=True)
        )

        print("RTMP stream opened successfully. Processing frames...")
        try:
            while True:
                in_bytes_original = await read_frame_from_ffmpeg(process)
                if not in_bytes_original:
                    print("No frame data. Reconnecting...")
                    break

                frame_counter += 1  # Increment the frame counter

                # Skip every two frames
                if frame_counter % 3 != 1: 
                    print(f"Skipped Frames: {frame_counter}")
                    continue

                frame_original = np.frombuffer(in_bytes_original, np.uint8).reshape([720, 1280, 3])
                frame_original = np.copy(frame_original)

                json_response = main_processing(frame_original)
                print("Json Response:", json_response)  

                producer.send("test-topic", json_response)
                producer.flush()
                
                await asyncio.sleep(0.04)  # Maintain ~25 FPS
        except Exception as e:
            print(f"Error in frame processing: {e}")
        finally:
            print("Restarting the RTMP processing loop...")
            process.terminate()



async def main():
    # Start RTMP stream processing asynchronously
    await process_rtmp_stream(rtmp_url)


if __name__ == "__main__":
    asyncio.run(main())
