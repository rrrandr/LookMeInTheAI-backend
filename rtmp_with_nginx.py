import ffmpeg
import numpy as np
import asyncio
import cv2
import os
import subprocess
from main_sockets import main_processing
from dotenv import load_dotenv

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")


async def read_frame_from_ffmpeg(process):
    # Read a frame from FFmpeg's stdout (raw video)
    in_bytes_original = await asyncio.to_thread(process.stdout.read, 1280 * 720 * 3)
    return in_bytes_original


async def send_to_rtmp_continuous(local_rtmp_url):
    print("Calling this function or not ????????????????????????")
    # Start the FFmpeg process
    process = await asyncio.to_thread(subprocess.Popen,
        [
            'ffmpeg',
            '-re',
            '-f', 'rawvideo',
            '-pix_fmt', 'bgr24',
            '-s', '1280x720',
            '-framerate', '25',
            '-i', 'pipe:0',
            '-c:v', 'libx264',
            '-preset', 'veryfast',
            '-g', '50',
            '-keyint_min', '50',
            '-f', 'flv',
            local_rtmp_url
        ],
        stdin=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    return process


# async def process_rtmp_stream(rtmp_url, local_rtmp_url):
#     # Start the RTMP sender process
#     ffmpeg_process = await send_to_rtmp_continuous(local_rtmp_url)
    
#     while True:
#         print("Attempting to connect to the RTMP stream...")

#         # Use FFmpeg to capture video frames from the RTMP stream
#         process = (
#             ffmpeg
#             .input(rtmp_url)
#             .output('pipe:1', format='rawvideo', pix_fmt='bgr24')
#             .run_async(pipe_stdout=True, pipe_stderr=True)
#         )

#         print("RTMP stream opened successfully. Processing frames...")
#         while True:
#             try:
#                 # Read the original frame asynchronously
#                 in_bytes_original = await read_frame_from_ffmpeg(process)

#                 if not in_bytes_original:
#                     print("Failed to read original frame. Retrying...")
#                     await asyncio.sleep(0.1)
#                     continue

#                 # Convert bytes to NumPy arrays (frames)
#                 frame_original = np.frombuffer(in_bytes_original, np.uint8).reshape([720, 1280, 3])
#                 frame_original = np.copy(frame_original)


#                 # Process the frame
#                 json_response = main_processing(frame_original)
#                 print("Json Response:", json_response)

#                 # Send the raw frame to the RTMP server
#                 try:
#                     ffmpeg_process.stdin.write(frame_original.tobytes())
#                     ffmpeg_process.stdin.flush()
#                 except BrokenPipeError:
#                     print("Broken pipe: restarting FFmpeg process...")
#                     ffmpeg_process.stdin.close()
#                     ffmpeg_process.terminate()
#                     ffmpeg_process = await send_to_rtmp_continuous(local_rtmp_url)

#                 # Optional: sleep for smooth processing
#                 await asyncio.sleep(0.04)  # Adjust for ~25 FPS

#             except Exception as e:
#                 print(f"Error processing frame: {e}")
#                 break



async def process_rtmp_stream(rtmp_url, local_rtmp_url):
    ffmpeg_process = await send_to_rtmp_continuous(local_rtmp_url)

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

                frame_original = np.frombuffer(in_bytes_original, np.uint8).reshape([720, 1280, 3])
                frame_original = np.copy(frame_original)

                json_response = main_processing(frame_original)
                print("Json Response:", json_response)

                try:
                    ffmpeg_process.stdin.write(frame_original.tobytes())
                    ffmpeg_process.stdin.flush()
                except BrokenPipeError:
                    print("Broken pipe. Restarting FFmpeg process...")
                    ffmpeg_process.stdin.close()
                    ffmpeg_process.terminate()
                    ffmpeg_process = await send_to_rtmp_continuous(local_rtmp_url)

                await asyncio.sleep(0.04)  # Maintain ~25 FPS
        except Exception as e:
            print(f"Error in frame processing: {e}")
        finally:
            print("Restarting the RTMP processing loop...")
            process.terminate()



async def main():
    local_rtmp_url = 'rtmp://127.0.0.1/live/stream_key'  # Local RTMP server URL

    # Start RTMP stream processing asynchronously
    await process_rtmp_stream(rtmp_url, local_rtmp_url)


if __name__ == "__main__":
    asyncio.run(main())
