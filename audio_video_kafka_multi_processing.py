import asyncio
import json
import ffmpeg
import numpy as np
import os
from dotenv import load_dotenv
from kafka import KafkaProducer
import av
from main_sockets import main_processing
from ML_Modules.speech_detection import speech_recognition
from multiprocessing import Process, Queue
import warnings
from dotenv import load_dotenv
import time
import mediapipe as mp

warnings.filterwarnings("ignore") 
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

load_dotenv()
rtmp_url = os.getenv("RTMP_URL")


producer = KafkaProducer(
    bootstrap_servers='localhost:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)

mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


# Mediapipe Config
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
face_detection = mp_face_detection.FaceDetection(
    model_selection=0,
    min_detection_confidence=0.5
)

drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)


async def read_frame_from_ffmpeg(process):
    """
    Asynchronously reads a single video frame from FFmpeg's stdout.
    The function:
    - Reads a frame (1280x720 pixels, 3 channels) from FFmpeg's stdout.
    - Uses `asyncio.to_thread()` to execute `process.stdout.read()` in a separate thread.
    - Applies a timeout of 5 seconds to avoid blocking indefinitely.
    - Returns `None` if reading times out.

    Args:
        process (subprocess.Popen): The FFmpeg process handling the RTMP stream.

    Returns:
        bytes or None: The raw frame data as bytes if successful, otherwise None.
    """
    try:
        in_bytes_original = await asyncio.wait_for(
            asyncio.to_thread(process.stdout.read, 1280 * 720 * 3), timeout=5
        )
        return in_bytes_original
    except asyncio.TimeoutError:
        print("Timeout reading frame. FFmpeg might be stuck.")
        return None


async def process_rtmp_stream(queue):
    """
    Asynchronously processes an RTMP video stream, performs pose and hand tracking, 
    and integrates speech recognition results.

    Args:
        queue (asyncio.Queue): A queue containing speech recognition results.

    The function:
    - Connects to an RTMP video stream using `ffmpeg`.
    - Extracts frames from the stream and processes every third frame.
    - Uses MediaPipe Pose and Hands models for analysis.
    - Calls `main_processing()` for further processing.
    - Retrieves speech recognition results from `queue` and updates JSON responses.
    - Publishes results to a Kafka topic (`test-topic`).
    - Maintains ~25 FPS by sleeping for 0.04 seconds.
    """

    frame_counter = 0
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands

    pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)
    hands = mp_hands.Hands(min_detection_confidence=0.5, min_tracking_confidence=0.5)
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

                # Skip every three frames
                if frame_counter % 4 != 1: 
                    continue 
                
                frame_original = np.frombuffer(in_bytes_original, np.uint8).reshape([720, 1280, 3])
                frame_original = np.copy(frame_original)

                json_response = main_processing(frame_original,mp_drawing, face_mesh,drawing_spec, face_detection,mp_face_mesh,mp_pose=mp_pose,mp_hands=mp_hands,pose=pose,hands=hands)
                print("Json Response:", json_response)  
                if not queue.empty():
                    data = queue.get()
                    json_response.update({"is_speaking": data})
                producer.send("test-topic", json_response)
                producer.flush()
                
                await asyncio.sleep(0.04)  # Maintain ~25 FPS
                
        except Exception as e:
            print(f"Error in frame processing: {e}")
        finally:
            print("Restarting the RTMP processing loop...")
            process.terminate()



async def process_audio_rtmp_stream(queue):
    """
    Asynchronously processes an RTMP audio stream, extracts audio frames, 
    and determines if speech is present.
    The function:
    - Connects to the RTMP stream.
    - Extracts audio frames while skipping every two frames.
    - Converts audio frames to raw PCM data.
    - Determines if speech is present using `speech_recognition`.
    - Puts the result in the provided queue.

    Args:
        queue (asyncio.Queue): A queue to store speech recognition results.
    """


    counter = 0

    while True:
        print("Attempting to connect to the RTMP stream...")
        container = av.open(rtmp_url)

        for packet in container.demux(audio=0):  # Only process audio
            for frame in packet.decode():
                counter += 1
                # Skip every three frames
                if counter % 4 != 1: 
                    continue
                # Convert AudioFrame to raw PCM data
                audio_data = frame.to_ndarray()  # Get audio as a NumPy array
                
                # Convert to int16 format if needed
                if frame.format.name != "s16":
                    audio_data = (audio_data * 32768).astype("int16")

                # Process the raw audio data
                audio_bytes = audio_data.tobytes()
    
                is_speaking = speech_recognition(audio_bytes, rate=16000)
                print("Is Speaking:", is_speaking)
                queue.put(is_speaking)



def start_audio(queue):
    asyncio.run(process_audio_rtmp_stream(queue))

def start_video(queue):
    asyncio.run(process_rtmp_stream(queue))


if __name__ == "__main__":
    queue = Queue()

    # Start RTMP processing in a separate process
    rtmp_process = Process(target=start_video, args=(queue,))
    rtmp_process.start()

    audio_process = Process(target=start_audio, args=(queue,))
    audio_process.start()

    # Wait for both processes to complete (or handle termination)
    rtmp_process.join()
    audio_process.join()
