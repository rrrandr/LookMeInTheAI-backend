import numpy as np
import mediapipe as mp
import threading
import warnings
import os
import traceback

from ML_Modules.find_direction import face_orientation
from ML_Modules.mediapipe_face_detection import face_extraction
from ML_Modules.pulse_detector import findFaceGetPulse
from ML_Modules.shoulder_shrugss import shoulder_movement
from ML_Modules.face_touch_detection import face_touching, nose_touch
from ML_Modules.mouth_covered_detector import covered_mouth_detector
from ML_Modules.eye_movements import eye_movement
from ML_Modules.heart_beat import heart_beat_prediction

try:
    from tensorflow.keras.models import load_model
except ImportError:
    from keras.models import load_model

# Suppress warnings/logging
warnings.filterwarnings("ignore")
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Load the model
emotion_model_path = 'models/_mini_XCEPTION.102-0.66.hdf5'
emotion_classifier = load_model(emotion_model_path, compile=False)
EMOTIONS = ["Angry", "Disgust", "Scared", "Happy", "Sad", "Surprised", "Neutral"]

# Some globals
THRESHOLD_DISTANCE = 70
pulse_processor = findFaceGetPulse()
last_emotion = None
last_emotion_list = []

# ---------------- Worker Functions ---------------- #
def _parallel_face_touching(frame, threshold_dist, return_dict, key,mp_pose,mp_hands ,pose ,hands):
    """Detect whether the face is being touched."""
    result = face_touching(frame, mp_pose=mp_pose,pose=pose,hands=hands,mp_hands=mp_hands,threshold_distance=threshold_dist)
    return_dict[key] = result

def _parallel_shoulder_movement(frame, return_dict, key):
    """Detect shoulder movement status."""
    shoulder_status, _ = shoulder_movement(frame)
    return_dict[key] = shoulder_status

def _parallel_covered_mouth(frame, return_dict, key):
    """Detect whether the mouth is covered."""
    result = covered_mouth_detector(frame)
    return_dict[key] = result

def _parallel_nose_touching(frame, threshold_dist, return_dict, key,mp_pose,mp_hands ,pose ,hands):
    """Detect nose touching."""
    result = nose_touch(frame, mp_pose=mp_pose,pose=pose,hands=hands,mp_hands=mp_hands,threshold_distance=threshold_dist)
    return_dict[key] = result

def _eye_movements(frame,face_mesh, return_dict, key):
    """Detect eye movements."""
    total_blinks, iris_position = eye_movement(frame,face_mesh)
    return_dict[key] = (total_blinks, iris_position)

def _heart_beat(frame, return_dict, key):
    """Predict heart beat (bpm)."""
    bpm = heart_beat_prediction(frame)
    return_dict[key] = bpm

# ---------------- Main Function ---------------- #
def main_processing(frame,mp_drawing, face_mesh,drawing_spec, face_detection,mp_face_mesh, mp_pose,mp_hands,pose,hands):
    """
    Processes a video frame to analyze facial expressions, body movements, 
    and physiological signals using computer vision techniques.

    Args:
        frame (numpy.ndarray): The input video frame.
        mp_pose (object): MediaPipe Pose model reference.
        mp_hands (object): MediaPipe Hands model reference.
        pose (object): An instance of the MediaPipe Pose model.
        hands (object): An instance of the MediaPipe Hands model.

    Returns:
        dict: A JSON-compatible dictionary containing:
            - "expression": Detected facial expression.
            - "attentiveness": Face orientation direction.
            - "iris_position": Eye movement direction.
            - "shoulder_status": Shoulder movement detection.
            - "pulse_rate": Estimated heart rate in BPM.
            - "total_blinks": Number of blinks detected.
            - "covered_mouth": Boolean indicating if the mouth is covered.
            - "nose_detection": Boolean indicating if the nose is touched.
            - "face_touch": String indicating face-touch detection ("Detected"/"Not Detected").
    """
    global last_emotion, last_emotion_list

    try:
        # Face extraction
        status, roi = face_extraction(frame, face_detection)
        if roi is None:
            print("No face detected, skipping frame.")
            label = "Neutral"
            emotion_probability = 0.0
        else:
            try:
                preds = emotion_classifier.predict(roi)[0]
                emotion_probability = np.max(preds)
                label = EMOTIONS[preds.argmax()]
            except Exception as e:
                print(f"Error during emotion prediction: {e}")
                label = "Neutral"
                emotion_probability = 0.0

        # Face orientation
        oriented_image, direction = face_orientation(
            frame, face_mesh, drawing_spec, mp_face_mesh, mp_drawing
        )

        # ---------------- MULTI-THREADING ---------------- #
        # Shared dictionary for results
        return_dict = {}

        # Create threads
        t1 = threading.Thread(
            target=_parallel_face_touching,
            args=(frame, THRESHOLD_DISTANCE, return_dict, "face_touch_result",mp_pose,mp_hands ,pose ,hands)
        )
        t2 = threading.Thread(
            target=_parallel_shoulder_movement,
            args=(frame, return_dict, "shoulder_status_result")
        )
        t3 = threading.Thread(
            target=_parallel_covered_mouth,
            args=(frame, return_dict, "covered_mouth_result")
        )
        t4 = threading.Thread(
            target=_parallel_nose_touching,
            args=(frame, THRESHOLD_DISTANCE, return_dict, "nose_touch_result",mp_pose,mp_hands ,pose ,hands)
        )
        t5 = threading.Thread(
            target=_eye_movements,
            args=(frame,face_mesh, return_dict, "eye_movements_result")
        )
        t6 = threading.Thread(
            target=_heart_beat,
            args=(frame, return_dict, "heart_beat_result")
        )

        # Start threads
        t1.start()
        t2.start()
        t3.start()
        t4.start()
        t5.start()
        t6.start()

        # # Join threads (wait for them to finish)
        t1.join()
        t2.join()
        t3.join()
        t4.join()
        t5.join()
        t6.join()

        # Retrieve results
        face_touch_result = return_dict.get("face_touch_result", False)
        shoulder_status_result = return_dict.get("shoulder_status_result", "Unknown")
        covered_mouth_result = return_dict.get("covered_mouth_result", False)
        nose_touch_result = return_dict.get("nose_touch_result", False)

        eye_movements_result = return_dict.get("eye_movements_result", (0, "Center"))
        total_blinks, iris_position = eye_movements_result

        bpm = return_dict.get("heart_beat_result", 0.0)

        # Build JSON response
        json_response = {
            "expression": label,
            "attentiveness": direction,
            "iris_position": str(iris_position),
            "shoulder_status": shoulder_status_result,
            "pulse_rate": str(round(bpm, 3)),
            "total_blinks": str(total_blinks),
            "covered_mouth": covered_mouth_result,
            "nose_detection": nose_touch_result,
            "face_touch": "Detected" if face_touch_result else "Not Detected",
        }

        print("Multithreading results::::", json_response)
        return json_response

    except Exception as e:
        print("getting following error")
        print(e)
        traceback.print_exc()
        return {}