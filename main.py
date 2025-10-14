import cv2
import numpy as np
import mediapipe as mp
from ML_Modules.find_direction import face_orientation
from ML_Modules.eyes_blink_detection import eye_blinker
from ML_Modules.mediapipe_face_detection import face_extraction
from ML_Modules.pulse_detector import findFaceGetPulse
from ML_Modules.shoulder_shrugss import shoulder_movement
from ML_Modules.gaze_detection import gaze_tracking
from ML_Modules.face_touch_detection import face_touching
from ML_Modules.eye_movements import eye_movement

# TensorFlow/Keras import handling
try:
    from tensorflow.keras.models import load_model
except ImportError:
    from keras.models import load_model

# Load the pre-trained emotion detection model
emotion_model_path = 'models/_mini_XCEPTION.102-0.66.hdf5'
emotion_classifier = load_model(emotion_model_path, compile=False)
EMOTIONS = ["Angry", "Disgust", "Scared", "Happy", "Sad", "Surprised", "Neutral"]

# Initialize video stream
frame_counter = 0
last_emotion_list = []

# Mediapipe face detection and drawing utilities
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils
face_detection = mp_face_detection.FaceDetection(min_detection_confidence=0.5)

# Mediapipe face mesh for tracking landmarks
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

drawing_spec = mp_drawing.DrawingSpec(thickness=1, circle_radius=1)

# Set video input source
file = "camera"  # Set to "demo.mp4" for video file input
cap = cv2.VideoCapture(0 if file == "camera" else file)

# Initialize pulse detection
pulse_processor = findFaceGetPulse()
THRESHOLD_DISTANCE = 90  # Distance threshold for face touch detection

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        frame_counter += 1
        frame_copy = frame.copy()  # Backup frame for processing
        oriented_image = None  # Placeholder for the final processed frame

        # Process every 3rd frame
        if frame_counter % 3 == 0:

            # Apply face detection
            status, roi = face_extraction(frame, face_detection)

            # Shoulder movement detection
            shoulder_status, frame = shoulder_movement(frame)

            # Eye blink and movement detection
            total_blinks, iris_position = eye_movement(frame, face_mesh)

            # Emotion classification
            preds = emotion_classifier.predict(roi)[0]
            emotion_probability = np.max(preds)
            label = EMOTIONS[preds.argmax()]

            # Pulse rate estimation
            pulse_processor.frame_in = frame
            pulse_processor.pulse_rate_detect()
            bpm = pulse_processor.bpm

            # Face touch detection
            touching_face = face_touching(frame, THRESHOLD_DISTANCE)

            # Face orientation detection
            oriented_image, direction = face_orientation(frame, face_mesh, drawing_spec, mp_face_mesh, mp_drawing)

            # Display results
            font = cv2.FONT_HERSHEY_SIMPLEX
            text_color = (0, 0, 255)
            text_size = 1
            text_thickness = 2

            # Overlay information on the frame
            cv2.putText(oriented_image, f"Expression = {label}", (10, 30), font, text_size, text_color, text_thickness)
            cv2.putText(oriented_image, f"Attentiveness = {direction}", (10, 70), font, text_size, text_color, text_thickness)
            cv2.putText(oriented_image, f"Shrug Status = {shoulder_status}", (10, 110), font, text_size, text_color, text_thickness)
            cv2.putText(oriented_image, f"Iris Position = {iris_position}", (10, 150), font, text_size, text_color, text_thickness)
            cv2.putText(oriented_image, f"Total Blinks = {total_blinks}", (10, 190), font, text_size, text_color, text_thickness)
            cv2.putText(oriented_image, f"Estimate Pulse Rate = {round(bpm, 3)}", (10, 230), font, text_size, text_color, text_thickness)
            cv2.putText(oriented_image, f"Face Touch = {'Detected' if touching_face else 'Not Detected'}", (10, 270), font, text_size, text_color, text_thickness)

            # Display the final output
            cv2.imshow('Output-Result', oriented_image)

        # Exit on pressing 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    except Exception as e:
        # Handle any exceptions silently (can be logged for debugging purposes)
        pass

# Release the video capture and close windows
cap.release()
cv2.destroyAllWindows()


