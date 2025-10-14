import cv2
import numpy as np
import mediapipe as mp
from tensorflow.keras.models import load_model
from PIL import Image

# Load the pretrained model
model = load_model('models/coveredMouthDetectionModel.h5')

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
face_detection = mp_face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.5)

def face_extractor(img):
    # Convert the BGR image to RGB and process it with MediaPipe Face Detection.
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = face_detection.process(img_rgb)

    if not results.detections:
        return None
    
    # Extract and return the cropped face
    for detection in results.detections:
        bboxC = detection.location_data.relative_bounding_box
        ih, iw, _ = img.shape
        x1, y1 = int(bboxC.xmin * iw), int(bboxC.ymin * ih)
        x2, y2 = int((bboxC.xmin + bboxC.width) * iw), int((bboxC.ymin + bboxC.height) * ih)
        
        # Crop the face from the image
        cropped_face = img[y1:y2, x1:x2]
        return cropped_face
    
    return None


def covered_mouth_detector(frame):
    face = face_extractor(frame)
    if face is None or not isinstance(face, np.ndarray):
        # No valid face was detected
        return 'No Face Found'
    try:
        # Resize the image to match the pretrained model input
        face = cv2.resize(face, (224, 224))
        im = Image.fromarray(face, 'RGB')
        img_array = np.array(im)
        img_array = np.expand_dims(img_array, axis=0)
        
        # Use the model to predict
        pred = model.predict(img_array)
        print(pred[:, 1])
        
        # Check the threshold
        if pred[:, 1] > 0.001:
            return 'No Mouth Covered'
        else:
            return 'Mouth Covered'
    except Exception as e:
        return 'No Face Found'
    