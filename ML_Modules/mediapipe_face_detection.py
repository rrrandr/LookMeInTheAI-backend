import cv2
from keras.preprocessing.image import img_to_array
import numpy as np


def face_extraction(frame,face_detection):
    try:
        (h, w) = frame.shape[:2]

        # Convert the frame to RGB for MediaPipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Perform face detection
        results = face_detection.process(frame_rgb)
        embboxes = []
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if results.detections:
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x, y, w, h = (int(bbox.xmin * frame.shape[1]),
                              int(bbox.ymin * frame.shape[0]),
                              int(bbox.width * frame.shape[1]),
                              int(bbox.height * frame.shape[0]))

                pad_x1 = 5
                pad_y1 = 20
                pad_x2 = 5
                pad_y2 = 5

                cropped_face = frame[y-pad_y1:y + h +pad_y2, x-pad_x1:x + w +pad_x2]
                embboxes.append(cropped_face)
        roi = None
        if len(embboxes) > 0:
            roi = embboxes[0]
            roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            roi = cv2.resize(roi, (64, 64))
            roi = roi.astype("float") / 255.0
            roi = img_to_array(roi)
            roi = np.expand_dims(roi, axis=0)
        return True, roi
    except Exception as e:
        return False, None 

