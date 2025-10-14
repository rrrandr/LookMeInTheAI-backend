import cv2
import mediapipe as mp
import math
import numpy as np

# Constants
CLOSED_EYES_FRAME = 2
FONTS = cv2.FONT_HERSHEY_COMPLEX
CEF_COUNTER=0
TOTAL_BLINKS=0
# Eye indices
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# Load mediapipe face mesh model
face_mesh = mp.solutions.face_mesh.FaceMesh(min_detection_confidence=0.5, min_tracking_confidence=0.5)

def landmarksDetection(img, results, draw=False):
    '''
    Function to extract landmarks from the face mesh.
    
    Args:
        img (numpy.ndarray): Input image/frame.
        results (mediapipe.face.FaceMesh): Results from face mesh model.
        draw (bool): Flag to specify whether to draw landmarks on the image or not.
    
    Returns:
        List of tuples containing landmark coordinates.
    '''
    img_height, img_width = img.shape[:2]
    mesh_coord = [(int(point.x * img_width), int(point.y * img_height)) for point in results.multi_face_landmarks[0].landmark]
    if draw:
        [cv2.circle(img, p, 2, (0, 255, 0), -1) for p in mesh_coord]
    return mesh_coord

def euclideanDistance(point, point1):
    '''
    Function to calculate Euclidean distance between two points.
    
    Args:
        point (tuple): Coordinates of the first point.
        point1 (tuple): Coordinates of the second point.
    
    Returns:
        Euclidean distance between the two points.
    '''
    x, y = point
    x1, y1 = point1
    distance = math.sqrt((x1 - x)**2 + (y1 - y)**2)
    return distance

def blinkRatio(img, landmarks, right_indices, left_indices):
    '''
    Function to calculate the blink ratio of eyes.
    
    Args:
        img (numpy.ndarray): Input image/frame.
        landmarks (list): List of landmark coordinates.
        right_indices (list): List of indices for the right eye.
        left_indices (list): List of indices for the left eye.
    
    Returns:
        Blink ratio of the eyes.
    '''
    # Right eye
    rh_right = landmarks[right_indices[0]]
    rh_left = landmarks[right_indices[8]]
    rv_top = landmarks[right_indices[12]]
    rv_bottom = landmarks[right_indices[4]]

    # Left eye
    lh_right = landmarks[left_indices[0]]
    lh_left = landmarks[left_indices[8]]
    lv_top = landmarks[left_indices[12]]
    lv_bottom = landmarks[left_indices[4]]

    rhDistance = euclideanDistance(rh_right, rh_left)
    rvDistance = euclideanDistance(rv_top, rv_bottom)
    lvDistance = euclideanDistance(lv_top, lv_bottom)
    lhDistance = euclideanDistance(lh_right, lh_left)

    reRatio = rhDistance / rvDistance
    leRatio = lhDistance / lvDistance

    ratio = (reRatio + leRatio) / 2
    return ratio

def eye_blinker(frame):
    '''
    Function to detect eye blinking from a frame.
    
    Args:
        frame (numpy.ndarray): Input frame/image.
    
    Returns:
        True if the 'q' key is pressed, False otherwise.
    '''
    global CEF_COUNTER , TOTAL_BLINKS
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        mesh_coords = landmarksDetection(frame, results, False)
        ratio = blinkRatio(frame, mesh_coords, RIGHT_EYE, LEFT_EYE)
        # cv2.putText(frame, f'EAR {round(ratio, 2)}', (100, 100), FONTS, 0.8, (0, 0, 255), 2)

        if ratio > 4:
            # Additional functionality
            CEF_COUNTER += 1
            if CEF_COUNTER > CLOSED_EYES_FRAME:
                TOTAL_BLINKS += 1
                CEF_COUNTER = 0
        # cv2.putText(frame, f'Total Blinks: {TOTAL_BLINKS}', (10, 120), FONTS, 0.8, (0, 0, 255), 2)

        cv2.polylines(frame, [np.array([mesh_coords[p] for p in LEFT_EYE], dtype=np.int32)], True, (0, 0, 255), 2,
                         cv2.LINE_AA)
        cv2.polylines(frame, [np.array([mesh_coords[p] for p in RIGHT_EYE], dtype=np.int32)], True, (0,0, 255), 2,
                         cv2.LINE_AA)

        # return frame
        return TOTAL_BLINKS
    # cv2.imshow('frame', frame)
    # key = cv2.waitKey(2)
    # return key == ord('q')

