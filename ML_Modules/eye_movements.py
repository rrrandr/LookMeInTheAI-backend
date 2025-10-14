import cv2 as cv
import mediapipe as mp
import math
import numpy as np

# Constants
CLOSED_EYES_FRAME = 1
FONTS = cv.FONT_HERSHEY_COMPLEX

# Left and right eye indices
LEFT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
RIGHT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]

# Global variables
CEF_COUNTER = 0
TOTAL_BLINKS = 0
eye_position = None


def landmarks_detection(img, results, draw=False):
    """Detect landmarks on the face and optionally draw them."""
    img_height, img_width = img.shape[:2]
    mesh_coord = [(int(point.x * img_width), int(point.y * img_height)) for point in
                  results.multi_face_landmarks[0].landmark]
    if draw:
        [cv.circle(img, p, 2, (0, 255, 0), -1) for p in mesh_coord]
    return mesh_coord


def euclidean_distance(point, point1):
    """Calculate the Euclidean distance between two points."""
    x, y = point
    x1, y1 = point1
    return math.sqrt((x1 - x) ** 2 + (y1 - y) ** 2)


def blink_ratio(landmarks, right_indices, left_indices):
    """Calculate the blink ratio based on the eye landmarks."""
    # Right eye
    rh_right, rh_left = landmarks[right_indices[0]], landmarks[right_indices[8]]
    rv_top, rv_bottom = landmarks[right_indices[12]], landmarks[right_indices[4]]

    # Left eye
    lh_right, lh_left = landmarks[left_indices[0]], landmarks[left_indices[8]]
    lv_top, lv_bottom = landmarks[left_indices[12]], landmarks[left_indices[4]]

    # Distance calculations
    rh_distance = euclidean_distance(rh_right, rh_left)
    rv_distance = euclidean_distance(rv_top, rv_bottom)
    lh_distance = euclidean_distance(lh_right, lh_left)
    lv_distance = euclidean_distance(lv_top, lv_bottom)

    # Avoid division by zero in eye aspect ratio calculation
    if rv_distance == 0 or lv_distance == 0:
        print("Vertical distance for one or both eyes is zero, skipping ratio calculation.")
        return float('inf')  # or a default ratio, e.g., 0


    # Eye aspect ratio
    re_ratio = rh_distance / rv_distance
    le_ratio = lh_distance / lv_distance
    return (re_ratio + le_ratio) / 2


def eyes_extractor(img, right_eye_coords, left_eye_coords):
    """Extracts and returns the cropped images of both eyes."""
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    mask = np.zeros(gray.shape, dtype=np.uint8)

    r_max_x = max(right_eye_coords, key=lambda item: item[0])[0]
    r_min_x = min(right_eye_coords, key=lambda item: item[0])[0]
    r_max_y = max(right_eye_coords, key=lambda item: item[1])[1]
    r_min_y = min(right_eye_coords, key=lambda item: item[1])[1]

    l_max_x = max(left_eye_coords, key=lambda item: item[0])[0]
    l_min_x = min(left_eye_coords, key=lambda item: item[0])[0]
    l_max_y = max(left_eye_coords, key=lambda item: item[1])[1]
    l_min_y = min(left_eye_coords, key=lambda item: item[1])[1]

    # Cropping the eyes
    cropped_right = gray[r_min_y:r_max_y, r_min_x:r_max_x]
    cropped_left = gray[l_min_y:l_max_y, l_min_x:l_max_x]

    return cropped_right, cropped_left


def position_estimator(cropped_eye):
    """Estimates the position of the eye (left, center, right) based on pixel count."""
    h, w = cropped_eye.shape
    median_blur = cv.medianBlur(cv.GaussianBlur(cropped_eye, (9, 9), 0), 3)
    ret, threshed_eye = cv.threshold(median_blur, 100, 255, cv.THRESH_BINARY)

    piece = w // 3
    right_piece, center_piece, left_piece = threshed_eye[:, :piece], threshed_eye[:, piece:2 * piece], threshed_eye[:,
                                                                                                       2 * piece:]
    # Divide the eye vertically into two parts: top and bottom
    half_height = h // 3
    
    # top_piece = threshed_eye[:half_height, :]    # Top half of the eye
    # bottom_piece = threshed_eye[half_height:, :]  # Bottom half of the eye
    top_piece = threshed_eye[:half_height, :]        # Top third of the eye
    center_piece_vertical = threshed_eye[half_height:2 * half_height, :]  # Center third of the eye
    bottom_piece = threshed_eye[2 * half_height:, :] 

    return pixel_counter(right_piece, center_piece, left_piece, top_piece, bottom_piece, center_piece_vertical)


def pixel_counter(first_piece, second_piece, third_piece, top_piece, bottom_piece, center_piece_vertical):
    """Counts black pixels in different parts of the eye and returns the position."""
    right_part = np.sum(first_piece == 0)
    center_part = np.sum(second_piece == 0)
    left_part = np.sum(third_piece == 0)

    # Counting black pixels for vertical direction (up, down)
    top_part = np.sum(top_piece == 0)
    bottom_part = np.sum(bottom_piece == 0)
    center_piece_vertical = np.sum(bottom_piece == 0)

    eye_parts = [right_part, center_part, left_part, top_part, bottom_part, center_piece_vertical]
    max_index = eye_parts.index(max(eye_parts))

    if max_index == 0:
        return 'right', [(0, 0, 0), (0, 255, 0)]
    
    elif max_index == 1 or max_index == 5:
        return 'center', [(0, 255, 255), (147, 20, 255)]
    elif max_index == 2:
        return 'left', [(128, 128, 128), (0, 255, 255)]
    elif max_index == 3:
        return 'up', [(0, 0, 255), (0, 255, 0)]
    elif max_index == 4:
        return 'down', [(255, 165, 0), (255, 255, 255)]
    
    return 'closed', [(128, 128, 128), (0, 255, 255)]


def eye_movement(frame,face_mesh):
    """Detect eye movement and count blinks."""
    global CEF_COUNTER, TOTAL_BLINKS, eye_position

    rgb_frame = cv.cvtColor(frame, cv.COLOR_RGB2BGR)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        mesh_coords = landmarks_detection(frame, results)
        ratio = blink_ratio(mesh_coords, RIGHT_EYE, LEFT_EYE)

        if ratio > 4:
            CEF_COUNTER += 1
        else:
            if CEF_COUNTER > CLOSED_EYES_FRAME:
                TOTAL_BLINKS += 1
                CEF_COUNTER = 0

        right_coords = [mesh_coords[p] for p in RIGHT_EYE]
        left_coords = [mesh_coords[p] for p in LEFT_EYE]
        crop_right, crop_left = eyes_extractor(frame, right_coords, left_coords)

        # Ensure crop_right and crop_left are valid before processing
        if crop_right is not None and crop_right.size > 0:
            eye_position, _ = position_estimator(crop_right)
        else:
            print("Error: Invalid right eye crop.")
            eye_position = None

        if crop_left is not None and crop_left.size > 0:
            eye_position_left, _ = position_estimator(crop_left)
        else:
            print("Error: Invalid left eye crop.")
            eye_position_left = None

    return TOTAL_BLINKS, eye_position
