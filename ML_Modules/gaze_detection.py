import cv2 as cv
import numpy as np
import mediapipe as mp

# Initialize the MediaPipe Face Mesh object
# mp_face_mesh = mp.solutions.face_mesh

# Iris and eye indices
LEFT_IRIS = [474, 475, 476, 477]
RIGHT_IRIS = [469, 470, 471, 472]
LEFT_EYE = [33, 133]
RIGHT_EYE = [362, 263]


def get_iris_direction(iris_points, eye_points):
    # Compute the average x-coordinate of iris points
    avg_x = np.mean(iris_points[:, 0])

    if 430 <= avg_x <= 510:
        return "right"
    elif 510 < avg_x <= 710:
        return "center"
    elif avg_x > 730:
        return "left"
    else:
        return ""


def gaze_tracking(frame, face_mesh):
    try:
        # frame = cv.flip(frame, 1)
        rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        img_h, img_w = frame.shape[:2]
        results = face_mesh.process(rgb_frame)
        if results.multi_face_landmarks:
            mesh_points = np.array(
                [np.multiply([p.x, p.y], [img_w, img_h]).astype(int) for p in results.multi_face_landmarks[0].landmark])

            # Left iris
            left_iris_points = mesh_points[LEFT_IRIS]
            left_eye_points = mesh_points[LEFT_EYE]
            (l_cx, l_cy), l_radius = cv.minEnclosingCircle(left_iris_points)
            center_left = np.array([l_cx, l_cy], dtype=np.int32)
            cv.polylines(frame, [left_iris_points], True, (0, 255, 0), 1, cv.LINE_AA)
            cv.circle(frame, center_left, int(l_radius), (255, 0, 255), 1, cv.LINE_AA)
            left_direction = get_iris_direction(left_iris_points, left_eye_points)

            # Right iris
            right_iris_points = mesh_points[RIGHT_IRIS]
            right_eye_points = mesh_points[RIGHT_EYE]
            (r_cx, r_cy), r_radius = cv.minEnclosingCircle(right_iris_points)
            center_right = np.array([r_cx, r_cy], dtype=np.int32)
            cv.polylines(frame, [right_iris_points], True, (0, 255, 0), 1, cv.LINE_AA)
            cv.circle(frame, center_right, int(r_radius), (255, 0, 255), 1, cv.LINE_AA)
            right_direction = get_iris_direction(right_iris_points, right_eye_points)

            # Print directions on frame
            # cv.putText(frame, f"Eye Position: {left_direction}", (10, 30), cv.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2,
            #            cv.LINE_AA)

        return  left_direction
    except Exception as e:
        pass

