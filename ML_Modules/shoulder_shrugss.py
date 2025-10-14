import mediapipe as mp
import cv2
import traceback

mp_pose = mp.solutions.pose
pose = mp_pose.Pose( min_detection_confidence=0.5, min_tracking_confidence=0.5)
prev_left_shoulder = None
prev_right_shoulder = None


def shoulder_movement(frame):
    try:
        global prev_left_shoulder, prev_right_shoulder
        
        # Convert to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process the frame for pose detection
        pose_results = pose.process(frame_rgb)
        
        if not pose_results.pose_landmarks:
            # If no pose landmarks are detected, return a default value
            print("No pose landmarks detected.")
            return "No pose detected", frame
        
        # Extract shoulder landmarks
        left_shoulder = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.LEFT_SHOULDER]
        right_shoulder = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        
        if left_shoulder is None or right_shoulder is None:
            print("Shoulder landmarks not detected.")
            return "No shoulder landmarks detected", frame
        
        # Process shoulder landmarks as before
        # Convert landmarks to pixel coordinates
        height, width, _ = frame.shape
        left_shoulder_px = (int(left_shoulder.x * width), int(left_shoulder.y * height))
        right_shoulder_px = (int(right_shoulder.x * width), int(right_shoulder.y * height))
        
        # Calculate shoulder movement or static status
        if prev_left_shoulder is not None and prev_right_shoulder is not None:
            left_shoulder_distance = ((left_shoulder.x - prev_left_shoulder[0]) ** 2 +
                                      (left_shoulder.y - prev_left_shoulder[1]) ** 2) ** 0.5
            right_shoulder_distance = ((right_shoulder.x - prev_right_shoulder[0]) ** 2 +
                                       (right_shoulder.y - prev_right_shoulder[1]) ** 2) ** 0.5
            movement_threshold = 0.008  # Threshold for movement
            if left_shoulder_distance > movement_threshold or right_shoulder_distance > movement_threshold:
                shoulder_movement_text = "Shrug Detected"
            else:
                shoulder_movement_text = "Static Shoulder"
        else:
            shoulder_movement_text = "Initializing shoulder position"

        # Update previous shoulder positions
        prev_left_shoulder = (left_shoulder.x, left_shoulder.y)
        prev_right_shoulder = (right_shoulder.x, right_shoulder.y)
        
        return shoulder_movement_text, frame

    except Exception as e:
        traceback.print_exc()
        return "Error detecting shoulder movement", frame
    