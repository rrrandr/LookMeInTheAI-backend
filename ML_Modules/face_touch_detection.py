import cv2
import mediapipe as mp
import math


# Define a function to draw specific landmarks
def draw_specific_landmarks(image, landmarks, indices):
    if landmarks:
        for idx in indices:
            landmark = landmarks.landmark[idx]
            x = int(landmark.x * image.shape[1])
            y = int(landmark.y * image.shape[0])
            # cv2.circle(image, (x, y), 5, (0, 255, 0), -1)

# Function to calculate the Euclidean distance between two pixel coordinates
def calculate_pixel_distance(x1, y1, x2, y2):
    return math.sqrt((x1 - x2) ** 2 + (y1 - y2) ** 2)


# Define a function to process the frame
def face_touching(frame, mp_pose,pose,hands,mp_hands,threshold_distance=70):
    # Convert the frame to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame for pose and hands detection
    pose_results = pose.process(frame_rgb)
    hands_results = hands.process(frame_rgb)
    try:
        # Draw the nose landmark using pose estimation
        if pose_results.pose_landmarks:
            nose_landmark_index = [mp_pose.PoseLandmark.NOSE]
            draw_specific_landmarks(frame, pose_results.pose_landmarks, nose_landmark_index)

            # Get the nose landmark pixel coordinates
            nose_landmark = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            nose_x = int(nose_landmark.x * frame.shape[1])
            nose_y = int(nose_landmark.y * frame.shape[0])

            # Draw fingertips and calculate distances
            fingertip_indices = [
                mp_hands.HandLandmark.THUMB_TIP,
                mp_hands.HandLandmark.INDEX_FINGER_TIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
                mp_hands.HandLandmark.RING_FINGER_TIP,
                mp_hands.HandLandmark.PINKY_TIP
            ]

            touching_face = False

            if hands_results.multi_hand_landmarks:
                for hand_landmarks in hands_results.multi_hand_landmarks:
                    draw_specific_landmarks(frame, hand_landmarks, fingertip_indices)

                    # Calculate and display distances from nose to each fingertip
                    for fingertip_index in fingertip_indices:
                        fingertip_landmark = hand_landmarks.landmark[fingertip_index]
                        fingertip_x = int(fingertip_landmark.x * frame.shape[1])
                        fingertip_y = int(fingertip_landmark.y * frame.shape[0])
                        distance = calculate_pixel_distance(nose_x, nose_y, fingertip_x, fingertip_y)
                        # Check if the distance is below the threshold
                        if distance < threshold_distance:
                            touching_face = True

        # return frame
        return touching_face

    except Exception as e:
        pass



# Function to detect if the hand is touching the nose
def nose_touch(frame,threshold_distance,mp_pose,pose,hands,mp_hands):
    """Detect if the hand is touching the nose based on fingertip-to-nose distance."""
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process the frame for pose and hands detection
    pose_results = pose.process(frame_rgb)
    hands_results = hands.process(frame_rgb)

    try:
        touching_nose = False
        # Check if pose landmarks are available (to get the nose landmark)
        if pose_results.pose_landmarks:
            # Get nose landmark coordinates
            nose_landmark = pose_results.pose_landmarks.landmark[mp_pose.PoseLandmark.NOSE]
            nose_x = int(nose_landmark.x * frame.shape[1])
            nose_y = int(nose_landmark.y * frame.shape[0])

            # Define the indices of the fingertips
            fingertip_indices = [
                mp_hands.HandLandmark.THUMB_TIP,
                mp_hands.HandLandmark.INDEX_FINGER_TIP,
                mp_hands.HandLandmark.MIDDLE_FINGER_TIP,
                mp_hands.HandLandmark.RING_FINGER_TIP,
                mp_hands.HandLandmark.PINKY_TIP
            ]

            # Check if any hand landmarks are detected
            if hands_results.multi_hand_landmarks:
                for hand_landmarks in hands_results.multi_hand_landmarks:
                    # Loop through each fingertip
                    for fingertip_index in fingertip_indices:
                        fingertip_landmark = hand_landmarks.landmark[fingertip_index]
                        fingertip_x = int(fingertip_landmark.x * frame.shape[1])
                        fingertip_y = int(fingertip_landmark.y * frame.shape[0])

                        # Calculate the distance between the fingertip and the nose
                        distance = calculate_pixel_distance(nose_x, nose_y, fingertip_x, fingertip_y)

                        # If the distance is less than the threshold, register nose-touching
                        if distance < threshold_distance:
                            touching_nose = True
                            break  # No need to check further if one fingertip is touching the nose

        return touching_nose

    except Exception as e:
        print(f"Error: {e}")
        return False
