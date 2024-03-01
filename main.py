import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Load the image
image = cv2.imread("Tree_Pose.jpg")

with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    # Convert image to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False

    # Process pose detection
    results = pose.process(image_rgb)

    # Convert image back to BGR
    image_rgb.flags.writeable = True
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Print pose landmarks for the specified points
    if results.pose_landmarks is not None:
        pose_landmarks = results.pose_landmarks.landmark
        for landmark in [mp_pose.PoseLandmark.LEFT_SHOULDER, mp_pose.PoseLandmark.LEFT_ELBOW,
                         mp_pose.PoseLandmark.LEFT_WRIST, mp_pose.PoseLandmark.RIGHT_SHOULDER,
                         mp_pose.PoseLandmark.RIGHT_ELBOW, mp_pose.PoseLandmark.RIGHT_WRIST,
                         mp_pose.PoseLandmark.LEFT_ANKLE, mp_pose.PoseLandmark.LEFT_KNEE, 
                         mp_pose.PoseLandmark.RIGHT_KNEE, mp_pose.PoseLandmark.RIGHT_ANKLE,
                         mp_pose.PoseLandmark.RIGHT_HIP, mp_pose.PoseLandmark.LEFT_HIP]:
            landmark_point = pose_landmarks[landmark.value]
            print(f"{landmark.name}: ({landmark_point.x}, {landmark_point.y}, {landmark_point.z if hasattr(landmark_point, 'z') else None})")

        # Draw pose landmarks if detected
        mp_drawing.draw_landmarks(image_bgr, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                   mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=2), 
                                   mp_drawing.DrawingSpec(color=(245,66,230), thickness=2, circle_radius=2))
        
        # Display the image
        cv2.imshow('Mediapipe Feed', image_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
