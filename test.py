import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# Define reference angles and alignments for different yoga poses
POSES = {
    "Tree Pose": {
        "keypoints": {
            "LEFT_SHOULDER": (0.6629458665847778, 0.2317148745059967, -0.03314221650362015),
            "LEFT_ELBOW": (0.7290103435516357, 0.35381054878234863, -0.3009319603443146),
            "LEFT_WRIST": (0.5600557327270508, 0.3129066526889801, -0.7202510833740234),
            "RIGHT_SHOULDER": (0.4227769672870636, 0.2278202772140503, 0.06955715268850327),
            "RIGHT_ELBOW": (0.32427340745925903, 0.34458982944488525, -0.2046501189470291),
            "RIGHT_WRIST": (0.4916397035121918, 0.30755019187927246, -0.6925341486930847),
            "LEFT_HIP": (0.5608949065208435, 0.4615148603916168, -0.09120514988899231),
            "LEFT_KNEE": (0.5393257737159729, 0.6582977771759033, -0.0806313157081604),
            "LEFT_ANKLE": (0.5015777349472046, 0.8394128680229187, 0.26575779914855957),
            "RIGHT_HIP": (0.4349454641342163, 0.44549092650413513, 0.0911732092499733),
            "RIGHT_KNEE": (0.19493499398231506, 0.5380066633224487, -0.24450276792049408),
            "RIGHT_ANKLE": (0.45892611145973206, 0.5455103516578674, 0.47914114594459534)
        },
        "angles": [
            ("LEFT_SHOULDER", "LEFT_ELBOW", "LEFT_WRIST"),
            ("RIGHT_SHOULDER", "RIGHT_ELBOW", "RIGHT_WRIST"),
            ("LEFT_HIP", "LEFT_KNEE", "LEFT_ANKLE")
        ],
        "threshold": (160, 180)  # Angle threshold for correct pose
    },
    # Add more yoga poses with keypoints, angles, and thresholds
}


def calculate_angle(a, b, c):
    a = np.array(a)  # First
    b = np.array(b)  # Mid
    c = np.array(c)  # End

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180.0:
        angle = 360 - angle

    return angle


def is_correct_pose(keypoints, landmarks, threshold):
    for angle_indices in keypoints:
        a, b, c = angle_indices
        angle = calculate_angle(
            keypoints[a], keypoints[b], keypoints[c]
        )
        # Compare angle with threshold
        if angle < threshold[0] or angle > threshold[1]:
            return False
    return True


def learn_pose(image_path, pose_name):
    threshold = POSES[pose_name]["threshold"]
    keypoints = POSES[pose_name]["keypoints"]

    image = cv2.imread(image_path)
    current_pose = None
    pose_correctness = None

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        # Recolor image to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False

        # Make detection
        results = pose.process(image_rgb)

        # Recolor back to BGR
        image_rgb.flags.writeable = True
        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # Extract landmarks
        try:
            landmarks = results.pose_landmarks.landmark

            # Check if the pose angle is correct
            if is_correct_pose(keypoints, landmarks, threshold):
                current_pose = pose_name
                pose_correctness = "Correct"
            else:
                current_pose = pose_name
                pose_correctness = "Incorrect"

        except:
            pass

        # Render detections
        mp_drawing.draw_landmarks(image_bgr, results.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                                  mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                                  mp_drawing.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
                                  )

        # Display current pose and correctness status
        cv2.putText(image_bgr, f"Pose: {current_pose}", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        cv2.putText(image_bgr, f"Correct: {pose_correctness}", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        cv2.imshow('Mediapipe Feed', image_bgr)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


# Example usage:
learn_pose("Tree_Pose.jpg", "Tree Pose")
