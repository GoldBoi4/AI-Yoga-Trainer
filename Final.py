import cv2
import mediapipe as mp
import numpy as np
import pyttsx3

engine = pyttsx3.init()
engine.setProperty('rate', 150)

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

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
        "threshold": 10  
    },
}

def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(np.degrees(radians))
    if angle > 180:
        angle = 360 - angle
    return angle

def give_feedback(user_angle, ref_angle, threshold):
    if user_angle < ref_angle - threshold:
        return "Tilt more to the left"
    elif user_angle > ref_angle + threshold:
        return "Tilt more to the right"
    else:
        return "Good"

def analyze_pose(landmarks, pose_keypoints):
    feedback = []
    all_correct = True
    for angle in pose_keypoints["angles"]:
        visible_points = []
        for point in angle:
            x = landmarks[mp_pose.PoseLandmark[point].value].x
            y = landmarks[mp_pose.PoseLandmark[point].value].y
            z = landmarks[mp_pose.PoseLandmark[point].value].z
            visibility = landmarks[mp_pose.PoseLandmark[point].value].visibility
            if visibility > 0.5:
                visible_points.append([x, y, z])
            else:
                visible_points.append([0, 0, 0])  
        ref_angle = calculate_angle(*[pose_keypoints["keypoints"][point] for point in angle])
        user_angle = calculate_angle(*visible_points)
        fb = give_feedback(user_angle, ref_angle, pose_keypoints["threshold"])  
        if fb != "Good":
            all_correct = False
        feedback.append((angle, user_angle, fb))
    return feedback, all_correct

def learn_pose_live(pose_name):
    cap = cv2.VideoCapture(0)  
    
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Ignoring empty camera frame.")
                continue

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False

            results = pose.process(image)

            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            mp_drawing.draw_landmarks(image, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            if results.pose_landmarks:
                feedback, all_correct = analyze_pose(results.pose_landmarks.landmark, POSES[pose_name])
                for f in feedback:
                    joint_info, angle, fb = f
                    cv2.putText(image, f"{joint_info}: {fb}", (10, 30 + 30 * feedback.index(f)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                    
                    engine.say(fb)
                    engine.runAndWait()

                if all_correct:
                    engine.say("You have done the Tree pose correctly.")
                    engine.runAndWait()

            cv2.imshow('Tree Pose Guidance', image)
            if cv2.waitKey(5) & 0xFF == 27:  
                break

    cap.release()
    cv2.destroyAllWindows()

learn_pose_live("Tree Pose")
