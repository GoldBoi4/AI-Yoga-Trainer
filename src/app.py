"""Local webcam landmark visualization and optional experimental classifier."""
import argparse
from pathlib import Path
import cv2
import mediapipe as mp
import numpy as np
from features import features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=0)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--labels', type=Path)
    args = parser.parse_args()
    if bool(args.model) != bool(args.labels):
        parser.error('--model and --labels must be supplied together')
    model = labels = None
    if args.model:
        from tensorflow.keras.models import load_model
        model = load_model(args.model, compile=False)
        labels = np.load(args.labels, allow_pickle=False)
        if model.input_shape[-1] != 66 or model.output_shape[-1] != len(labels):
            raise ValueError('Model and label dimensions do not match')
    cap = cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened():
            raise RuntimeError('Camera unavailable')
        with mp.solutions.pose.Pose() as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                frame = cv2.flip(frame, 1)
                result = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                status = 'No landmarks detected'
                if result.pose_landmarks:
                    mp.solutions.drawing_utils.draw_landmarks(frame, result.pose_landmarks, mp.solutions.pose.POSE_CONNECTIONS)
                    status = 'Landmarks detected'
                    if model is not None:
                        points = result.pose_landmarks.landmark
                        if all(points[i].visibility > .6 for i in (15,16,27,28)):
                            scores = model(features(points)[None, :], training=False).numpy()[0]
                            idx = int(np.argmax(scores))
                            status = f'Experimental class: {labels[idx]}' if scores[idx] >= .6 else 'Uncertain class'
                        else:
                            status = 'Insufficient landmark visibility'
                cv2.putText(frame, status, (12,35), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 2)
                cv2.imshow('AI Yoga Trainer | Q to quit', frame)
                if cv2.waitKey(1) & 255 in (ord('q'), 27):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
