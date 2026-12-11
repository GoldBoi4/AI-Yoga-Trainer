"""Shared 66-value pose feature representation."""
import numpy as np

def features(landmarks):
    if len(landmarks) != 33:
        raise ValueError("Expected 33 landmarks")
    xy = np.asarray([(p.x, p.y) for p in landmarks], dtype=np.float32)
    return (xy - xy[0]).reshape(66)
