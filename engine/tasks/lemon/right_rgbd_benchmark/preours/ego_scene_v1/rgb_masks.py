"""Color masks for the lemon and the target ring."""
import cv2
import numpy as np


def semantic_masks(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return (cv2.inRange(hsv, (18, 125, 65), (49, 255, 255)),
            cv2.inRange(hsv, (99, 62, 42), (134, 255, 255)))


def largest_component(mask):
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n < 2:
        return np.zeros_like(mask)
    idx = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.asarray(labels == idx, np.uint8) * 255
