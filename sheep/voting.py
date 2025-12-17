import cv2
import numpy as np

def voting(img, contours, topk=10):
    if contours is None:
        return [], []

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    scores = []

    for idx, cnt in enumerate(contours):
        mask = np.zeros((h, w), np.uint8)
        cv2.drawContours(mask, [cnt], -1, (255, 255, 255), -1)
        pixels = gray[mask == 255]

        if pixels.size == 0:
            score = -1
        else:
            mean_intensity = pixels.mean()
            score = (mean_intensity ** 2) * pixels.size

        scores.append((idx, score))

    scores.sort(key=lambda x: x[1], reverse=True)
    scores = scores[:topk]

    ranks = [i for i, _ in scores]
    sorted_scores = [s for _, s in scores]
    return ranks, sorted_scores
