"""Dibujo del esqueleto de la mano y de los eventos."""
import cv2
import numpy as np

CONEXIONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def esqueleto(img, p, color=(0, 255, 0), grosor=2, radio=3):
    if p is None or not np.isfinite(p).all():
        return img
    q = np.round(p).astype(int)
    for a, b in CONEXIONES:
        cv2.line(img, tuple(q[a]), tuple(q[b]), color, grosor, cv2.LINE_AA)
    for pt in q:
        cv2.circle(img, tuple(pt), radio, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(pt), radio, color, 1, cv2.LINE_AA)
    return img


def texto(img, s, org, escala=0.7, color=(255, 255, 255), fondo=(0, 0, 0)):
    (w, h), b = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, escala, 2)
    x, y = org
    cv2.rectangle(img, (x - 4, y - h - 6), (x + w + 4, y + b + 2), fondo, -1)
    cv2.putText(img, s, (x, y), cv2.FONT_HERSHEY_SIMPLEX, escala, color, 2, cv2.LINE_AA)
    return img
