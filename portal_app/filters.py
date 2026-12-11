"""Os 11 filtros do Retrolens (FilterBank em Retrolens.py), copiados sem
mudança e na mesma ordem. Cada um recebe o recorte do portal (BGR)."""
import random
import time

import cv2
import numpy as np


def dual_tone(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)
    out = np.zeros_like(roi)
    out[mask == 255] = (10, 140, 255)
    out[mask == 0] = (180, 30, 220)
    return out


def thermal(roi):
    return cv2.applyColorMap(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_JET)


def sketch(roi):
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(255 - gray, (21, 21), 0)
    return cv2.cvtColor(cv2.divide(gray, 255 - blur, scale=256), cv2.COLOR_GRAY2BGR)


def pixelate(roi, block_size=14):
    h, w = roi.shape[:2]
    if h < 2 or w < 2:
        return roi
    small = cv2.resize(roi, (max(1, w // block_size), max(1, h // block_size)), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def glitch(roi):
    h, w = roi.shape[:2]
    if h < 2 or w < 2:
        return roi
    b, g, r = cv2.split(roi)
    shift = random.randint(4, 12)
    out = cv2.merge([np.roll(b, -shift, axis=1), g, np.roll(r, shift, axis=1)])
    for _ in range(2):
        y = random.randint(0, h - 1)
        out[y : y + 1, :] = np.random.randint(0, 255, (1, w, 3), dtype=np.uint8)
    return out


def invert(roi):
    return 255 - roi


def red_channel(roi):
    b, g, r = cv2.split(roi)
    zeros = np.zeros_like(b)
    return cv2.merge([zeros, zeros, r])


def edge(roi):
    edges = cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 60, 150)
    colored = cv2.applyColorMap(edges, cv2.COLORMAP_SUMMER)
    return cv2.bitwise_and(colored, colored, mask=edges)


def blur(roi):
    return cv2.GaussianBlur(roi, (25, 25), 0)


def cartoon(roi):
    gray = cv2.medianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 5)
    edges = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 9)
    color = cv2.bilateralFilter(roi, 9, 250, 250)
    return cv2.bitwise_and(color, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))


def rainbow_wave(roi):
    h, w = roi.shape[:2]
    x_coords, y_coords = np.meshgrid(np.arange(w), np.arange(h))
    pattern = np.sin((x_coords + y_coords) * 0.05 + time.time() * 5.0) * 127 + 128
    rainbow = cv2.applyColorMap(pattern.astype(np.uint8), cv2.COLORMAP_HSV)
    return cv2.addWeighted(roi, 0.3, rainbow, 0.7, 0)


FILTERS = [dual_tone, thermal, sketch, pixelate, glitch, invert,
           red_channel, edge, blur, cartoon, rainbow_wave]
