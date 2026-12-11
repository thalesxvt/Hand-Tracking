"""Janela (tela cheia/janela), ampliação nítida para a tela e desenho da mão."""
import cv2
import numpy as np

from .config import SHIFT, WHITE, WINDOW, WINDOW_SIZE

# Pares de pontos que formam o esqueleto da mão (21 landmarks)
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # polegar
    (0, 5), (5, 6), (6, 7), (7, 8),          # indicador
    (5, 9), (9, 10), (10, 11), (11, 12),     # médio
    (9, 13), (13, 14), (14, 15), (15, 16),   # anelar
    (13, 17), (17, 18), (18, 19), (19, 20),  # mínimo
    (0, 17),                                  # palma
]


def screen_size():
    """Resolução real da tela principal (Windows), ou 1280x720 se falhar."""
    try:
        import ctypes
        user32 = ctypes.windll.user32
        user32.SetProcessDPIAware()
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return 1280, 720


class Display:
    """Janela do app. A imagem é ampliada para a tela ANTES de desenhar por
    cima, assim bolinhas e traços ficam nítidos em qualquer tamanho."""

    def __init__(self, windowed):
        self.screen = screen_size()
        self.canvas = None
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        self.fullscreen = not windowed
        self._apply_fullscreen()

    def _apply_fullscreen(self):
        if self.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(WINDOW, *WINDOW_SIZE)

    def toggle_fullscreen(self):
        self.fullscreen = not self.fullscreen
        self._apply_fullscreen()

    def compose(self, frame):
        """Amplia o quadro para a tela/janela (mantendo a proporção, com faixas
        pretas) e devolve a área da imagem, onde o resto é desenhado."""
        if self.fullscreen:
            sw, sh = self.screen
        else:
            _, _, sw, sh = cv2.getWindowImageRect(WINDOW)
            sw, sh = (sw, sh) if sw > 0 and sh > 0 else WINDOW_SIZE
        if self.canvas is None or self.canvas.shape[:2] != (sh, sw):
            self.canvas = np.zeros((sh, sw, 3), np.uint8)
        fh, fw = frame.shape[:2]
        scale = min(sw / fw, sh / fh)
        dw, dh = int(fw * scale), int(fh * scale)
        x0, y0 = (sw - dw) // 2, (sh - dh) // 2
        self.canvas[:] = 0
        self.canvas[y0:y0 + dh, x0:x0 + dw] = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_LINEAR)
        return self.canvas[y0:y0 + dh, x0:x0 + dw]

    def show(self):
        """Mostra o quadro e devolve a tecla apertada (ou 255)."""
        cv2.imshow(WINDOW, self.canvas)
        return cv2.waitKey(1) & 0xFF

    @staticmethod
    def closed():
        """Clicar no X só esconde a janela no OpenCV: detecta isso."""
        return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


def draw_hand(view, lm):
    """Esqueleto branco fino com bolinhas nas articulações (subpixel, liso)."""
    h, w = view.shape[:2]
    s, sub = h / 480, 1 << SHIFT
    pts = [(round(p.x * w * sub), round(p.y * h * sub)) for p in lm]
    for a, b in CONNECTIONS:
        cv2.line(view, pts[a], pts[b], WHITE, max(1, round(s)), cv2.LINE_AA, SHIFT)
    for pt in pts:
        cv2.circle(view, pt, round(2.2 * s * sub), WHITE, cv2.FILLED, cv2.LINE_AA, SHIFT)
