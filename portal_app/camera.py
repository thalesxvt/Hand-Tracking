"""Luminosidade: exposição real da câmera + barra vertical arrastada com pinça."""
import cv2
import numpy as np

from .config import SHIFT, WHITE
from .gestures import _dist, _palm


class Exposure:
    """Exposição de verdade da câmera (recupera área estourada) + ajuste fino
    por software entre um nível e outro. Enquanto arrasta, muda só por
    software (resposta imediata); ao soltar, ajusta a câmera e o software
    compensa o resto, sem pulo de brilho."""

    MIN, MAX = -10.0, -3.0  # faixa útil medida nesta câmera (log2 de segundos)
    TIMEOUT = 15            # quadros máximos esperando a câmera aplicar
    TRACK = 20              # quadros acompanhando a rampa da câmera depois da troca

    def __init__(self, cap, ev=-6.0):
        self.cap, self.ev = cap, ev
        self.hw = self.base = self.target = self.shown = self.lut = self.lut_f = None
        self.wait, self.track, self.trim = 0, 0, 1.0  # trim: os degraus reais não são exatos
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)  # modo manual
        self.commit()
        self.hw_eff, self.wait = self.hw, 0       # exposição que já vale na imagem

    @property
    def pos(self):
        """Posição na barra: 0 = embaixo (escuro), 1 = em cima (claro)."""
        return (self.ev - self.MIN) / (self.MAX - self.MIN)

    def set_pos(self, pos):
        self.ev = self.MIN + float(np.clip(pos, 0, 1)) * (self.MAX - self.MIN)
        self.track = 0  # mexeu na barra: para de segurar o brilho antigo

    def commit(self):
        e = int(np.clip(round(self.ev), self.MIN, self.MAX))
        if e != self.hw:
            self.cap.set(cv2.CAP_PROP_EXPOSURE, e)
            self.hw, self.wait, self.base, self.target = e, 1, None, self.shown

    def apply(self, frame):
        m = max(float(frame[::8, ::8].mean()), 1.0)  # brilho real (amostrado)
        # A câmera leva alguns quadros (variável) para aplicar a exposição nova:
        # detecta quando o brilho real mudou e só aí troca a compensação.
        if self.wait:
            self.base = self.base or m
            self.wait += 1
            if abs(np.log2(m / self.base)) > 0.4 * abs(self.hw - self.hw_eff) or self.wait > self.TIMEOUT:
                self.hw_eff, self.wait = self.hw, 0
                if self.target:  # primeira estimativa; a realimentação abaixo refina
                    self.trim = float(np.clip(self.target / (m * 2 ** (self.ev - self.hw_eff)), 0.25, 4))
                    self.track = self.TRACK
        f = round(2 ** (self.ev - self.hw_eff) * self.trim, 2)
        if abs(f - 1) < 0.02:
            out = frame
        else:
            if f != self.lut_f:
                self.lut, self.lut_f = np.clip(np.arange(256) * f, 0, 255).astype(np.uint8), f
            out = cv2.LUT(frame, self.lut)
        self.shown = max(float(out[::8, ::8].mean()), 1.0)  # brilho realmente exibido
        # Depois da troca a câmera ainda faz uma rampa: corrige aos poucos para
        # manter o brilho que você via ao soltar a barra.
        if self.track:
            step = float(np.clip((self.target / self.shown) ** 0.8, 0.7, 1.4))
            self.trim = float(np.clip(self.trim * step, 0.25, 4))
            self.track -= 1
        return out


class Slider:
    """Barra vertical no canto direito, arrastada com gesto de pinça."""

    X, TOP, BOT = 0.955, 0.15, 0.85  # posição em coordenadas normalizadas (0..1)
    PINCH, RELEASE = 0.28, 0.42      # distância polegar-indicador / palma

    def __init__(self):
        self.grab = None  # ponto da pinça que está segurando a barra
        self.lost = 0

    @staticmethod
    def _pinch(lm, w, h):
        """(ponto da pinça normalizado, distância polegar-indicador / palma)"""
        d = _dist(lm, 4, 8, w, h) / max(_palm(lm, w, h), 1e-6)
        return np.array([(lm[4].x + lm[8].x) / 2, (lm[4].y + lm[8].y) / 2]), d

    def _in_zone(self, p):
        return abs(p[0] - self.X) < 0.07 and self.TOP - 0.06 < p[1] < self.BOT + 0.06

    def update(self, hands, w, h):
        """Retorna a posição (0..1) enquanto segura a barra, senão None."""
        pinches = [self._pinch(lm, w, h) for lm in hands]
        if self.grab is None:
            self.grab = next((p for p, d in pinches if d < self.PINCH and self._in_zone(p)), None)
            self.lost = 0
        else:
            held = [p for p, d in pinches if d < self.RELEASE]
            if held:
                self.grab = min(held, key=lambda p: np.linalg.norm(p - self.grab))
                self.lost = 0
            else:
                self.lost += 1
                if self.lost > 2:  # tolera 2 quadros de falha do rastreamento
                    self.grab = None
        if self.grab is None:
            return None
        return float(np.clip((self.BOT - self.grab[1]) / (self.BOT - self.TOP), 0, 1))

    def draw(self, view, pos):
        h, w = view.shape[:2]
        s, sub = h / 480, 1 << SHIFT
        x, top, bot = round(self.X * w * sub), self.TOP * h, self.BOT * h
        cv2.line(view, (x, round(top * sub)), (x, round(bot * sub)),
                 (230, 230, 230), max(1, round(s)), cv2.LINE_AA, SHIFT)
        r = (5.5 if self.grab is not None else 4.0) * s
        cv2.circle(view, (x, round((bot - pos * (bot - top)) * sub)), round(r * sub),
                   WHITE, cv2.FILLED, cv2.LINE_AA, SHIFT)
