"""Portal: polígono cujos vértices seguem as pontas dos dedos, com um filtro dentro."""
import cv2
import numpy as np

from .config import SHIFT, WHITE
from .gestures import is_L, is_open

TIPS = (4, 8, 12, 16, 20)  # pontas: polegar, indicador, médio, anelar, mindinho
# Índices nas 10 pontas das duas mãos (0-4 mão da esquerda na tela, 5-9 da direita)
QUAD_IDX = [0, 1, 5, 6]            # modo 4 pontas: polegares e indicadores
POLY_TOP = [0, 1, 2, 7, 6, 5]      # modo 5 dedos, portal de cima: polegar → médio
POLY_BOTTOM = [2, 3, 4, 9, 8, 7]   # modo 5 dedos, portal de baixo: médio → mindinho
CYCLES = ([0, 1, 2, 3], [0, 1, 3, 2], [0, 2, 1, 3])  # formas de ligar 4 pontos


def hand_tips(lm, w, h):
    """As 5 pontas de dedo de uma mão, em pixels."""
    return np.array([(lm[i].x * w, lm[i].y * h) for i in TIPS], dtype=np.float32)


def sorted_hands(hands):
    """Mãos da esquerda para a direita na tela (pelo pulso)."""
    return sorted(hands, key=lambda lm: lm[0].x)


def best_cycle(pts):
    """Ordem de ligação que forma um quadrilátero sem cruzar. É fixada ao abrir
    o portal: se depois a mão virar, as bordas cruzam (X)."""
    def area(p):
        x, y = p[:, 0], p[:, 1]
        return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2
    return max(CYCLES, key=lambda c: area(pts[c]))


def area_ok(pts, w, h):
    """As pontas formam uma área mínima? (aceita retângulos bem pequenos)"""
    hull = cv2.convexHull(pts.astype(np.float32))
    return cv2.contourArea(hull) >= (0.03 * min(w, h)) ** 2


def opening(hands, mode, w, h):
    """Pontas e gestos de abrir no quadro atual: (tips_two, tips_one, gesto com
    duas mãos, gesto com uma). Modo 4: duas mãos em "L"; modo 5: duas mãos
    abertas; qualquer modo: uma mão aberta sozinha."""
    tips_one = [hand_tips(lm, w, h) for lm in hands]
    tips_two = gesture_two = gesture_one = None
    if len(hands) == 2:
        tips_two = np.concatenate([hand_tips(lm, w, h) for lm in sorted_hands(hands)])
        if mode == 4:
            gesture_two = all(is_L(lm, w, h) for lm in hands) and area_ok(tips_two[QUAD_IDX], w, h)
        else:
            gesture_two = all(is_open(lm, w, h) for lm in hands) and area_ok(tips_two, w, h)
    elif len(hands) == 1:
        gesture_one = is_open(hands[0], w, h) and area_ok(tips_one[0], w, h)
    return tips_two, tips_one, bool(gesture_two), bool(gesture_one)


class Portal:
    """- "two": duas mãos (10 pontas). Modo 4: quadrilátero entre polegares e
      indicadores; modo 5: dois portais (polegar→médio e médio→mindinho).
    - "one": uma mão aberta (5 pontas).
    Depois de aberto, só precisa das mãos visíveis para continuar."""

    CONFIRM = 2   # quadros seguidos com o gesto para abrir
    GRACE = 3     # quadros sem as mãos antes de fechar (~0,1 s)

    def __init__(self):
        self.kind = self.pts = self.order = self.pending = None
        self.hits = self.misses = 0
        self.active = False
        self.open = 0.0     # 0 = fechado, 1 = totalmente aberto

    def _start(self, kind):
        self.active, self.kind = True, kind
        self.pts = self.order = None
        self.hits = self.misses = 0

    def update(self, tips_two, tips_one, gesture_two, gesture_one, w, h, dt):
        """tips_two: 10 pontas (mão da esquerda e depois da direita) ou None;
        tips_one: as 5 pontas de cada mão visível."""
        if not self.active:
            cand = "two" if gesture_two else "one" if gesture_one else None
            self.hits = self.hits + 1 if cand and cand == self.pending else (1 if cand else 0)
            self.pending = cand
            if self.hits >= self.CONFIRM:
                self._start(cand)
        elif self.kind == "one" and gesture_two:
            self._start("two")  # a outra mão entrou fazendo o gesto

        obs = None
        scale = np.array([w, h], dtype=np.float32)
        if self.active and self.kind == "two" and tips_two is not None:
            obs = tips_two / scale
            if self.pts is not None:
                # mantém cada vértice no mesmo dedo mesmo se as mãos trocarem de lado
                swapped = obs[[5, 6, 7, 8, 9, 0, 1, 2, 3, 4]]
                if np.abs(swapped - self.pts).sum() < np.abs(obs - self.pts).sum():
                    obs = swapped
        elif self.active and self.kind == "one" and tips_one:
            cands = [t / scale for t in tips_one]
            obs = cands[0] if self.pts is None else min(cands, key=lambda c: np.abs(c - self.pts).sum())

        if obs is not None:
            self.pts = obs if self.pts is None else self.pts * 0.35 + obs * 0.65  # suavização leve
            self.misses = 0
        elif self.active:
            self.misses += 1
            self.active = self.misses <= self.GRACE
        self.open = float(np.clip(self.open + dt * (5 if self.active else -12), 0, 1))  # fecha em ~0,08 s
        if self.open == 0 and not self.active:
            self.pts = self.order = self.kind = None

    def close(self):
        """Fecha o portal (com animação), ex.: quando o joinha desliga."""
        self.active, self.hits = False, 0

    def polygons(self, w, h, mode):
        """Lista de (polígono em pixels, filtro: 0 = atual, 1 = seguinte), já com
        a animação de abertura. Se as mãos virarem, as bordas cruzam (X)."""
        if self.open <= 0 or self.pts is None:
            return []
        pts = self.pts * np.array([w, h], dtype=np.float32)
        if self.kind == "one":
            polys = [(pts, 0)]
        elif mode == 5:
            polys = [(pts[POLY_TOP], 0), (pts[POLY_BOTTOM], 1)]
        else:
            quad = pts[QUAD_IDX]
            if self.order is None:
                self.order = best_cycle(quad)
            polys = [(quad[self.order], 0)]
        e = 1 - (1 - self.open) ** 3  # ease-out
        c = pts.mean(axis=0)
        return [(c + (p - c) * e, slot) for p, slot in polys]


def apply_filter(frame, poly, filt, src=None):
    """Aplica o filtro dentro do polígono, com borda suave. Com `src`, o filtro
    é calculado sobre essa imagem (a original), para que dois portais
    sobrepostos não apliquem um filtro em cima do outro."""
    fh, fw = frame.shape[:2]
    x, y, bw, bh = cv2.boundingRect(np.round(poly).astype(np.int32))
    x0, y0, x1, y1 = max(0, x - 2), max(0, y - 2), min(fw, x + bw + 2), min(fh, y + bh + 2)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return
    roi = frame[y0:y1, x0:x1]
    base = roi if src is None else src[y0:y1, x0:x1]
    mask = np.zeros(roi.shape[:2], np.uint8)
    local = (poly - np.array([x0, y0], dtype=np.float32)) * (1 << SHIFT)
    cv2.fillPoly(mask, [np.round(local).astype(np.int32)], 255, cv2.LINE_AA, SHIFT)
    m = mask.astype(np.float32) / 255
    roi[:] = cv2.blendLinear(filt(base), roi, m, 1 - m)


def draw_edges(view, polys, fw, fh):
    """Borda branca fina de cada portal, na resolução da tela."""
    h, w = view.shape[:2]
    for poly, _ in polys:
        edge = np.round(poly * np.array([w / fw, h / fh]) * (1 << SHIFT)).astype(np.int32)
        cv2.polylines(view, [edge], True, WHITE, max(1, round(h / 480)), cv2.LINE_AA, SHIFT)
