"""Gestos da mão, botões liga/desliga por gesto, trocas de filtro e anti-tremor."""
import numpy as np

FINGERS = ((8, 6), (12, 10), (16, 14), (20, 18))  # (ponta, articulação do meio)


def _p3(lm, i, w, h):
    """Ponto em 3D (pixels). O z do MediaPipe usa a escala do x, então medir em
    3D deixa os testes estáveis quando a mão gira."""
    return np.array([lm[i].x * w, lm[i].y * h, lm[i].z * w], dtype=np.float32)


def _dist(lm, a, b, w, h):
    return float(np.linalg.norm(_p3(lm, a, w, h) - _p3(lm, b, w, h)))


def _palm(lm, w, h):
    """Tamanho da palma (pulso → base do médio): a régua de todos os gestos."""
    return _dist(lm, 9, 0, w, h)


def _extended(lm, tip, pip, w, h, ratio=1.15):
    """Dedo esticado: ponta bem mais longe do pulso que a articulação do meio."""
    return _dist(lm, tip, 0, w, h) > _dist(lm, pip, 0, w, h) * ratio


def is_open(lm, w, h):
    """Mão aberta: os 4 dedos esticados e o polegar afastado do indicador."""
    palm = _palm(lm, w, h)
    return (palm >= 1 and _dist(lm, 4, 5, w, h) >= 0.45 * palm
            and all(_extended(lm, t, p, w, h) for t, p in FINGERS))


def is_fist(lm, w, h):
    """Punho: as pontas dos 4 dedos mais perto do pulso que as articulações."""
    return all(_dist(lm, t, 0, w, h) < _dist(lm, p, 0, w, h) for t, p in FINGERS)


def is_thumbs_up(lm, w, h):
    """Joinha: punho com o polegar esticado sendo o ponto mais alto da mão."""
    palm = _palm(lm, w, h)
    if palm < 1 or not is_fist(lm, w, h) or _dist(lm, 4, 5, w, h) < 0.45 * palm:
        return False
    top = min(lm[i].y for i in range(5, 21)) * h  # dedo mais alto (y cresce para baixo)
    return lm[4].y * h < top - 0.15 * palm


def thumb_pinky(lm, w, h):
    """Distância entre as pontas do polegar e do mindinho, em palmas. Medida
    só na imagem (2D): o z das pontas oscila e fazia o gesto "piscar"."""
    gap = np.hypot((lm[4].x - lm[20].x) * w, (lm[4].y - lm[20].y) * h)
    return gap / max(_palm(lm, w, h), 1e-6)


class HoldToggle:
    """Gesto como botão liga/desliga (joinha, dois punhos): precisa segurar
    alguns quadros para valer e soltar antes de poder apertar de novo."""

    HOLD = 5      # quadros segurando o gesto (~0,15 s)
    RELEASE = 5   # quadros sem o gesto para rearmar

    def __init__(self):
        self.on, self.held, self.free, self.armed = False, 0, 0, True

    def update(self, seen):
        """Retorna True no quadro em que o estado muda."""
        if not seen:
            self.held, self.free = 0, self.free + 1
            self.armed = self.armed or self.free >= self.RELEASE
            return False
        self.free = 0
        if self.armed:
            self.held += 1
            if self.held >= self.HOLD:
                self.on, self.armed, self.held = not self.on, False, 0
                return True
        return False


class Shuffle:
    """Polegar encostado no mindinho (qualquer mão) passa os filtros rápido até
    soltar. Histerese e tolerância a falhas curtas para não engasgar."""

    TOUCH, RELEASE = 0.45, 0.65  # começa abaixo de TOUCH, só para acima de RELEASE
    NEAR = 0.7                   # mindinho indo até o polegar (não é a dobra do gatilho)
    GRACE = 3                    # quadros de falha tolerados sem parar
    EVERY = 0.12                 # segundos entre filtros

    def __init__(self):
        self.on, self.miss, self.last = False, 0, float("-inf")

    def update(self, hands, w, h, active, now):
        """Retorna True quando deve avançar um filtro."""
        gap = min((thumb_pinky(lm, w, h) for lm in hands), default=np.inf)
        if active and gap < (self.RELEASE if self.on else self.TOUCH):
            self.on, self.miss = True, 0
        elif self.on:
            self.miss += 1  # pausa nos quadros ruins; desiste depois de GRACE
            self.on = self.miss <= self.GRACE and active
        if self.on and self.miss == 0 and now - self.last >= self.EVERY:
            self.last = now
            return True
        return False


class PinkyTrigger:
    """Dispara quando o mindinho passa de esticado para dobrado. Fechar o punho
    também dobra o mindinho; por isso só vale se o indicador continuar esticado
    alguns quadros depois da dobra (e não se o mindinho foi até o polegar)."""

    UP, DOWN = 1.25, 1.0  # razão (ponta→pulso) / (articulação do meio→pulso)
    STABLE = 2            # quadros para confirmar uma mudança
    INDEX_CHECK = 3       # quadros conferindo que o indicador segue esticado
    COOLDOWN = 0.4        # segundos mínimos entre trocas

    def __init__(self):
        self.state = self.pending = self.wait = None
        self.n = 0
        self.last = float("-inf")

    def update(self, lm, w, h, now):
        if lm is None:
            self.state = self.pending = self.wait = None
            return False
        if self.wait is not None:
            if not _extended(lm, 8, 6, w, h) or thumb_pinky(lm, w, h) < Shuffle.NEAR:
                self.wait = None  # era um punho ou o embaralhar: não troca
            else:
                self.wait += 1
                if self.wait >= self.INDEX_CHECK:
                    self.wait = None
                    if now - self.last > self.COOLDOWN:
                        self.last = now
                        return True
        r = _dist(lm, 20, 0, w, h) / max(_dist(lm, 18, 0, w, h), 1e-6)
        obs = "up" if r > self.UP else "down" if r < self.DOWN else None
        if obs is None:
            return False  # meio dobrado: espera decidir
        self.n = self.n + 1 if obs == self.pending else 1
        self.pending = obs
        if self.n >= self.STABLE and obs != self.state:
            if self.state == "up" and obs == "down":
                self.wait = 0  # dobrou: confere o indicador antes de trocar
            self.state = obs
        return False


class Point:
    __slots__ = ("x", "y", "z")

    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class HandSmoother:
    """Tira o tremor dos 21 pontos com o filtro One Euro: suaviza muito com a
    mão parada ou lenta e quase nada quando ela se mexe rápido (sem atraso).
    Cada mão é casada com a do quadro anterior pela posição do pulso. Se o
    MediaPipe perde uma mão por poucos quadros (mão de lado, dedos cobertos),
    ela fica parada na última posição em vez de piscar."""

    MIN_CUTOFF = 0.7   # Hz: menor = mais firme parado (tremor -82% nos testes)
    BETA = 0.05        # quanto a suavização afrouxa com a velocidade
    D_CUTOFF = 1.0     # Hz: suavização da própria velocidade
    MATCH = 0.25       # distância máxima do pulso (fração da largura) para casar
    HOLD = 6           # quadros (~0,2 s) que uma mão perdida continua na tela

    def __init__(self):
        self.tracks = []  # cada uma: dict(x=pontos suavizados em px, dx=velocidade)

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))

    def update(self, hands, w, h, dt):
        dt = max(dt, 1e-3)
        scale = np.array([w, h, w], np.float32)
        free, tracks, out, new = list(self.tracks), [], [], False
        for lm in hands:
            raw = np.array([(p.x, p.y, p.z) for p in lm], np.float32) * scale
            wrist = lambda t: np.linalg.norm(t["x"][0, :2] - raw[0, :2])
            tr = min(free, key=wrist, default=None)
            if tr is None or wrist(tr) > self.MATCH * w:
                tr = {"x": raw, "dx": np.zeros_like(raw), "lost": 0}  # mão nova: começa sem filtrar
                new = True
            else:
                tr["lost"] = 0
                free = [t for t in free if t is not tr]  # por identidade (dicts com arrays)
                a_d = self._alpha(self.D_CUTOFF, dt)
                tr["dx"] = a_d * (raw - tr["x"]) / dt + (1 - a_d) * tr["dx"]
                speed = np.linalg.norm(tr["dx"][:, :2], axis=1, keepdims=True)
                a = self._alpha(self.MIN_CUTOFF + self.BETA * speed, dt)
                tr["x"] = a * raw + (1 - a) * tr["x"]
            tracks.append(tr)
            out.append([Point(*map(float, p)) for p in tr["x"] / scale])
        # Mãos perdidas ficam paradas por HOLD quadros. Se apareceu uma mão
        # nova longe, a perdida provavelmente é ela: some na hora (sem fantasma).
        for tr in free:
            tr["lost"] += 1
            if not new and tr["lost"] <= self.HOLD and len(tracks) < 2:
                tr["dx"][:] = 0
                tracks.append(tr)
                out.append([Point(*map(float, p)) for p in tr["x"] / scale])
        self.tracks = tracks
        return out
