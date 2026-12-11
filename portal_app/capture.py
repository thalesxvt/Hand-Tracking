"""Foto com atraso (tecla S) e gravação de tela com áudio do microfone (tecla R)."""
import shutil
import subprocess
import threading
import time
import wave

import cv2
import numpy as np
import sounddevice as sd

from . import config
from .config import WHITE


class Snapshot:
    """S agenda uma foto para daqui a DELAY s; um arco branco no canto mostra
    o tempo e um flash rápido avisa que tirou (nada disso sai na foto)."""

    DELAY = 3.0   # atraso entre apertar S e tirar a foto (s)
    FLASH = 0.2   # duração do flash branco (s)

    def __init__(self):
        self.at = None
        self.flash_until = 0.0

    def request(self, now):
        if self.at is None:
            self.at = now + self.DELAY

    def update(self, view, now):
        """Salva a foto quando dá a hora; senão desenha o arco da contagem."""
        if self.at is None:
            return
        s = view.shape[0] / 480
        if now >= self.at:
            config.CAPTURES.mkdir(exist_ok=True)
            name = time.strftime("captura_%Y%m%d_%H%M%S") + f"_{int(now * 1000) % 1000:03d}.png"
            cv2.imwrite(str(config.CAPTURES / name), view)
            self.at, self.flash_until = None, now + self.FLASH
        else:
            frac = (self.at - now) / self.DELAY
            c, r = (round(24 * s), round(24 * s)), round(10 * s)
            cv2.ellipse(view, c, (r, r), -90, 0, 360 * frac, WHITE, max(1, round(1.5 * s)), cv2.LINE_AA)

    def draw_flash(self, view, now):
        if now < self.flash_until:
            a = (self.flash_until - now) / self.FLASH * 0.6
            view[:] = cv2.addWeighted(view, 1 - a, np.full_like(view, 255), a, 0)


class Recorder:
    """Grava a tela a 30 FPS fixos (repete ou pula quadros para o vídeo durar o
    tempo real) e o microfone padrão. Ao parar, o ffmpeg junta os dois num MP4
    (H.264 + AAC) em segundo plano; sem microfone ou ffmpeg, fica só o vídeo."""

    FPS = 30

    def __init__(self):
        self.writer = self.stream = self.size = self.final = self.video = self.first = None
        self.start, self.count, self.rate, self.chunks = 0.0, 0, 0, []

    @property
    def on(self):
        return self.writer is not None

    def toggle(self, now, frame):
        self.end() if self.on else self.begin(now, frame)

    def begin(self, now, frame):
        h, w = frame.shape[:2]
        self.size = (w - w % 2, h - h % 2)  # o codec pede dimensões pares
        config.CAPTURES.mkdir(exist_ok=True)
        stem = time.strftime("gravacao_%Y%m%d_%H%M%S")
        self.final = config.CAPTURES / f"{stem}.mp4"
        self.video = config.CAPTURES / f"{stem}.video.mp4"  # temporário, sem áudio
        self.writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"mp4v"), self.FPS, self.size)
        if not self.writer.isOpened():
            self.writer = None
            return
        self.start, self.count, self.chunks, self.stream, self.first = now, 0, [], None, None
        if shutil.which("ffmpeg"):
            try:
                self.rate = int(sd.query_devices(kind="input")["default_samplerate"])
                self.stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="int16",
                                             callback=self._on_audio)
                self.stream.start()
            except Exception:  # sem microfone: grava só o vídeo
                self.stream = None

    def _on_audio(self, data, *_):
        if self.first is None:  # instante em que o primeiro bloco começou
            self.first = time.monotonic() - len(data) / self.rate
        self.chunks.append(data.copy())

    def write(self, now, frame):
        if frame.shape[1::-1] != self.size:  # janela mudou de tamanho
            frame = cv2.resize(frame, self.size, interpolation=cv2.INTER_AREA)
        frame = np.ascontiguousarray(frame)  # view é um recorte do canvas
        while self.count < int((now - self.start) * self.FPS) + 1:
            self.writer.write(frame)
            self.count += 1

    def draw_dot(self, view, now):
        """Bolinha vermelha piscando no canto superior direito."""
        s = view.shape[0] / 480
        if (now - self.start) % 1 < 0.6:
            cv2.circle(view, (view.shape[1] - round(24 * s), round(24 * s)), round(6 * s),
                       (40, 40, 230), -1, cv2.LINE_AA)

    def end(self):
        if self.writer is None:
            return
        self.writer.release()
        self.writer = None
        if self.stream is None:
            self.video.replace(self.final)
            return
        self.stream.stop()
        self.stream.close()
        self.stream = None
        audio = self.final.with_suffix(".audio.wav")
        with wave.open(str(audio), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(self.rate)
            # O microfone demora a começar: silêncio no início para a voz não
            # ficar adiantada em relação à imagem.
            lag = 0.0 if self.first is None else max(0.0, self.first - self.start)
            wav.writeframes(bytes(2 * int(lag * self.rate)))
            wav.writeframes(b"".join(c.tobytes() for c in self.chunks))
        self.chunks = []
        # Thread não-daemon: ao fechar o app, o Python espera a junção terminar.
        threading.Thread(target=self._mux, args=(self.video, audio, self.final)).start()

    @staticmethod
    def _mux(video, audio, final):
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video), "-i", str(audio),
               "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-b:a", "160k", "-movflags", "+faststart", str(final)]
        # Prioridade baixa para não disputar o processador com a câmera e o MediaPipe
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        if subprocess.run(cmd, creationflags=flags).returncode == 0 and final.exists():
            video.unlink(missing_ok=True)
            audio.unlink(missing_ok=True)
        else:  # falhou: mantém o vídeo sem áudio e o .wav separados
            video.replace(final)
