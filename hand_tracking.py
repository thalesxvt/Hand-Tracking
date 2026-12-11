"""Rastreamento de mão com OpenCV + MediaPipe e um "portal" ativado por gesto.

O joinha (punho com o polegar para cima) liga/desliga o reconhecimento do
portal. Começa desligado. Com ele ligado:
- Modo 4 pontas (padrão): basta as duas mãos na tela para abrir um portal
  cujos vértices seguem as pontas dos polegares e indicadores.
- Modo 5 dedos: as duas mãos abertas abrem dois portais (polegar→médio e
  médio→mindinho), cada um com um filtro.
- Uma mão aberta sozinha abre um portal entre as 5 pontas dela.
Dois punhos fechados alternam entre o modo 4 pontas e o 5 dedos.

Trocar o filtro (com o portal aberto): dobrar o mindinho direito avança, o
esquerdo volta; encostar o polegar no mindinho passa os filtros rápido.

Luminosidade: pinça (polegar + indicador) na barra do canto direito, arrastando
para cima (mais claro) ou para baixo (mais escuro).

Uso:
  python hand_tracking.py           abre em tela cheia
  python hand_tracking.py --janela  abre em janela (redimensionável)

Teclas: S foto em capturas/ depois de 3 s, R liga/desliga a gravação com áudio
do microfone, F alterna tela cheia/janela, Q ou ESC fecha (o X também fecha).
"""
import argparse
import time
import traceback

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

from portal_app.camera import Exposure, Slider
from portal_app.capture import Recorder, Snapshot
from portal_app.config import ERROR_LOG, MODEL_PATH
from portal_app.filters import FILTERS
from portal_app.gestures import HandSmoother, HoldToggle, PinkyTrigger, Shuffle, is_fist, is_thumbs_up
from portal_app.portal import Portal, apply_filter, draw_edges, opening, sorted_hands
from portal_app.ui import Display, draw_hand


def log_error(text):
    with ERROR_LOG.open("a", encoding="utf-8") as f:
        f.write(time.strftime("\n=== %Y-%m-%d %H:%M:%S ===\n") + text)


def main(windowed=False):
    if not MODEL_PATH.exists():
        raise SystemExit(f"Modelo não encontrado: {MODEL_PATH}")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise SystemExit("Não consegui abrir a câmera.")
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3)  # tolerante: mão de lado e dedos cobertos

    display = Display(windowed)
    exposure, slider = Exposure(cap), Slider()
    portal, smoother, shuffle = Portal(), HandSmoother(), Shuffle()
    portal_toggle, mode_toggle = HoldToggle(), HoldToggle()  # joinha / dois punhos
    pinky_right, pinky_left = PinkyTrigger(), PinkyTrigger()
    snapshot, recorder = Snapshot(), Recorder()
    mode, filter_idx, dragging = 4, 0, False  # modo 4 pontas ou 5 dedos
    start = prev = time.monotonic()
    last_ts, read_fails = -1, 0

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:  # o driver às vezes perde um quadro: só desiste após ~1 s
                read_fails += 1
                if read_fails > 30:
                    log_error("A câmera parou de enviar imagens por mais de 1 s; o app foi fechado.\n")
                    break
                cv2.waitKey(30)
                continue
            read_fails = 0
            frame = exposure.apply(cv2.flip(frame, 1))  # espelho + luminosidade
            fh, fw = frame.shape[:2]
            now = time.monotonic()
            last_ts = max(last_ts + 1, int((now - start) * 1000))  # o MediaPipe exige tempo crescente
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, last_ts)
            hands = smoother.update(result.hand_landmarks, fw, fh, now - prev)  # sem tremor

            # Barra de luz: a pinça arrasta; ao soltar, ajusta a exposição da câmera
            pos = slider.update(hands, fw, fh)
            if pos is not None:
                exposure.set_pos(exposure.pos * 0.5 + pos * 0.5)  # suaviza o arraste
            elif dragging:
                exposure.commit()
            dragging = pos is not None

            # Joinha liga/desliga o portal; dois punhos (sem joinha) trocam o modo
            if portal_toggle.update(not dragging and any(is_thumbs_up(lm, fw, fh) for lm in hands)) \
                    and not portal_toggle.on:
                portal.close()
            fists = len(hands) == 2 and all(is_fist(lm, fw, fh) and not is_thumbs_up(lm, fw, fh) for lm in hands)
            if mode_toggle.update(fists and not dragging):
                mode = 5 if mode == 4 else 4
                portal.order = None

            if portal_toggle.on:
                portal.update(*opening(hands, mode, fw, fh), fw, fh, now - prev)
            else:
                portal.update(None, [], False, False, fw, fh, now - prev)

            # Troca de filtro (portal aberto): mindinho direito avança, esquerdo
            # volta, polegar no mindinho embaralha. Com duas mãos, a direita é a
            # mais à direita na tela; com uma, vale o rótulo do MediaPipe.
            right = left = None
            if portal.active and len(hands) == 2:
                left, right = sorted_hands(hands)
            elif portal.active and len(hands) == 1 and result.handedness:  # vazio se a mão está segurada
                if result.handedness[0][0].category_name == "Right":
                    right = hands[0]
                else:
                    left = hands[0]
            step = (pinky_right.update(right, fw, fh, now) - pinky_left.update(left, fw, fh, now)
                    + shuffle.update(hands, fw, fh, portal.active, now))
            filter_idx = (filter_idx + step) % len(FILTERS)

            # Filtros (com 2 portais, cada um calcula sobre a imagem original)
            polys = portal.polygons(fw, fh, mode)
            src = frame.copy() if len(polys) > 1 else None
            for poly, slot in polys:
                apply_filter(frame, poly, FILTERS[(filter_idx + slot) % len(FILTERS)], src)

            view = display.compose(frame)
            draw_edges(view, polys, fw, fh)
            for lm in hands:
                draw_hand(view, lm)
            slider.draw(view, exposure.pos)
            if recorder.on:
                recorder.write(now, view)  # grava sem os indicadores e sem o flash
            snapshot.update(view, now)     # a foto também sai sem eles
            if recorder.on:
                recorder.draw_dot(view, now)
            snapshot.draw_flash(view, now)
            prev = now

            key = display.show()
            if key in (ord("q"), 27) or display.closed():
                break
            if key == ord("s"):
                snapshot.request(now)
            elif key == ord("r"):
                recorder.toggle(now, view)
            elif key == ord("f"):
                display.toggle_fullscreen()

    recorder.end()  # fecha o arquivo mesmo se sair gravando
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rastreamento de mão com portal ativado por gesto.")
    parser.add_argument("--janela", action="store_true", help="abre em janela em vez de tela cheia")
    try:
        main(windowed=parser.parse_args().janela)
    except Exception:
        log_error(traceback.format_exc())  # se o app cair, o erro completo fica em erros.log
        print(f"O app parou por um erro; detalhes em {ERROR_LOG}")
        raise
