# Hand Tracking

Rastreamento de mãos em tempo real pela webcam, com **portais controlados por gestos**: você forma um retângulo com os dedos e a imagem dentro dele ganha um filtro (térmico, glitch, cartoon, desenho a lápis e outros).

Feito em Python com [MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) e [OpenCV](https://opencv.org/).

## Recursos

- Rastreamento de até duas mãos, com suavização para o esqueleto não tremer
- Portais que seguem a ponta dos dedos, em dois modos (4 pontas ou 5 dedos)
- 11 filtros: duotone, térmico, desenho, pixelado, glitch, negativo, canal vermelho, bordas, desfoque, cartoon e onda arco-íris
- Ajuste de luminosidade da câmera com um gesto de pinça
- Foto com contagem regressiva e gravação de vídeo com áudio do microfone

## Requisitos

- Python 3.10 ou mais novo (testado no 3.12)
- Uma webcam
- Windows (recomendado). A tela cheia usa a API do Windows para detectar a resolução; em outros sistemas o app abre em 1280x720.
- [ffmpeg](https://ffmpeg.org/download.html) no PATH (opcional): junta vídeo e áudio num MP4. Sem ele, a gravação sai só com o vídeo.

## Instalação

```bash
git clone https://github.com/thalesxvt/Hand-Tracking.git
cd Hand-Tracking
python -m venv .venv
.venv\Scripts\activate        # no Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

O modelo de mãos do MediaPipe (`hand_landmarker.task`) já vem no repositório.

## Como usar

```bash
python hand_tracking.py           # tela cheia
python hand_tracking.py --janela  # em janela redimensionável
```

### Gestos

| Gesto | O que faz |
|---|---|
| 👍 Joinha (segurar) | Liga ou desliga os portais. O app começa com eles desligados. |
| "L" com polegar e indicador nas duas mãos | Abre um portal entre as pontas dos polegares e indicadores (modo 4 pontas) |
| Duas mãos abertas | Abre dois portais, cada um com um filtro (modo 5 dedos) |
| Uma mão aberta | Abre um portal entre as 5 pontas dos dedos |
| Dois punhos fechados | Alterna entre o modo 4 pontas e o modo 5 dedos |
| Dobrar o mindinho direito | Próximo filtro |
| Dobrar o mindinho esquerdo | Filtro anterior |
| Encostar o polegar no mindinho | Passa os filtros rápido |
| Pinça na barra do canto direito | Arrasta para cima (mais claro) ou para baixo (mais escuro) |

### Teclas

| Tecla | O que faz |
|---|---|
| `S` | Tira uma foto depois de 3 segundos |
| `R` | Começa ou para a gravação (vídeo + áudio do microfone) |
| `F` | Alterna entre tela cheia e janela |
| `Q` ou `Esc` | Fecha o app |

Fotos e gravações ficam na pasta `capturas/`. Se o app cair, o erro completo é salvo em `erros.log`.

## Estrutura

```
hand_tracking.py        laço principal: câmera, detecção e gestos
hand_landmarker.task    modelo de mãos do MediaPipe
portal_app/
  config.py             caminhos e constantes
  gestures.py           reconhecimento de gestos e suavização das mãos
  portal.py             formação e desenho dos portais
  filters.py            filtros aplicados dentro do portal
  camera.py             exposição da câmera e barra de luminosidade
  capture.py            foto e gravação com áudio
  ui.py                 janela, tela cheia e desenho do esqueleto
```
