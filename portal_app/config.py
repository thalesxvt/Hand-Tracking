"""Caminhos e constantes compartilhadas."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "hand_landmarker.task"
CAPTURES = ROOT / "capturas"   # fotos (S) e gravações (R)
ERROR_LOG = ROOT / "erros.log"

WINDOW = "Rastreamento de mao"
WINDOW_SIZE = (1024, 768)      # tamanho inicial no modo janela (4:3)
SHIFT = 4                      # bits de subpixel no desenho (1/16 de pixel)
WHITE = (255, 255, 255)
