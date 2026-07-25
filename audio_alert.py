"""
ALERTA SONORA — SISTEMA BPH-YOLO (Fase 2)
============================================
Reproduce un clip de audio (`esta-mal-en-algo.mp3`) cuando se detecta un
incumplimiento CRÍTICO (según `classes_config.CRITICAL_IDS`) durante la
validación en tiempo real (cámara en vivo).

Por ahora el proyecto se enfoca solo en Windows (ver alcance acordado), así
que se usa la interfaz MCI de `winmm.dll` vía `ctypes` — es parte del propio
Windows, soporta MP3 directamente (a diferencia de `winsound`, que solo
reproduce archivos WAV) y no agrega ninguna dependencia externa. La
reproducción es asíncrona: no bloquea el procesamiento de frames mientras
suena. En cualquier otro sistema operativo se degrada de forma segura,
imprimiendo un aviso en consola en vez de fallar — el soporte de sonido
multiplataforma se abordará junto con el despliegue en macOS.
"""

import ctypes
import os
import sys
import threading

RUTA_AUDIO_ALERTA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "esta-mal-en-algo.mp3")

_ES_WINDOWS = sys.platform.startswith("win")
_ALIAS_MCI = "alerta_bph_critica"
_lock = threading.Lock()


def _reproducir_mp3_windows(ruta: str) -> None:
    """Reproduce un MP3 usando MCI (winmm.dll), sin bloquear. Cierra
    cualquier reproducción anterior con el mismo alias antes de re-abrir,
    para que una alerta nueva no choque con una que ya estaba sonando."""
    winmm = ctypes.windll.winmm
    with _lock:
        # Cerrar una reproduccion previa (si la habia) antes de abrir de nuevo
        winmm.mciSendStringW(f"close {_ALIAS_MCI}", None, 0, None)
        comando_abrir = f'open "{ruta}" type mpegvideo alias {_ALIAS_MCI}'
        if winmm.mciSendStringW(comando_abrir, None, 0, None) != 0:
            print(f"[ALERTA] No se pudo abrir el audio de alerta ({ruta}).")
            return
        winmm.mciSendStringW(f"play {_ALIAS_MCI}", None, 0, None)


def reproducir_alerta_critica() -> None:
    """Punto de entrada público: dispara la alerta sonora en un hilo aparte
    para no bloquear el procesamiento de frames en curso."""
    if not _ES_WINDOWS:
        print("[ALERTA] Incumplimiento crítico detectado (sonido no disponible en este SO).")
        return
    if not os.path.exists(RUTA_AUDIO_ALERTA):
        print(f"[ALERTA] Incumplimiento crítico detectado, pero no se encontró el audio en {RUTA_AUDIO_ALERTA}.")
        return
    threading.Thread(target=_reproducir_mp3_windows, args=(RUTA_AUDIO_ALERTA,), daemon=True).start()
