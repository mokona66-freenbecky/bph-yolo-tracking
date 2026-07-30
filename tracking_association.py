"""
TRACKEO DE PERSONAS + ASOCIACIÓN DE INCUMPLIMIENTOS — SISTEMA BPH-YOLO (Fase 2)
=================================================================================
Corre dos modelos por frame:
  1. Un modelo COCO preentrenado sin modificar (`yolo11n.pt`, clase 0 = persona)
     con BoT-SORT (`model.track(..., persist=True)`) para obtener un `track_id`
     estable por persona física en cuadro.
  2. El modelo BPH entrenado (17 clases de cumplimiento/incumplimiento de
     inocuidad), corrido como detección simple (sin tracking propio).

Cada detección BPH se asocia a la persona-track cuya caja la contiene (o, si
ninguna la contiene, a la de mayor IoU) — excepto las clases de superficie/
entorno (superficie limpia, superficie contaminada, derrame, contaminación
cruzada), que nunca se asignan a una persona porque no tiene sentido
geométrico forzarlas a un cuerpo.

Este script soporta tres formas de uso:
  - Video grabado (`--video ruta.mp4`) — Fase 1, sin presión de latencia.
  - Cámara web en vivo (`--video webcam`) — valida el mismo pipeline en
    condiciones de Fase 2, con alerta sonora ante incumplimientos críticos.
  - Comparación de arquitecturas (`--bph_model all`) — corre el mismo video
    con los tres modelos BPH ya entrenados (YOLOv8-s, YOLO11-m, YOLO26-m) y
    genera una salida por cada uno, para comparar cuál identifica mejor.

Al terminar (video completo, o Ctrl+C en cámara en vivo), genera un reporte
de texto por cada persona detectada con sus incumplimientos, nivel de
riesgo y acción correctiva recomendada (ver `report_generator.py`).

Autores: María de la Luz López González, Daniela Lara Martínez,
         Jocelyn Soria Lesso — Universidad de Guanajuato, 2026.
"""

import os
import sys
import time
import argparse
import urllib.request
import cv2
import numpy as np

from classes_config import CLASS_BY_ID, CRITICAL_IDS, VIOLATION_IDS
from report_generator import generate_person_reports
from audio_alert import reproducir_alerta_critica

# Nombres internos (classes_config.py) de las clases de superficie/entorno --
# no tiene sentido geometrico asociarlas a una persona (no "pertenecen" a
# nadie en particular), asi que nunca se les asigna un track_id.
NOMBRES_CLASES_ENTORNO = {
    "superficie_limpia", "superficie_contaminada", "derrame", "contaminacion_cruzada",
}

# Modelos ya entrenados y comparados en el proyecto de origen (bph-yolo-main,
# experimento A4) -- usados por el modo de comparacion `--bph_model all`.
MODELOS_DISPONIBLES = {
    "yolov8s": "models/lc_yolov8_s_100pct.pt",
    "yolo11m": "models/lc_yolo11_m_100pct.pt",
    "yolo26m": "models/lc_yolo26_m_100pct.pt",
}

# Cada cuantos segundos, como maximo, se permite repetir la alerta sonora
# para la MISMA persona + MISMA clase critica -- se repite mientras la
# persona no corrija el incumplimiento (deja de detectarse esa clase) o
# termine el video/la deteccion.
SEGUNDOS_ENTRE_ALERTAS_REPETIDAS = 20.0


def color_por_track_id(track_id):
    """Genera un color consistente (siempre el mismo para el mismo track_id),
    para que la caja y la etiqueta de una persona se vean del mismo color en
    todos los frames donde aparece."""
    if track_id is None:
        return (128, 128, 128)  # gris para detecciones sin persona asociada
    estado = np.random.RandomState(int(track_id))
    return tuple(int(c) for c in estado.randint(50, 220, size=3))


def calcular_iou(caja1, caja2):
    """Intersección sobre Unión (IoU) de dos cajas [x1, y1, x2, y2]."""
    xb1, yb1, xb2, yb2 = caja1
    xp1, yp1, xp2, yp2 = caja2

    xi1, yi1 = max(xb1, xp1), max(yb1, yp1)
    xi2, yi2 = min(xb2, xp2), min(yb2, yp2)
    area_interseccion = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)

    area_bph = (xb2 - xb1) * (yb2 - yb1)
    area_persona = (xp2 - xp1) * (yp2 - yp1)
    area_union = area_bph + area_persona - area_interseccion

    return area_interseccion / area_union if area_union > 0 else 0.0


def asociar_detecciones_a_personas(bph_cajas, bph_clases, nombres_por_id, personas_cajas, personas_ids):
    """
    Asigna cada detección BPH a la persona-track más probable.

    Regla de asociación (documentada en la metodología del proyecto):
      1. Las clases de entorno/superficie nunca se asignan a nadie.
      2. Se prioriza la persona cuya caja CONTIENE el centro de la caja BPH,
         y entre varias candidatas, la de mayor porcentaje de solapamiento.
      3. Si ninguna persona contiene el centro, se usa la de mayor IoU
         (con un umbral mínimo de 0.05 para descartar solapamientos casuales).
    """
    ids_asignados = []

    for caja, id_clase in zip(bph_cajas, bph_clases):
        nombre_clase = nombres_por_id.get(id_clase, "").lower().strip()

        if nombre_clase in NOMBRES_CLASES_ENTORNO:
            ids_asignados.append(None)
            continue

        xb1, yb1, xb2, yb2 = caja
        xc, yc = (xb1 + xb2) / 2.0, (yb1 + yb2) / 2.0

        # Primer intento: personas cuya caja contiene el centro de la deteccion BPH
        candidatas = []
        for idx, caja_persona in enumerate(personas_cajas):
            xp1, yp1, xp2, yp2 = caja_persona
            if xp1 <= xc <= xp2 and yp1 <= yc <= yp2:
                xi1, yi1 = max(xb1, xp1), max(yb1, yp1)
                xi2, yi2 = min(xb2, xp2), min(yb2, yp2)
                interseccion = max(0.0, xi2 - xi1) * max(0.0, yi2 - yi1)
                area_bph = (xb2 - xb1) * (yb2 - yb1)
                porcentaje_solape = interseccion / area_bph if area_bph > 0 else 0.0
                candidatas.append((idx, porcentaje_solape))

        if candidatas:
            mejor_idx, _ = max(candidatas, key=lambda x: x[1])
        else:
            # Segundo intento: persona con mayor IoU (con umbral minimo)
            mejor_idx, mejor_iou = -1, 0.0
            for idx, caja_persona in enumerate(personas_cajas):
                iou = calcular_iou(caja, caja_persona)
                if iou > mejor_iou:
                    mejor_iou, mejor_idx = iou, idx
            if mejor_idx != -1 and mejor_iou < 0.05:
                mejor_idx = -1

        ids_asignados.append(personas_ids[mejor_idx] if mejor_idx != -1 else None)

    return ids_asignados


def actualizar_metrica_inocuidad(bph_clases, contadores: dict) -> tuple:
    """Acumula, sobre `contadores` (dict mutable con llaves 'total' y
    'violaciones' que el llamador conserva entre frames), las detecciones
    BPH del frame actual y devuelve:
      - inocuidad_pct: % acumulado de detecciones que NO son incumplimiento
        (100.0 si todavía no hay ninguna detección).
      - momento_critico: True si en ESTE frame (no acumulado) aparece
        alguna clase crítica -- se usa para marcar el frame como riesgo
        inminente, a diferencia del índice acumulado que resume la sesión.

    Compartida entre el modo CLI (`procesar_video`) y la app web
    (`web_app.py`, tanto para video subido como cámara en vivo) para que
    el criterio de "inocuidad" no diverja entre los tres flujos.
    """
    momento_critico = False
    for id_clase in bph_clases:
        id_clase = int(id_clase)
        contadores["total"] += 1
        if id_clase in VIOLATION_IDS:
            contadores["violaciones"] += 1
        if id_clase in CRITICAL_IDS:
            momento_critico = True

    total = contadores["total"]
    inocuidad_pct = (
        round((1 - contadores["violaciones"] / total) * 100, 1) if total > 0 else 100.0
    )
    return inocuidad_pct, momento_critico


def descargar_video_de_prueba():
    """Descarga un video de ejemplo (personas caminando) si no se indicó
    ninguno — solo para poder probar el script sin material propio."""
    ruta_muestra = "sample_people.mp4"
    if not os.path.exists(ruta_muestra):
        print("No se encontró un video de muestra. Descargando uno de prueba...")
        url = "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/people-detection.mp4"
        try:
            urllib.request.urlretrieve(url, ruta_muestra)
            print(f"Video de prueba descargado en: {ruta_muestra}")
        except Exception as e:
            print(f"No se pudo descargar el video de prueba: {e}")
            sys.exit(1)
    return ruta_muestra


def resolver_dispositivo(device_arg: str, torch_module) -> str:
    """Selecciona el dispositivo de cómputo. La GPU es OPCIONAL: se usa
    automáticamente si hay una NVIDIA disponible, pero el script funciona
    igual en CPU si no la hay o si el usuario prefiere no encenderla."""
    cuda_disponible = torch_module.cuda.is_available()
    if device_arg.lower() == "auto":
        return "cuda" if cuda_disponible else "cpu"
    device = device_arg.lower()
    if device == "cuda" and not cuda_disponible:
        print("[AVISO] Se pidió CUDA pero no hay GPU NVIDIA disponible. Usando CPU.")
        return "cpu"
    return device


def procesar_frame(frame, person_model, bph_model, tracker_config, device, demo_mode, ancho, alto):
    """
    Corre un solo frame por el pipeline completo: trackeo de personas
    (BoT-SORT) + detección BPH + asociación. Factorizado como función
    independiente para que tanto el procesamiento de video por archivo
    (`procesar_video`, más abajo) como el modo web en vivo (`web_app.py`,
    vía WebSocket con la cámara del navegador/celular) compartan
    exactamente la misma lógica, sin duplicar código.

    Devuelve (personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs, ids_asignados).
    """
    resultados_personas = person_model.track(
        source=frame, persist=True, tracker=tracker_config,
        classes=0, device=device, verbose=False,
    )
    personas_cajas, personas_ids = [], []
    if len(resultados_personas) > 0 and resultados_personas[0].boxes is not None:
        cajas_obj = resultados_personas[0].boxes
        if cajas_obj.id is not None:
            personas_cajas = cajas_obj.xyxy.cpu().numpy()
            personas_ids = cajas_obj.id.cpu().numpy().astype(int)

    bph_cajas, bph_clases, bph_confs = [], [], []
    if demo_mode:
        bph_cajas, bph_clases, bph_confs = _detecciones_simuladas(personas_ids, personas_cajas, ancho, alto)
    else:
        resultados_bph = bph_model(frame, device=device, verbose=False)
        if len(resultados_bph) > 0 and resultados_bph[0].boxes is not None:
            bph_cajas = resultados_bph[0].boxes.xyxy.cpu().numpy()
            bph_clases = resultados_bph[0].boxes.cls.cpu().numpy().astype(int)
            bph_confs = resultados_bph[0].boxes.conf.cpu().numpy()

    nombres_clases = bph_model.names if bph_model is not None else CLASS_BY_ID
    ids_asignados = asociar_detecciones_a_personas(
        bph_cajas, bph_clases, nombres_clases, personas_cajas, personas_ids,
    )
    return personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs, ids_asignados


def procesar_video(
    video_source: str,
    bph_model_path: str,
    output_path: str,
    tracker_config: str,
    device: str,
    person_model,
    bph_model,
    demo_mode: bool,
    mostrar_ventana: bool,
    es_camara_en_vivo: bool,
    reportes_dir: str,
) -> None:
    """Procesa un video (archivo o cámara en vivo) de principio a fin:
    trackeo de personas, detección BPH, asociación, visualización, alerta
    sonora (solo en cámara en vivo) y generación final de reportes por
    persona. Reutilizable tanto para un solo modelo como, llamado varias
    veces, para el modo de comparación de arquitecturas."""

    nombres_clases = bph_model.names if bph_model is not None else CLASS_BY_ID

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        print(f"[ERROR] No se pudo abrir la fuente de video: {video_source}")
        sys.exit(1)

    ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0  # la webcam a veces reporta 0
    total_frames = 0 if es_camara_en_vivo else int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (ancho, alto))

    print(f"\nProcesando: {video_source}")
    print(f"Resolución: {ancho}x{alto} | FPS: {fps:.1f}"
          + (f" | Cuadros totales: {total_frames}" if not es_camara_en_vivo else " | Modo cámara en vivo (sin total de frames)"))
    print(f"Guardando salida en: {output_path}")
    print("Procesamiento iniciado. Presiona 'q' en la ventana (o Ctrl+C) para detener.\n")

    frame_count = 0
    t_inicio = time.time()

    tracks_historicos = set()

    # Eventos por persona, para el reporte final -- {track_id: [{class_id, frame, conf}, ...]}
    eventos_por_persona: dict[int, list[dict]] = {}
    # Ultima vez (segundos desde el inicio) que se avisó de esta (track_id, class_id) critica
    ultima_alerta: dict[tuple, float] = {}
    # Contadores acumulados para el índice de inocuidad (ver actualizar_metrica_inocuidad)
    contadores_inocuidad = {"total": 0, "violaciones": 0}
    # Alerta sonora activa por defecto; se puede silenciar en vivo con la tecla "M"
    # (solo tiene sentido con --show, que es donde hay ventana para capturar teclas)
    audio_activa = True

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            # --- PASOS A-C: trackeo + deteccion BPH + asociacion (factorizado) ---
            personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs, ids_asignados = procesar_frame(
                frame, person_model, bph_model, tracker_config, device, demo_mode, ancho, alto,
            )

            for pid in personas_ids:
                tracks_historicos.add(pid)

            # --- PASO D: acumular eventos por persona + alerta sonora ---
            segundos_transcurridos = frame_count / fps
            for caja, id_clase, conf, pid in zip(bph_cajas, bph_clases, bph_confs, ids_asignados):
                if pid is None:
                    continue
                eventos_por_persona.setdefault(int(pid), []).append({
                    "class_id": int(id_clase), "frame": frame_count, "conf": float(conf),
                })

                if int(id_clase) in CRITICAL_IDS:
                    clave = (int(pid), int(id_clase))
                    ultima_vez = ultima_alerta.get(clave, -999.0)
                    if segundos_transcurridos - ultima_vez >= SEGUNDOS_ENTRE_ALERTAS_REPETIDAS:
                        if audio_activa:
                            reproducir_alerta_critica()
                        ultima_alerta[clave] = segundos_transcurridos

            inocuidad_pct, momento_critico = actualizar_metrica_inocuidad(bph_clases, contadores_inocuidad)

            # --- PASO E: visualizacion ---
            _dibujar_frame(
                frame, personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs,
                ids_asignados, nombres_clases, frame_count, total_frames,
                len(personas_ids), len(tracks_historicos), demo_mode, es_camara_en_vivo,
                inocuidad_pct=inocuidad_pct, momento_critico=momento_critico, audio_activa=audio_activa,
            )

            out.write(frame)

            if mostrar_ventana:
                cv2.imshow("BPH-YOLO — Trackeo y asociación", frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla == ord("q"):
                    break
                elif tecla == ord("m"):
                    audio_activa = not audio_activa
                    print(f"[INFO] Alerta sonora {'activada' if audio_activa else 'silenciada'} (tecla M).")

            if frame_count % 30 == 0:
                elapsed = time.time() - t_inicio
                fps_calc = frame_count / elapsed
                if es_camara_en_vivo:
                    print(f"Procesados {frame_count} cuadros ({fps_calc:.1f} FPS)...")
                else:
                    print(f"Procesados {frame_count}/{total_frames} cuadros ({fps_calc:.1f} FPS)...")

    except KeyboardInterrupt:
        print("\n[INFO] Procesamiento interrumpido por el usuario.")

    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()

    elapsed = time.time() - t_inicio
    print("\n" + "=" * 60)
    print("TRACKEO COMPLETADO")
    print("=" * 60)
    print(f"Cuadros procesados:       {frame_count}")
    print(f"Tiempo total:             {elapsed:.2f} s")
    print(f"Rendimiento promedio:     {frame_count / elapsed:.2f} FPS" if elapsed > 0 else "")
    print(f"Personas únicas (tracks): {len(tracks_historicos)}")
    print(f"Video de salida:          {os.path.abspath(output_path)}")

    if eventos_por_persona:
        rutas_reportes = generate_person_reports(
            eventos_por_persona, output_dir=reportes_dir,
            video_source=video_source if not es_camara_en_vivo else "Cámara en vivo",
        )
        print(f"\nReportes por persona generados ({len(rutas_reportes)}):")
        for ruta in rutas_reportes:
            print(f"  - {ruta}")
    else:
        print("\nNo se generaron reportes por persona (sin incumplimientos/cumplimientos asociados).")
    print("=" * 60 + "\n")


def _detecciones_simuladas(personas_ids, personas_cajas, ancho, alto):
    """Genera detecciones BPH sintéticas (modo DEMO) para poder probar la
    lógica de asociación aunque no exista todavía un modelo BPH entrenado
    en la ruta indicada. No se usa cuando hay un modelo real disponible."""
    cajas, clases, confs = [], [], []
    for pid, caja_persona in zip(personas_ids, personas_cajas):
        px1, py1, px2, py2 = caja_persona
        pw, ph = px2 - px1, py2 - py1

        # Cofia simulada -- parte superior de la persona
        cajas.append([px1 + pw * 0.25, py1, px2 - pw * 0.25, py1 + ph * 0.15])
        clases.append(2)  # cofia (id real en classes_config.py)
        confs.append(0.88)

        # Guantes simulados -- lado izquierdo, a media altura
        cajas.append([px1 + pw * 0.1, py1 + ph * 0.5, px1 + pw * 0.3, py1 + ph * 0.6])
        clases.append(6)  # guantes
        confs.append(0.79)

    # Una superficie limpia simulada, en una esquina fija (para probar que
    # las clases de entorno nunca se asocian a una persona)
    cajas.append([ancho * 0.7, alto * 0.7, ancho * 0.9, alto * 0.9])
    clases.append(15)  # superficie_limpia
    confs.append(0.95)

    return np.array(cajas), np.array(clases), np.array(confs)


def _dibujar_frame(frame, personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs,
                    ids_asignados, nombres_clases, frame_count, total_frames,
                    n_activos, n_historicos, demo_mode, es_camara_en_vivo,
                    inocuidad_pct=None, momento_critico=False, audio_activa=True):
    """Dibuja las cajas de personas, las detecciones BPH y el HUD de estado
    sobre el frame (in-place).

    inocuidad_pct: índice acumulado de inocuidad (0-100, ver
      `actualizar_metrica_inocuidad`) a mostrar en el HUD, o None para
      omitirlo (p.ej. si el llamador no lo calcula).
    momento_critico: si True, se marca el frame completo (borde + banda de
      texto) como momento crítico de inocuidad -- se calcula por frame, no
      acumulado, para reflejar el riesgo EN ESE INSTANTE.
    audio_activa: si False, se indica en el HUD que la alerta sonora está
      silenciada (solo relevante donde puede sonar, ver `procesar_video`
      y `web_app.ws_live`)."""
    for caja_persona, pid in zip(personas_cajas, personas_ids):
        px1, py1, px2, py2 = map(int, caja_persona)
        color = color_por_track_id(pid)
        cv2.rectangle(frame, (px1, py1), (px2, py2), color, 2)
        cv2.putText(frame, f"Persona #{pid}", (px1, py1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    for caja, id_clase, conf, pid in zip(bph_cajas, bph_clases, bph_confs, ids_asignados):
        bx1, by1, bx2, by2 = map(int, caja)
        cls_obj = CLASS_BY_ID.get(int(id_clase))
        nombre_clase = cls_obj.display_name if cls_obj else nombres_clases.get(id_clase, f"Clase {id_clase}")

        if pid is not None:
            color = color_por_track_id(pid)
            etiqueta = f"{nombre_clase} (P#{pid}) {conf:.2f}"
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 1)
            cv2.putText(frame, etiqueta, (bx1, by2 + 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        else:
            es_entorno = cls_obj and cls_obj.name in NOMBRES_CLASES_ENTORNO
            if cls_obj and cls_obj.name == "superficie_limpia":
                color = (0, 255, 0)
            elif es_entorno:
                color = (0, 0, 255)
            else:
                color = (128, 128, 128)
            etiqueta = f"{nombre_clase} {conf:.2f}"
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(frame, etiqueta, (bx1, by1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    y_hud = 30
    texto_frame = f"Cuadro: {frame_count}" if es_camara_en_vivo else f"Cuadro: {frame_count}/{total_frames}"
    cv2.putText(frame, texto_frame, (10, y_hud), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    y_hud += 30
    cv2.putText(frame, f"Personas activas: {n_activos} | Total histórico: {n_historicos}",
                (10, y_hud), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    y_hud += 30

    if inocuidad_pct is not None:
        if inocuidad_pct >= 90:
            color_inocuidad = (0, 200, 0)
        elif inocuidad_pct >= 70:
            color_inocuidad = (0, 165, 255)
        else:
            color_inocuidad = (0, 0, 255)
        cv2.putText(frame, f"Indice de inocuidad: {inocuidad_pct:.1f}%", (10, y_hud),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color_inocuidad, 2)
        y_hud += 30

    if demo_mode:
        cv2.putText(frame, "MODO DEMO (BPH SIMULADO)", (10, y_hud),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        y_hud += 30
    if es_camara_en_vivo:
        cv2.putText(frame, "EN VIVO", (10, y_hud), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
        y_hud += 30
    if not audio_activa:
        cv2.putText(frame, "ALERTA SONORA SILENCIADA (tecla M)", (10, y_hud),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 0), 2)
        y_hud += 30

    if momento_critico:
        alto_frame, ancho_frame = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (ancho_frame - 1, alto_frame - 1), (0, 0, 255), 8)
        texto_critico = "MOMENTO CRITICO DE INOCUIDAD"
        (tw, th), _ = cv2.getTextSize(texto_critico, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(frame, (0, alto_frame - th - 20), (tw + 20, alto_frame), (0, 0, 255), -1)
        cv2.putText(frame, texto_critico, (10, alto_frame - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)


def main():
    parser = argparse.ArgumentParser(
        description="Trackeo de personas (BoT-SORT) + asociación de incumplimientos BPH — Fase 2",
    )
    parser.add_argument("--video", type=str, default="",
                        help="Ruta al video de entrada, o 'webcam' para cámara en vivo "
                             "(vacío = descarga un video de muestra)")
    parser.add_argument("--camera-index", type=int, default=0,
                        help="Índice de la cámara a usar cuando --video webcam (por defecto: 0)")
    parser.add_argument("--output", type=str, default="output_tracking.mp4",
                        help="Ruta del video de salida (default: output_tracking.mp4)")
    parser.add_argument("--reportes-dir", type=str, default="reportes",
                        help="Carpeta donde se guardan los reportes por persona (default: reportes/)")
    parser.add_argument("--bph_model", type=str, default="models/lc_yolov8_s_100pct.pt",
                        help="Ruta al modelo BPH, o 'all' para comparar los tres modelos ya "
                             "entrenados (yolov8s, yolo11m, yolo26m) generando una salida por cada uno")
    parser.add_argument("--device", type=str, default="auto",
                        help="Dispositivo de cómputo: 'auto' (usa GPU si hay disponible, si no CPU), "
                             "'cpu' o 'cuda'. La GPU es opcional, nunca obligatoria (default: auto)")
    parser.add_argument("--tracker", type=str, default="botsort_fixed_cam.yaml",
                        help="Config del tracker (default: botsort_fixed_cam.yaml — con "
                             "with_reid=True y gmc_method=none, ajustado para cámara fija de "
                             "laboratorio; usa 'botsort.yaml' para el config original de Ultralytics)")
    parser.add_argument("--show", action="store_true",
                        help="Mostrar la ventana de video mientras se procesa")
    parser.add_argument("--mock-bph", action="store_true",
                        help="Generar detecciones BPH simuladas (para probar la asociación sin un modelo real)")

    args = parser.parse_args()

    es_camara_en_vivo = args.video.strip().lower() == "webcam"
    video_source = args.camera_index if es_camara_en_vivo else (args.video or descargar_video_de_prueba())

    if not es_camara_en_vivo and not os.path.exists(str(video_source)):
        print(f"[ERROR] No se encontró el archivo de video: {video_source}")
        sys.exit(1)

    print("Cargando PyTorch y Ultralytics...")
    import torch
    from ultralytics import YOLO

    device = resolver_dispositivo(args.device, torch)
    print(f"Dispositivo seleccionado: {device.upper()}")

    print("Cargando modelo de trackeo de personas (yolo11n.pt, preentrenado en COCO)...")
    person_model = YOLO("yolo11n.pt")
    try:
        person_model.to(device)
        _ = person_model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False, device=device)
    except Exception as e:
        if device == "cuda":
            print(f"[AVISO] Falló la ejecución en CUDA ({e}). Usando CPU en su lugar.")
            device = "cpu"
            person_model.to(device)
        else:
            raise

    # Resolver que modelo(s) BPH correr: uno solo, o los tres para comparar
    if args.bph_model.strip().lower() == "all":
        modelos_a_correr = list(MODELOS_DISPONIBLES.items())
    else:
        modelos_a_correr = [(None, args.bph_model)]

    for etiqueta_modelo, ruta_modelo in modelos_a_correr:
        bph_model, demo_mode = None, False
        if os.path.exists(ruta_modelo):
            print(f"\nCargando modelo BPH: {ruta_modelo}")
            bph_model = YOLO(ruta_modelo)
            try:
                bph_model.to(device)
                _ = bph_model(np.zeros((640, 640, 3), dtype=np.uint8), verbose=False, device=device)
            except Exception as e:
                if device == "cuda":
                    print(f"[AVISO] Falló CUDA para el modelo BPH ({e}). Usando CPU.")
                    bph_model.to("cpu")
                else:
                    raise
        else:
            print(f"\n[AVISO] No se encontró el modelo BPH en {ruta_modelo}.")
            print("Corriendo en MODO DEMO: detecciones BPH simuladas sobre las personas trackeadas.")
            demo_mode = True

        if etiqueta_modelo is not None:
            base, ext = os.path.splitext(args.output)
            output_path = f"{base}_{etiqueta_modelo}{ext}"
            reportes_dir = os.path.join(args.reportes_dir, etiqueta_modelo)
        else:
            output_path = args.output
            reportes_dir = args.reportes_dir

        procesar_video(
            video_source=video_source, bph_model_path=ruta_modelo, output_path=output_path,
            tracker_config=args.tracker, device=device, person_model=person_model,
            bph_model=bph_model, demo_mode=demo_mode or args.mock_bph,
            mostrar_ventana=args.show, es_camara_en_vivo=es_camara_en_vivo,
            reportes_dir=reportes_dir,
        )


if __name__ == "__main__":
    main()
