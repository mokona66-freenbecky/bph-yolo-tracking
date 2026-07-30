"""
INTERFAZ WEB — DESPLIEGUE BPH-YOLO (Fase 2)
==============================================
App web mínima, enfocada SOLO en despliegue/detección (no incluye
entrenamiento, a diferencia de la app completa de bph-yolo-main). Desde el
navegador —incluido el navegador de un celular, para poder usar su
cámara— permite:

  1. Elegir cuál de los tres modelos BPH ya entrenados usar
     (YOLOv8-s, YOLO11-m, YOLO26-m).
  2. Activar detección EN VIVO pidiendo acceso a la cámara del dispositivo
     que abre la página (no la cámara del servidor) vía WebSocket: el
     navegador manda los frames capturados y el servidor corre el
     trackeo de personas + detección BPH + asociación sobre cada uno,
     devolviendo las cajas para dibujar y disparando la alerta sonora
     del lado del servidor ante un incumplimiento crítico.
  3. O bien subir un video ya grabado (Fase 1) para procesarlo en el
     servidor, con descarga del video anotado y de los reportes por
     persona al terminar.

Autores: María de la Luz López González, Daniela Lara Martínez,
         Jocelyn Soria Lesso — Universidad de Guanajuato, 2026.
"""

import base64
import shutil
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, Form
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse

from classes_config import CLASS_BY_ID
from tracking_association import (
    procesar_frame, _dibujar_frame, resolver_dispositivo,
    actualizar_metrica_inocuidad, SEGUNDOS_ENTRE_ALERTAS_REPETIDAS,
)
from report_generator import generate_person_reports
from audio_alert import reproducir_alerta_critica

app = FastAPI(title="BPH-YOLO — Despliegue (Fase 2)")

MODELOS_DISPONIBLES = {
    "yolov8s": "models/lc_yolov8_s_100pct.pt",
    "yolo11m": "models/lc_yolo11_m_100pct.pt",
    "yolo26m": "models/lc_yolo26_m_100pct.pt",
}
TRACKER_CONFIG = "botsort_fixed_cam.yaml"

UPLOAD_DIR  = Path("uploads");  UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR  = Path("salidas");  OUTPUT_DIR.mkdir(exist_ok=True)
REPORTS_DIR = Path("reportes"); REPORTS_DIR.mkdir(exist_ok=True)

# ── Modelos en memoria (se cargan una sola vez, no en cada request) ──────
_device = None
_person_model = None
_bph_models_cache: dict[str, object] = {}


def _get_device() -> str:
    global _device
    if _device is None:
        import torch
        _device = resolver_dispositivo("auto", torch)
        print(f"[web_app] Dispositivo seleccionado: {_device.upper()}")
    return _device


def _get_person_model():
    global _person_model
    if _person_model is None:
        from ultralytics import YOLO
        _person_model = YOLO("yolo11n.pt")
        _person_model.to(_get_device())
    return _person_model


def _get_bph_model(model_key: str):
    """Carga (con caché) el modelo BPH pedido. Devuelve None si no existe
    el archivo -- en ese caso el llamador debe usar modo demo."""
    if model_key in _bph_models_cache:
        return _bph_models_cache[model_key]
    ruta = MODELOS_DISPONIBLES.get(model_key)
    if ruta is None or not Path(ruta).exists():
        return None
    from ultralytics import YOLO
    modelo = YOLO(ruta)
    modelo.to(_get_device())
    _bph_models_cache[model_key] = modelo
    return modelo


# ──────────────────────────────────────────────────────────────────────────
# Página principal
# ──────────────────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    return Path("templates/index.html").read_text(encoding="utf-8")


@app.get("/api/models")
async def api_models():
    """Qué modelos están disponibles (archivo .pt presente) -- el HTML usa
    esto para deshabilitar en el selector los que falten."""
    return {clave: Path(ruta).exists() for clave, ruta in MODELOS_DISPONIBLES.items()}


# ──────────────────────────────────────────────────────────────────────────
# Modo 1 — Subir un video grabado (Fase 1)
# ──────────────────────────────────────────────────────────────────────────

# job_id -> {status, progress, output, reports, error}
_jobs: dict[str, dict] = {}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...), model: str = Form("yolov8s")):
    job_id = uuid.uuid4().hex[:10]
    input_path = UPLOAD_DIR / f"{job_id}_{file.filename}"
    with open(input_path, "wb") as f_out:
        shutil.copyfileobj(file.file, f_out)

    _jobs[job_id] = {"status": "processing", "progress": 0.0, "output": None, "reports": [], "error": None}
    threading.Thread(target=_run_upload_job, args=(job_id, str(input_path), model), daemon=True).start()
    return {"job_id": job_id}


def _run_upload_job(job_id: str, input_path: str, model_key: str) -> None:
    """Corre en un hilo aparte -- procesa el video completo con el pipeline
    de tracking_association.py y deja el resultado listo para descargar."""
    job = _jobs[job_id]
    try:
        person_model = _get_person_model()
        bph_model = _get_bph_model(model_key)
        demo_mode = bph_model is None
        device = _get_device()

        cap = cv2.VideoCapture(input_path)
        ancho = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        alto = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

        output_path = OUTPUT_DIR / f"{job_id}_resultado.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(output_path), fourcc, fps, (ancho, alto))

        eventos_por_persona: dict[int, list[dict]] = {}
        contadores_inocuidad = {"total": 0, "violaciones": 0}
        frame_count = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame_count += 1

            personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs, ids_asignados = procesar_frame(
                frame, person_model, bph_model, TRACKER_CONFIG, device, demo_mode, ancho, alto,
            )
            for caja, id_clase, conf, pid in zip(bph_cajas, bph_clases, bph_confs, ids_asignados):
                if pid is None:
                    continue
                eventos_por_persona.setdefault(int(pid), []).append(
                    {"class_id": int(id_clase), "frame": frame_count, "conf": float(conf)}
                )

            inocuidad_pct, momento_critico = actualizar_metrica_inocuidad(bph_clases, contadores_inocuidad)

            nombres_clases = bph_model.names if bph_model is not None else CLASS_BY_ID
            _dibujar_frame(
                frame, personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs,
                ids_asignados, nombres_clases, frame_count, total_frames,
                len(personas_ids), len(eventos_por_persona), demo_mode, False,
                inocuidad_pct=inocuidad_pct, momento_critico=momento_critico,
            )
            out.write(frame)
            job["progress"] = round(frame_count / total_frames * 100, 1)

        cap.release()
        out.release()

        rutas_reportes = generate_person_reports(
            eventos_por_persona, output_dir=str(REPORTS_DIR / job_id), video_source=input_path,
        )

        job["status"] = "done"
        job["output"] = str(output_path)
        job["reports"] = [Path(r).name for r in rutas_reportes]
        job["job_id"] = job_id

    except Exception as e:
        job["status"] = "error"
        job["error"] = str(e)


@app.get("/api/status/{job_id}")
async def api_status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        return JSONResponse({"error": "job no encontrado"}, status_code=404)
    return job


@app.get("/api/download/video/{job_id}")
async def api_download_video(job_id: str):
    job = _jobs.get(job_id)
    if not job or not job.get("output"):
        return JSONResponse({"error": "video no disponible"}, status_code=404)
    return FileResponse(job["output"], filename=f"bph_resultado_{job_id}.mp4")


@app.get("/api/download/reporte/{job_id}/{filename}")
async def api_download_reporte(job_id: str, filename: str):
    ruta = REPORTS_DIR / job_id / filename
    if not ruta.exists():
        return JSONResponse({"error": "reporte no encontrado"}, status_code=404)
    return FileResponse(str(ruta), filename=filename)


# ──────────────────────────────────────────────────────────────────────────
# Modo 2 — Cámara en vivo del navegador (PC o celular) vía WebSocket
# ──────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket):
    """
    Protocolo:
      Navegador → Servidor: {"type":"start", "model":"yolov8s", "muted": bool}
                             {"type":"frame", "data":"data:image/jpeg;base64,..."}
                             {"type":"mute", "muted": bool}
                             {"type":"stop"}
      Servidor → Navegador: {"type":"started", "model_ready": bool}
                             {"type":"detections", "detections":[...], "persons":[...], "stats":{...}}
                             {"type":"stopped", "reports":[...]}

    La alerta sonora ante un incumplimiento crítico suena en la máquina
    donde corre ESTE SERVIDOR (no en el celular que manda el video) --
    apropiado para el caso de uso de un supervisor viendo el panel en su
    propia computadora mientras el video viene de otra cámara. Por eso el
    silenciado ("mute") también se controla desde ese mismo panel: el
    navegador manda su preferencia y el servidor deja de reproducir el
    audio (pero sigue detectando y marcando el momento crítico en pantalla)
    hasta que se vuelva a activar.
    """
    await websocket.accept()
    person_model = _get_person_model()
    device = _get_device()

    bph_model = None
    demo_mode = True
    eventos_por_persona: dict[int, list[dict]] = {}
    ultima_alerta: dict[tuple, float] = {}
    contadores_inocuidad = {"total": 0, "violaciones": 0}
    audio_activo = True
    frame_count = 0
    t_inicio = time.time()

    try:
        while True:
            msg = await websocket.receive_json()
            mtype = msg.get("type")

            if mtype == "start":
                model_key = msg.get("model", "yolov8s")
                bph_model = _get_bph_model(model_key)
                demo_mode = bph_model is None
                audio_activo = not msg.get("muted", False)
                await websocket.send_json({"type": "started", "model_ready": bph_model is not None})

            elif mtype == "mute":
                audio_activo = not msg.get("muted", False)

            elif mtype == "frame":
                raw = msg.get("data", "")
                if "," in raw:
                    raw = raw.split(",", 1)[1]
                try:
                    frame_bytes = base64.b64decode(raw)
                    arr = np.frombuffer(frame_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                except Exception:
                    continue
                if frame is None:
                    continue

                frame_count += 1
                alto, ancho = frame.shape[:2]
                segundos_transcurridos = time.time() - t_inicio

                personas_cajas, personas_ids, bph_cajas, bph_clases, bph_confs, ids_asignados = procesar_frame(
                    frame, person_model, bph_model, TRACKER_CONFIG, device, demo_mode, ancho, alto,
                )

                detecciones_salida = []
                for caja, id_clase, conf, pid in zip(bph_cajas, bph_clases, bph_confs, ids_asignados):
                    cls = CLASS_BY_ID.get(int(id_clase))
                    if cls is None:
                        continue
                    x1, y1, x2, y2 = caja
                    detecciones_salida.append({
                        # float() explicito -- x1..y2 vienen de un array de NumPy (float32),
                        # que json.dumps no sabe serializar directamente
                        "bbox_norm": [float(x1 / ancho), float(y1 / alto), float(x2 / ancho), float(y2 / alto)],
                        "display_name": cls.display_name,
                        "confidence": float(conf),
                        "is_violation": cls.is_violation,
                        "is_critical": cls.critical,
                        "color": cls.color,
                        "track_id": int(pid) if pid is not None else None,
                    })
                    if pid is not None:
                        eventos_por_persona.setdefault(int(pid), []).append(
                            {"class_id": int(id_clase), "frame": frame_count, "conf": float(conf)}
                        )
                        if cls.critical:
                            clave = (int(pid), int(id_clase))
                            if segundos_transcurridos - ultima_alerta.get(clave, -999.0) >= SEGUNDOS_ENTRE_ALERTAS_REPETIDAS:
                                if audio_activo:
                                    reproducir_alerta_critica()
                                ultima_alerta[clave] = segundos_transcurridos

                inocuidad_pct, momento_critico = actualizar_metrica_inocuidad(bph_clases, contadores_inocuidad)

                personas_salida = [
                    {
                        "bbox_norm": [float(px1 / ancho), float(py1 / alto), float(px2 / ancho), float(py2 / alto)],
                        "track_id": int(pid),
                    }
                    for (px1, py1, px2, py2), pid in zip(personas_cajas, personas_ids)
                ]

                await websocket.send_json({
                    "type": "detections",
                    "detections": detecciones_salida,
                    "persons": personas_salida,
                    "stats": {
                        "frames": frame_count,
                        "active_tracks": len(personas_ids),
                        "total_tracks": len(eventos_por_persona),
                        "demo_mode": demo_mode,
                        "inocuidad_pct": inocuidad_pct,
                        "momento_critico": momento_critico,
                        "audio_activo": audio_activo,
                    },
                })

            elif mtype == "stop":
                rutas_reportes = []
                if eventos_por_persona:
                    job_id = uuid.uuid4().hex[:10]
                    rutas = generate_person_reports(
                        eventos_por_persona, output_dir=str(REPORTS_DIR / job_id),
                        video_source="Cámara en vivo",
                    )
                    rutas_reportes = [Path(r).name for r in rutas]
                await websocket.send_json({"type": "stopped", "reports": rutas_reportes})
                break

    except WebSocketDisconnect:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
