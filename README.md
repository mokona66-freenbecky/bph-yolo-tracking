# BPH-YOLO — Trackeo y detección de inocuidad (Fase 2)

Sistema de visión por computadora que detecta, en video grabado o en cámara
en vivo, el cumplimiento e incumplimiento de Buenas Prácticas de Higiene
(BPH) en un laboratorio de alimentos, y da seguimiento (*tracking*) a cada
persona en cuadro para asociarle sus propios incumplimientos a lo largo del
tiempo.

Este repositorio es la etapa de **despliegue** del proyecto (solo
detección/trackeo, sin entrenamiento). Los detalles metodológicos del
entrenamiento de los modelos están en [`METHODOLOGY.md`](METHODOLOGY.md).

Autoras: María de la Luz López González, Daniela Lara Martínez, Jocelyn
Soria Lesso — Universidad de Guanajuato, 2026.

## Qué hace

1. **Trackea personas** en cada frame con un modelo COCO preentrenado
   (`yolo11n.pt`, clase "persona") corrido con **BoT-SORT + ReID**
   (`botsort_fixed_cam.yaml`), de forma que cada persona conserve su
   `track_id` aunque salga de cuadro y vuelva a entrar.
2. **Detecta 17 clases de inocuidad** (bata, cofia, cubrebocas, guantes,
   celular, joyería, comer/beber, contaminación cruzada, derrames,
   superficies limpias/contaminadas, etc.) con un modelo BPH entrenado por
   transferencia desde COCO — ver [`classes_config.py`](classes_config.py)
   para la definición completa de cada clase, su nivel de riesgo, base
   normativa (NOM-251-SSA1-2009, Codex Alimentarius, FDA 21 CFR 110) y
   acción correctiva recomendada.
3. **Asocia cada detección a la persona correspondiente** (por contención
   del centro de la caja o, en su defecto, por IoU) — las clases de
   entorno/superficie (superficie limpia/contaminada, derrame, contaminación
   cruzada) nunca se asignan a una persona.
4. **Muestra en pantalla**, tanto en video grabado como en vivo:
   - Un **índice de inocuidad** acumulado (0–100%), con color según
     severidad.
   - Un **marcado visual de "momento crítico"** (borde rojo + banda de
     texto) cuando aparece una clase crítica en el frame.
5. **Alerta sonora** ante un incumplimiento crítico (bata, cofia,
   cubrebocas, guantes o comer/beber ausentes/detectados) durante cámara en
   vivo, con opción de **silenciarla** (botón en la interfaz web, o tecla
   `M` en el modo CLI con `--show`) sin dejar de detectar ni marcar en
   pantalla.
6. **Genera un reporte de texto por persona** al terminar el video/sesión,
   con sus incumplimientos agrupados por tipo, acción correctiva, y un
   puntaje de inocuidad — ver [`report_generator.py`](report_generator.py).

## Dos formas de usarlo

### Interfaz web (`web_app.py` / `run_https.py`)

Panel en el navegador (incluido el navegador de un celular, para usar su
cámara) con dos modos:

- **Cámara en vivo** — vía WebSocket, el navegador manda los frames
  capturados y el servidor corre el pipeline completo, devolviendo las
  detecciones para dibujar en un `<canvas>` sobre el video.
- **Subir video grabado** — se procesa en el servidor y se puede descargar
  el video anotado más los reportes por persona.

`run_https.py` sirve lo mismo por HTTPS (necesario para que el navegador de
un celular autorice el acceso a la cámara fuera de `localhost`).

### Línea de comandos (`tracking_association.py`)

Procesa un video (`--video ruta.mp4`) o la webcam (`--video webcam`)
directamente desde consola, sin interfaz web — útil para pruebas rápidas o
para el modo de comparación de arquitecturas (`--bph_model all`, corre los
tres modelos BPH ya entrenados sobre el mismo video).

## Cómo ejecutarlo

Ver instalación y comandos completos en [`requirements.txt`](requirements.txt)
(instrucciones en los comentarios) — en resumen:

```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt

python web_app.py          REM interfaz web (HTTP, puerto 8000)
python run_https.py        REM interfaz web (HTTPS, puerto 8050 -- necesario para camara de celular)
python tracking_association.py --video mi_video.mp4 --bph_model models\lc_yolov8_s_100pct.pt
```

La GPU es opcional: todo el código detecta automáticamente si hay una
NVIDIA disponible (`--device auto`) y usa CPU si no la hay.

## Modelos disponibles

Tres arquitecturas BPH ya entrenadas y comparadas (ver `METHODOLOGY.md`,
bloque A4), en [`models/`](models/README.md):

| Modelo | Uso recomendado |
|---|---|
| `lc_yolov8_s_100pct.pt` | Mejor balance velocidad/precisión — recomendado para cámara en vivo |
| `lc_yolo11_m_100pct.pt` | Más robusto con datos escasos |
| `lc_yolo26_m_100pct.pt` | Mejor precisión absoluta (mAP@0.5) con el dataset completo |

## Estructura del proyecto

| Archivo | Responsabilidad |
|---|---|
| `classes_config.py` | Definición de las 17 clases BPH (riesgo, normativa, acción correctiva) |
| `tracking_association.py` | Pipeline central: trackeo de personas + detección BPH + asociación + HUD + CLI |
| `web_app.py` | API FastAPI: subida de video, cámara en vivo por WebSocket |
| `run_https.py` | Lanzador HTTPS de `web_app.py` (workaround de Windows para SSL/TLS con asyncio) |
| `report_generator.py` | Genera el reporte `.txt` por persona al terminar un video/sesión |
| `audio_alert.py` | Alerta sonora (MCI/`winmm.dll`, solo Windows por ahora) ante incumplimientos críticos |
| `botsort_fixed_cam.yaml` | Configuración del tracker BoT-SORT, ajustada para cámara fija + ReID |
| `templates/index.html` | Interfaz web |
| `benchmark.py` | Medición de latencia/FPS por modelo, para elegir el modelo de despliegue |

## Limitaciones y alcance

Proyecto piloto desarrollado en una estancia de verano de un mes — los
modelos incluidos son una fase de validación metodológica, no un sistema
listo para producción sin más validación (ver `METHODOLOGY.md`, sección 5).
Cualquier acción correctiva sugerida por el sistema requiere supervisión
humana.
