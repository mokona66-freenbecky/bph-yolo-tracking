"""
GENERADOR DE REPORTES POR PERSONA — SISTEMA BPH-YOLO (Fase 2)
===============================================================
A partir de los eventos de incumplimiento/cumplimiento acumulados durante
el análisis de UN video (o de una sesión en vivo por cámara web), genera
un reporte imprimible —texto plano, listo para imprimir o pegar en un
documento— por cada persona detectada EN ESE VIDEO: la lista completa de
incumplimientos cometidos (agrupados por tipo, no como una sola cifra
sumada), sus acciones correctivas, y un puntaje de inocuidad derivado de
qué incumplimientos distintos se cometieron — no de cuántos frames duró
la persona en cuadro.

Se usa texto plano (no PDF) deliberadamente, para no agregar dependencias
extra (reportlab/fpdf) a un proyecto que ya de por sí requiere Ultralytics
y OpenCV — cualquier editor o impresora puede abrir un .txt directamente.
Si más adelante se quiere un PDF con formato, este módulo es el punto de
partida natural para conectar una librería de generación de PDF.
"""

import os
from datetime import datetime

from classes_config import CLASS_BY_ID

# Penalización que resta cada TIPO DISTINTO de incumplimiento detectado
# (no cada vez que aparece en un frame) al puntaje de inocuidad, que
# arranca en 100. Los incidentes críticos penalizan más fuerte que el
# resto, sin importar si su "risk" declarado es alto/medio/bajo.
_PENALIZACION_POR_RIESGO = {"bajo": 5, "medio": 10, "alto": 15}
_PENALIZACION_CRITICO = 25


def _calcular_puntaje_inocuidad(clases_incumplidas: list) -> int:
    """
    Puntaje de inocuidad (0-100) de una persona en UN video, calculado a
    partir del CONJUNTO de tipos de incumplimiento distintos que cometió
    — deliberadamente NO es una suma/promedio sobre todos los frames
    detectados, para que una persona que simplemente estuvo más tiempo
    en cuadro no salga penalizada solo por eso. Se resta una penalización
    fija por cada tipo de incumplimiento (mayor si es crítico), y el
    puntaje nunca baja de 0.
    """
    puntaje = 100
    for cls in clases_incumplidas:
        if cls.critical:
            puntaje -= _PENALIZACION_CRITICO
        else:
            puntaje -= _PENALIZACION_POR_RIESGO[cls.risk.value]
    return max(0, puntaje)


def generate_person_reports(
    track_events: dict[int, list[dict]],
    output_dir: str = "reportes",
    video_source: str = "",
) -> list[str]:
    """
    Genera un archivo .txt por cada persona (track_id) con TODOS los
    incumplimientos que cometió en este video, agrupados por tipo (no
    colapsados en un solo número), su acción correctiva individual, una
    lista consolidada de acciones correctivas pendientes, y un puntaje
    de inocuidad.

    Parámetros
    ----------
    track_events : dict
        {track_id: [{"class_id": int, "frame": int, "conf": float}, ...]}
        — un evento por cada detección BPH ya asociada a esa persona,
        EN ESTE VIDEO (no se acumula entre videos distintos).
    output_dir : str
        Carpeta donde se guardan los reportes (se crea si no existe).
    video_source : str
        Nombre/ruta del video o "cámara en vivo", solo para referencia
        en el encabezado del reporte.

    Devuelve la lista de rutas de los archivos generados.
    """
    os.makedirs(output_dir, exist_ok=True)
    generated_paths: list[str] = []
    fecha_generacion = datetime.now().strftime("%Y-%m-%d %H:%M")

    for track_id, events in sorted(track_events.items()):
        # Agrupar eventos por clase -- si alguien sale 400 frames sin bata,
        # el reporte debe decir "sin bata, detectado 400 veces (frames
        # X-Y)", no repetir la misma linea 400 veces ni colapsarla en un
        # solo porcentaje global.
        events_by_class: dict[int, dict] = {}
        for e in events:
            cls = CLASS_BY_ID.get(e["class_id"])
            if cls is None:
                continue
            entry = events_by_class.setdefault(cls.id, {
                "cls": cls, "count": 0,
                "primer_frame": e["frame"], "ultimo_frame": e["frame"],
            })
            entry["count"] += 1
            entry["primer_frame"] = min(entry["primer_frame"], e["frame"])
            entry["ultimo_frame"] = max(entry["ultimo_frame"], e["frame"])

        incumplimientos = {k: v for k, v in events_by_class.items() if v["cls"].is_violation}
        cumplimientos   = {k: v for k, v in events_by_class.items() if not v["cls"].is_violation}

        puntaje = _calcular_puntaje_inocuidad([v["cls"] for v in incumplimientos.values()])

        lines: list[str] = []
        lines.append("=" * 72)
        lines.append(f"REPORTE DE CUMPLIMIENTO DE INOCUIDAD — PERSONA #{track_id}")
        lines.append("=" * 72)
        lines.append(f"Fecha de generación:  {fecha_generacion}")
        if video_source:
            lines.append(f"Video analizado:      {video_source}")
        lines.append(f"Puntaje de inocuidad:  {puntaje}/100"
                      f"  ({len(incumplimientos)} tipo(s) de incumplimiento distintos detectados)")
        lines.append("")

        if incumplimientos:
            lines.append("-" * 72)
            lines.append("INCUMPLIMIENTOS DETECTADOS EN ESTE VIDEO (ordenados de mayor a menor riesgo)")
            lines.append("-" * 72)
            for entry in sorted(incumplimientos.values(), key=lambda v: -v["cls"].risk_score):
                cls = entry["cls"]
                etiqueta_critica = "  [INCIDENTE CRÍTICO]" if cls.critical else ""
                lines.append(f"\n• {cls.display_name} — riesgo {cls.risk.value.upper()}{etiqueta_critica}")
                lines.append(f"  Detectado {entry['count']} veces "
                              f"(frames {entry['primer_frame']}–{entry['ultimo_frame']})")
                lines.append(f"  Acción correctiva: {cls.corrective_action}")
                if cls.norm_reference:
                    lines.append(f"  Referencia normativa: {cls.norm_reference}")

            # Lista consolidada, sin repetir texto largo -- para que el
            # supervisor pueda ver de un vistazo qué debe pedirle a la
            # persona, sin releer todo el detalle de arriba.
            lines.append("")
            lines.append("-" * 72)
            lines.append("LISTA DE ACCIONES CORRECTIVAS PENDIENTES")
            lines.append("-" * 72)
            for entry in sorted(incumplimientos.values(), key=lambda v: -v["cls"].risk_score):
                cls = entry["cls"]
                marca = "🔴" if cls.critical else "•"
                lines.append(f"{marca} {cls.corrective_action}")
        else:
            lines.append("Sin incumplimientos detectados en este video.")

        if cumplimientos:
            lines.append("")
            lines.append("-" * 72)
            lines.append("CUMPLIMIENTOS DETECTADOS EN ESTE VIDEO")
            lines.append("-" * 72)
            for entry in cumplimientos.values():
                lines.append(f"  - {entry['cls'].display_name} ({entry['count']} veces)")

        lines.append("")
        lines.append("=" * 72)
        lines.append(
            "Nota metodológica: el puntaje de inocuidad se calcula a partir de los TIPOS "
            "de incumplimiento distintos cometidos en este video (penalización mayor para "
            "incidentes críticos), no de cuántos frames duró la persona en cuadro. Este "
            "reporte es evidencia generada automáticamente para apoyar la decisión de un "
            "supervisor humano — no constituye por sí mismo una sanción."
        )

        output_path = os.path.join(output_dir, f"reporte_persona_{track_id}.txt")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
        generated_paths.append(output_path)

    return generated_paths
