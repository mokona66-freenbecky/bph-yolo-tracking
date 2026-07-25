"""
CONFIGURACIÓN DE CLASES — SISTEMA BPH-YOLO
===========================================
Definición técnica de las 17 clases de monitoreo de inocuidad. Copia
sincronizada del proyecto de entrenamiento (bph-yolo-main/classes_config.py)
para que este proyecto de despliegue (trackeo + Fase 2) sea autocontenido y
no dependa de esa otra carpeta.

Base normativa:
  - NOM-251-SSA1-2009: Prácticas de higiene para el proceso de alimentos
  - Codex Alimentarius CAC/RCP 1-1969 Rev. 4-2003
  - ISO 22000:2018 — Sistemas de gestión de la inocuidad de los alimentos
  - BPM (Buenas Prácticas de Manufactura) — FDA 21 CFR Part 110
  - BPL (Buenas Prácticas de Laboratorio) — OECD GLP Principles

Autores: Sistema BPH-YOLO — Universidad de Guanajuato, Sede Janicho (2026)
"""

from dataclasses import dataclass
from enum import Enum
from typing import List


# ──────────────────────────────────────────────────────────────────────────────
# ENUMERACIONES
# ──────────────────────────────────────────────────────────────────────────────

class RiskLevel(str, Enum):
    LOW    = "bajo"
    MEDIUM = "medio"
    HIGH   = "alto"

class ClassType(str, Enum):
    COMPLIANCE = "cumplimiento"   # práctica correcta detectada
    VIOLATION  = "incumplimiento" # práctica incorrecta detectada


# ──────────────────────────────────────────────────────────────────────────────
# DATACLASS DE CLASE
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class BPHClass:
    id:                 int
    name:               str           # nombre interno (snake_case, sin espacios)
    display_name:       str           # nombre para mostrar al usuario
    type:               ClassType
    risk:               RiskLevel
    definition:         str           # ¿qué detecta esta clase?
    justification:      str           # ¿por qué representa un riesgo?
    corrective_action:  str           # ¿qué debe hacer el operario?
    color:              str           # HEX para la interfaz
    critical:           bool = False  # indica riesgo alto de contaminación directa
    norm_reference:     str = ""      # referencia normativa específica

    @property
    def is_violation(self) -> bool:
        return self.type == ClassType.VIOLATION

    @property
    def risk_score(self) -> int:
        """Puntaje numérico para cálculos de riesgo compuesto."""
        return {"bajo": 1, "medio": 2, "alto": 3}[self.risk.value]


# ──────────────────────────────────────────────────────────────────────────────
# DEFINICIÓN DE LAS 17 CLASES
# ──────────────────────────────────────────────────────────────────────────────

CLASSES: List[BPHClass] = [

    # ── 0: CUMPLIMIENTOS ───────────────────────────────────────────────────

    BPHClass(
        id=0, name="bata", display_name="Bata de laboratorio",
        type=ClassType.COMPLIANCE, risk=RiskLevel.LOW,
        color="#22c55e",
        definition=(
            "Operario portando bata de laboratorio de manga larga, limpia "
            "y correctamente abotonada, de color blanco o según protocolo."
        ),
        justification=(
            "La bata actúa como barrera física que previene la transferencia "
            "de microorganismos, partículas y fibras de la ropa del operario "
            "hacia los alimentos o superficies de trabajo."
        ),
        corrective_action="Mantener uso correcto de bata. Verificar limpieza.",
        norm_reference="NOM-251-SSA1-2009 §5.3; 21 CFR 110.10(b)(6)",
    ),

    BPHClass(
        id=1, name="sin_bata", display_name="Sin bata de laboratorio",
        type=ClassType.VIOLATION, risk=RiskLevel.HIGH,
        color="#ef4444", critical=True,
        definition=(
            "Operario realizando actividades en el laboratorio sin portar "
            "bata de laboratorio o con bata desabotonada/incorrectamente usada."
        ),
        justification=(
            "La ausencia de bata expone los alimentos a microorganismos, "
            "polvo y fibras de la ropa del operario. Según FDA 21 CFR 110.10, "
            "la vestimenta inadecuada es una fuente directa de contaminación "
            "que puede generar brotes de ETA (Enfermedades Transmitidas por Alimentos)."
        ),
        corrective_action=(
            "Detener actividad inmediatamente. Colocarse bata limpia y "
            "correctamente abotonada antes de reiniciar."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3; 21 CFR 110.10(b)(6)",
    ),

    BPHClass(
        id=2, name="cofia", display_name="Cofia / Redecilla",
        type=ClassType.COMPLIANCE, risk=RiskLevel.LOW,
        color="#16a34a",
        definition=(
            "Operario portando cofia, redecilla o gorro que cubre "
            "completamente el cabello, patillas y orejas."
        ),
        justification=(
            "Control correcto del cabello. Previene contaminación física "
            "por cabellos en los alimentos."
        ),
        corrective_action="Mantener cofia bien colocada. Verificar cobertura total.",
        norm_reference="NOM-251-SSA1-2009 §5.3.2; Codex CAC/RCP 1-1969 §7.1",
    ),

    BPHClass(
        id=3, name="sin_cofia", display_name="Sin cofia / cabello descubierto",
        type=ClassType.VIOLATION, risk=RiskLevel.HIGH,
        color="#dc2626", critical=True,
        definition=(
            "Operario sin cofia o con cofia mal colocada que no cubre "
            "completamente el cabello."
        ),
        justification=(
            "El cabello es portador de microorganismos patógenos "
            "(Staphylococcus aureus, Malassezia spp.) y su presencia en "
            "alimentos constituye una contaminación física y biológica. "
            "Un cabello contaminado puede transferir patógenos directamente."
        ),
        corrective_action=(
            "Colocarse cofia antes de ingresar al área de trabajo. "
            "Verificar cobertura total de cabello y orejas."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3.2; 21 CFR 110.10(b)(1)",
    ),

    BPHClass(
        id=4, name="cubrebocas", display_name="Cubrebocas / Mascarilla",
        type=ClassType.COMPLIANCE, risk=RiskLevel.LOW,
        color="#15803d",
        definition=(
            "Operario portando cubrebocas quirúrgico o mascarilla N95 "
            "correctamente ajustado cubriendo nariz y boca."
        ),
        justification=(
            "Prevención correcta de contaminación por aerosoles "
            "y gotículas respiratorias."
        ),
        corrective_action="Mantener cubrebocas bien ajustado durante toda la práctica.",
        norm_reference="NOM-251-SSA1-2009 §5.3; BPL OCDE",
    ),

    BPHClass(
        id=5, name="sin_cubrebocas", display_name="Sin cubrebocas",
        type=ClassType.VIOLATION, risk=RiskLevel.HIGH,
        color="#b91c1c", critical=True,
        definition=(
            "Operario sin cubrebocas o con cubrebocas bajado (debajo "
            "de nariz o boca)."
        ),
        justification=(
            "La cavidad oral y fosas nasales albergan patógenos como "
            "Staphylococcus aureus (presente en ~30% de humanos) que se "
            "transmiten por gotículas. Un estornudo sin protección puede "
            "contaminar superficies en un radio de 1–2 metros."
        ),
        corrective_action=(
            "Colocarse cubrebocas cubriendo nariz y boca completamente "
            "antes de continuar. Reemplazar si está húmedo o contaminado."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3; FDA Food Code §2-402.11",
    ),

    BPHClass(
        id=6, name="guantes", display_name="Guantes de protección",
        type=ClassType.COMPLIANCE, risk=RiskLevel.LOW,
        color="#14532d",
        definition=(
            "Operario portando guantes de látex, nitrilo o vinilo intactos, "
            "correctamente colocados para el tipo de tarea."
        ),
        justification=(
            "Barrera correcta entre manos y alimentos/superficies."
        ),
        corrective_action=(
            "Verificar integridad de guantes. Cambiar cada hora o "
            "al contactar superficies no sanitarias."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3; FDA Food Code §3-304.15",
    ),

    BPHClass(
        id=7, name="sin_guantes", display_name="Sin guantes",
        type=ClassType.VIOLATION, risk=RiskLevel.HIGH,
        color="#991b1b", critical=True,
        definition=(
            "Operario manipulando alimentos o superficies de contacto "
            "directo sin guantes de protección."
        ),
        justification=(
            "Las manos son el principal vector de contaminación en laboratorios "
            "de alimentos. Albergan flora residente (Staphylococcus, "
            "Streptococcus) y flora transitoria (E. coli, Salmonella). "
            "El contacto directo puede transferir 10^4–10^6 UFC/mL."
        ),
        corrective_action=(
            "Lavar y desinfectar manos. Colocarse guantes apropiados "
            "para la tarea antes de continuar."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3; 21 CFR 110.10(b)(7)",
    ),

    BPHClass(
        id=8, name="cabello_expuesto", display_name="Cabello expuesto",
        type=ClassType.VIOLATION, risk=RiskLevel.MEDIUM,
        color="#f97316",
        definition=(
            "Cabello visible fuera de la cofia, colas de cabello, "
            "patillas o barba no cubiertas."
        ),
        justification=(
            "El cabello expuesto en áreas de trabajo puede caer sobre "
            "alimentos (contaminación física) y transportar microorganismos. "
            "La FDA categoriza esto como peligro físico y biológico "
            "simultáneo."
        ),
        corrective_action=(
            "Ajustar cofia para cubrir todo el cabello. "
            "En caso de barba, usar cubrebarbas adicionalmente."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3.2; FDA Food Code §2-402.11",
    ),

    BPHClass(
        id=9, name="celular", display_name="Uso de celular",
        type=ClassType.VIOLATION, risk=RiskLevel.MEDIUM,
        color="#ea580c",
        definition=(
            "Operario usando teléfono celular dentro del área de trabajo "
            "o con el teléfono visible sobre superficies de trabajo."
        ),
        justification=(
            "Los teléfonos celulares son superficies de alta contaminación "
            "(hasta 17,000 copias bacterianas/cm²). Su uso obliga al operario "
            "a tocar con las manos y puede contaminar guantes y superficies. "
            "Además distrae al operario, aumentando el riesgo de accidentes."
        ),
        corrective_action=(
            "Retirar celular del área de trabajo. "
            "Cambiar guantes contaminados y re-lavar manos."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.1; BPL OCDE §6",
    ),

    BPHClass(
        id=10, name="joyeria", display_name="Joyería / Accesorios",
        type=ClassType.VIOLATION, risk=RiskLevel.MEDIUM,
        color="#d97706",
        definition=(
            "Operario portando anillos, pulseras, collares, aretes, "
            "relojes u otros accesorios durante actividades de laboratorio."
        ),
        justification=(
            "La joyería es reservorio de microorganismos (bacterias, "
            "levaduras) y dificulta el lavado efectivo de manos. "
            "Puede desprenderse y contaminar físicamente los alimentos. "
            "Los anillos aumentan el recuento bacteriano en manos hasta "
            "10 veces (Harbath et al., 2002)."
        ),
        corrective_action=(
            "Retirar toda joyería antes de ingresar al laboratorio. "
            "Almacenar en locker personal designado."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3; 21 CFR 110.10(b)(5)",
    ),

    BPHClass(
        id=11, name="comer_beber", display_name="Comer o beber",
        type=ClassType.VIOLATION, risk=RiskLevel.HIGH,
        color="#c2410c", critical=True,
        definition=(
            "Operario consumiendo alimentos, bebidas, chicle o "
            "cualquier producto por vía oral dentro del área de laboratorio."
        ),
        justification=(
            "Comer o beber en el laboratorio es una violación crítica: "
            "1) Contamina superficies con saliva y microorganismos orales. "
            "2) Los envases de alimentos y bebidas son vectores de contaminación. "
            "3) El operario puede ingerir agentes químicos o biológicos "
            "peligrosos presentes en el ambiente del laboratorio."
        ),
        corrective_action=(
            "Cesar inmediatamente. Salir del área, lavar manos y "
            "boca. Re-equiparse con EPP limpio antes de reingresar."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.1; BPL OCDE §6.1; FDA Food Code §2-401.11",
    ),

    BPHClass(
        id=12, name="contaminacion_cruzada", display_name="Contaminación cruzada",
        type=ClassType.VIOLATION, risk=RiskLevel.HIGH,
        color="#9f1239", critical=True,
        definition=(
            "Contacto directo o indirecto entre alimentos crudos y cocidos, "
            "uso del mismo utensilio sin desinfectar entre productos, "
            "o transferencia de contaminantes de una superficie a otra."
        ),
        justification=(
            "La contaminación cruzada es la principal causa de brotes de ETA "
            "en entornos de preparación de alimentos. Puede transferir "
            "patógenos como Salmonella, Campylobacter, STEC y Listeria "
            "monocytogenes. La EFSA estima que el 20–30% de brotes de ETA "
            "se originan por contaminación cruzada."
        ),
        corrective_action=(
            "Detener actividad. Desinfectar superficies, utensilios "
            "y manos. Evaluar si los alimentos involucrados deben "
            "descartarse. Documentar el incidente."
        ),
        norm_reference="Codex CAC/RCP 1-1969 §5.3; NOM-251-SSA1-2009 §8",
    ),

    BPHClass(
        id=13, name="derrame", display_name="Derrame de sustancia",
        type=ClassType.VIOLATION, risk=RiskLevel.MEDIUM,
        color="#78350f",
        definition=(
            "Derrame visible de líquidos, alimentos, reactivos u otras "
            "sustancias sobre superficies de trabajo, equipos o el suelo."
        ),
        justification=(
            "Los derrames generan condiciones de humedad que favorecen el "
            "crecimiento microbiano, especialmente hongos y bacterias "
            "gramnegativas. También representan riesgo de accidente por "
            "resbalamiento y pueden contaminar áreas adyacentes."
        ),
        corrective_action=(
            "Limpiar y desinfectar el derrame inmediatamente. "
            "Evaluar si contamino superficies adyacentes o alimentos."
        ),
        norm_reference="NOM-251-SSA1-2009 §7.2; BPL OCDE §8",
    ),

    BPHClass(
        id=14, name="lavado_manos", display_name="Lavado de manos",
        type=ClassType.COMPLIANCE, risk=RiskLevel.LOW,
        color="#0d9488",
        definition=(
            "Operario realizando lavado de manos en lavabo designado, "
            "con jabón y técnica de al menos 20 segundos."
        ),
        justification=(
            "El lavado correcto de manos reduce en un 58% la transferencia "
            "de microorganismos (Aiello et al., 2008). Es la intervención "
            "de mayor impacto en la prevención de ETA."
        ),
        corrective_action=(
            "Mantener la práctica correcta de lavado de manos. "
            "Verificar secado con papel desechable."
        ),
        norm_reference="NOM-251-SSA1-2009 §5.3.1; FDA Food Code §2-301.12",
    ),

    BPHClass(
        id=15, name="superficie_limpia", display_name="Superficie limpia",
        type=ClassType.COMPLIANCE, risk=RiskLevel.LOW,
        color="#0891b2",
        definition=(
            "Superficie de trabajo, mesón o equipo visiblemente limpio, "
            "seco y sin residuos de alimentos, químicos u otros contaminantes."
        ),
        justification=(
            "Superficies limpias previenen la formación de biopelículas "
            "y reducen la carga microbiana ambiental."
        ),
        corrective_action=(
            "Mantener protocolo de limpieza y desinfección. "
            "Registrar en bitácora de saneamiento."
        ),
        norm_reference="NOM-251-SSA1-2009 §7; Codex CAC/RCP 1-1969 §6.3",
    ),

    BPHClass(
        id=16, name="superficie_contaminada", display_name="Superficie contaminada",
        type=ClassType.VIOLATION, risk=RiskLevel.HIGH,
        color="#7c3aed", critical=True,
        definition=(
            "Superficie de trabajo, equipo o utensilio con residuos "
            "visibles de alimentos, biofilm, manchas o evidencia "
            "visual de contaminación."
        ),
        justification=(
            "Las superficies contaminadas son reservorios de patógenos "
            "persistentes. Listeria monocytogenes puede sobrevivir en "
            "superficies hasta 11 años en biopelículas. "
            "El contacto con superficies contaminadas transfiere "
            "10^3–10^5 UFC a alimentos o manos."
        ),
        corrective_action=(
            "Limpiar con detergente, enjuagar y desinfectar con "
            "solución de hipoclorito (200 ppm) o alcohol 70%. "
            "Verificar con indicadores químicos o microbiológicos."
        ),
        norm_reference="NOM-251-SSA1-2009 §7.2; Codex CAC/RCP 1-1969 §6.3",
    ),
]

# ──────────────────────────────────────────────────────────────────────────────
# ÍNDICES Y UTILIDADES
# ──────────────────────────────────────────────────────────────────────────────

CLASS_NAMES:    list[str]  = [c.name         for c in CLASSES]
CLASS_DISPLAY:  list[str]  = [c.display_name for c in CLASSES]
CLASS_COLORS:   list[str]  = [c.color        for c in CLASSES]
VIOLATION_IDS:  set[int]   = {c.id for c in CLASSES if c.is_violation}
CRITICAL_IDS:   set[int]   = {c.id for c in CLASSES if c.critical}
COMPLIANCE_IDS: set[int]   = {c.id for c in CLASSES if not c.is_violation}

CLASS_BY_ID:   dict[int, BPHClass]  = {c.id: c for c in CLASSES}
CLASS_BY_NAME: dict[str, BPHClass]  = {c.name: c for c in CLASSES}


def get_compliance_pct(detections: list[dict]) -> float:
    """Calcula el porcentaje de cumplimiento de una lista de detecciones."""
    if not detections:
        return 100.0
    violations = sum(1 for d in detections if d.get("class_id") in VIOLATION_IDS)
    return round((1 - violations / len(detections)) * 100, 1)


def get_risk_summary(detections: list[dict]) -> dict:
    """Resumen de riesgo por nivel para un conjunto de detecciones."""
    summary = {"alto": 0, "medio": 0, "bajo": 0}
    for d in detections:
        cls = CLASS_BY_ID.get(d.get("class_id", -1))
        if cls and cls.is_violation:
            summary[cls.risk.value] += 1
    return summary
