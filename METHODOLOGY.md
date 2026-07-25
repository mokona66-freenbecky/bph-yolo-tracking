# Metodología del Sistema BPH-YOLO: detección automatizada de prácticas de inocuidad alimentaria mediante visión por computadora

**María de la Luz López González¹\*, Daniela Lara Martínez¹, Jocelyn Soria Lesso¹**

¹ Universidad de Guanajuato — Verano de la Ciencia XXXI, 2026
\* Autora de correspondencia

---

## Resumen

Se construyó un sistema de extremo a extremo —anotación, entrenamiento, validación y trackeo de personas— para detectar automáticamente 17 prácticas de cumplimiento e incumplimiento de buenas prácticas de higiene (equipo de protección personal, higiene conductual y condiciones de superficie) en un laboratorio de alimentos, usando cinco arquitecturas YOLO (v8, v10, 11, 12 y 26) por transferencia desde COCO. Un diseño experimental controlado (bloques A–C) aisló, de forma independiente, el efecto del volumen de datos, la arquitectura, el tamaño del modelo y la estrategia frente al desbalance de clases (razón de desbalance 18.08:1) sobre el desempeño. El sistema resultó estar limitado principalmente por datos, ninguna arquitectura domina de forma absoluta en todas las condiciones, y especializar modelos por grupo de clases no ofreció una ventaja estadística sobre mantener un único modelo ponderado. Este documento describe la metodología completa que sustenta los modelos incluidos en este repositorio de despliegue.

---

## 1. Contexto y objetivo

Las Buenas Prácticas de Higiene (BPH) son el conjunto de medidas preventivas que evitan que microorganismos, cuerpos extraños o contaminantes químicos lleguen a un alimento (NOM-251-SSA1-2009; Codex Alimentarius CAC/RCP 1-1969 Rev. 4-2003). Su supervisión manual es propensa a fatiga y cobertura parcial. Este proyecto automatiza esa supervisión mediante visión por computadora, detectando 17 clases de cumplimiento/incumplimiento en tiempo real o sobre video grabado.

## 2. Metodología

### 2.1 Flujo general

1. **Captura y anotación** — imágenes y frames de video anotados con cajas delimitadoras por clase, con control de versiones (soft-delete) en PostgreSQL (Supabase).
2. **Curación del dataset** — sincronización a formato YOLO, con partición diseñada para evitar fuga de información.
3. **Entrenamiento por transferencia** — desde pesos preentrenados en COCO, comparando cinco generaciones de arquitectura (YOLOv8, YOLOv10, YOLO11, YOLO12, YOLO26).
4. **Validación y despliegue** — el modelo de mejor *fitness* se registra en un catálogo comparable; este repositorio contiene la etapa de despliegue (Fase 2: trackeo de personas en cámara en vivo con BoT-SORT).

### 2.2 Partición entrenamiento/validación

Los frames extraídos del mismo clip de video están altamente correlacionados entre sí; la partición se hace **por grupo de origen** (video completo, o imagen individual si no proviene de video), nunca partiendo un grupo entre entrenamiento y prueba — esto evita fuga de datos por frames casi idénticos entre ambos conjuntos.

### 2.3 Diseño experimental

| Bloque | Experimento | Qué varía | Qué se mantiene fijo |
|---|---|---|---|
| A1 | Línea base por clase | — | Todo |
| A2 | Curva de aprendizaje | Tamaño de entrenamiento (30/50/70/100%, anidado) | Arquitectura, hiperparámetros |
| A3 | Efecto de `cls_pw` | `cls_pw` ∈ {0, 0.5, 1.0} | Dataset, tamaño, arquitectura |
| A4 | Comparación de arquitecturas | 5 arquitecturas × 3-4 tamaños | Dataset, augmentation, `patience` |
| B1 | Especialización — clases de alta representación | Subconjunto de clases (≥ mediana) | Examen fijo |
| B2 | Especialización — clases de baja representación | Subconjunto de clases (< mediana) | Examen fijo |
| C | Especializar vs. ponderar | Compara AP por clase, A3 vs. B2/B1 | — |

Todos los experimentos se evalúan contra un **examen fijo** (154 imágenes, congelado una sola vez y reutilizado en todas las corridas) para que ninguna comparación cambie el instrumento de medición a mitad de camino.

### 2.4 Métricas de evaluación

$$P = \frac{TP}{TP+FP}, \qquad R = \frac{TP}{TP+FN}, \qquad F_1 = \frac{2PR}{P+R}$$

**mAP@0.5** promedia el AP de las 17 clases con IoU≥0.5; **mAP@0.5:0.95** promedia además sobre diez umbrales de IoU (0.50–0.95) — la métrica más exigente y la que determina el mejor modelo (protocolo COCO; Lin et al., 2014).

### 2.5 Estrategia para el desbalance de clases

Se adopta ponderación de la pérdida de clasificación por frecuencia inversa de clase (`cls_pw` de Ultralytics), en vez de duplicar físicamente imágenes de clases raras. La razón de desbalance del dataset es IR = 18.08:1 (clase más frecuente / menos frecuente); la entropía normalizada de la distribución es H = 0.891.

## 3. Resultados principales

- **A1 (línea base):** mAP@0.5 macro = 0.361, ponderado = 0.463; correlación entre volumen de datos por clase y AP50: r=0.592 (p=.016).
- **A2/A4 (volumen de datos × arquitectura):** relación positiva y significativa entre datos de entrenamiento y mAP50 en las cuatro arquitecturas completas (r=0.61–0.90, p<.05). Ninguna arquitectura domina de forma absoluta: YOLO11 es más robusta con datos escasos; YOLO26 alcanza el mejor desempeño global (mAP@0.5=0.5425) con el pool completo y tamaño "m".
- **A3 (`cls_pw`):** sin efecto significativo sobre el mAP agregado (Friedman χ²(2)=1.60, p=.449).
- **B1/B2/C (especializar vs. ponderar):** sin ventaja estadística de especializar modelos por grupo de clases frente a mantener el sistema completo ponderado (Wilcoxon, p=.742 y p=.250 para clases raras en dos arquitecturas). **Conclusión operativa: un solo modelo de 17 clases con `cls_pw` en su valor por defecto es la recomendación de despliegue**, simplificando la arquitectura de producción frente a mantener múltiples modelos especializados.
- **YOLO12** se excluyó de la comparación final de A4 por un costo de cómputo desproporcionado en el hardware disponible (latencia de inferencia más alta del grupo pese a GFLOPs comparables a YOLO11), documentado como limitación explícita, no como descarte definitivo de la arquitectura.

## 4. Selección del modelo para despliegue (Fase 2 — trackeo en cámara en vivo)

Para el despliegue en cámara en vivo, donde la latencia de inferencia importa, se seleccionó **YOLOv8 (tamaño "s")** como mejor balance velocidad/precisión (43.88 ms/img, 22.8 FPS, mAP@0.5=0.5151 sobre GPU RTX 5070 en desarrollo). El trackeo de personas se realiza con un segundo modelo, independiente y sin modificar (`yolo11n.pt` preentrenado en COCO, clase "persona"), usando BoT-SORT (`model.track(..., tracker="botsort.yaml", persist=True)`); cada detección de violación se asocia a la persona-track de mayor IoU. Las clases de superficie/entorno no se asignan a ningún track.

## 5. Limitaciones y alcance

Este trabajo se desarrolló durante una estancia de investigación de verano de un mes; los resultados reportados constituyen una **fase piloto de validación metodológica**, no un modelo listo para producción sin más validación. La fase de ajuste con un dataset de mayor escala (cocinas industriales reales, estudiantes reales) está planeada para el siguiente semestre, con las salvaguardas éticas correspondientes (consentimiento informado, supervisión humana de cualquier acción correctiva).

## Referencias

Alashrafi, L., Badawood, R., Almagrabi, H., Alrige, M., Alharbi, F., & Almatrafi, O. (2025). Benchmarking lightweight YOLO object detectors for real-time hygiene compliance monitoring. *Sensors, 25*(19), Article 6140.

Çarklı Yavuz, B. (2026). Scale-dependent performance analysis of YOLO26 and YOLOv11 for PPE detection. *Electronics, 15*(6), Article 1146.

He, H., & Garcia, E. A. (2009). Learning from imbalanced data. *IEEE Transactions on Knowledge and Data Engineering, 21*(9), 1263–1284.

Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. En *Computer Vision – ECCV 2014* (pp. 740–755). Springer.

Sabri, N., Azmi, H. I., Aminuddin, R., et al. (2026). Robust baseline evaluation of scalable YOLO architectures for PPE compliance monitoring: A foundational study for lightweight DNN development in the food industry. *Signal, Image and Video Processing*.
