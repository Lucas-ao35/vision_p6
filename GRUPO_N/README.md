# Práctica de detección de objetos — Grupo N

**Integrantes:** Lucas Amado Oseira y María Lestón Geada  
**Dataset:** Lettuce Pallets (Roboflow-100, `Francesco/lettuce-pallets` en Hugging Face)  
**Detectores:** Cascade R-CNN R50-FPN (Detectron2) y SSD300-VGG16 (Torchvision), ambos preentrenados en MS COCO

---

## 1. Contenido de la entrega

```
GRUPO_N.zip
├── Presentacion_Grupo_N.pdf        # diapositivas de la defensa oral
├── Grupo_N_Baseline.ipynb          # fase 1: datos, análisis, baselines y comparativa
├── Grupo_N_Baseline.html           # html de la fase 1
├── Grupo_N_Output_Baseline.zip     # zip con los outputs de la fase 1 (checkpoints y predicciones de los dos baselines, results.csv y figuras)
├── Grupo_N_Mejoras.ipynb           # fase 2: estrategias de mejora, ensembles y conclusiones
├── Grupo_N_Mejoras.html            # html de la fase 2
├── Grupo_N_Output_Mejoras.zip      # zip con los outputs de la fase 2 (checkpoints, results.csv, ranking_mejoras.csv, ranking_fusiones.csv, delta_ap_por_clase_test.csv, ensemble_grid_val*.csv y figuras)
└── README.md                       # este archivo
```

| Cuaderno | Contenido | Genera | Lo guarda en |
|---|---|---|---|
| `Grupo_N_Baseline.ipynb` | Descarga y limpieza del dataset, análisis exploratorio, infraestructura común de evaluación, fine-tuning de SSD300 y Cascade R-CNN, curvas PR, matrices de confusión y ejemplos cualitativos | Checkpoints y predicciones de los dos baselines, `results.csv`, figuras | `Grupo_N_Output_Baseline.zip` |
| `Grupo_N_Mejoras.ipynb` | 14 experimentos (S0–S7, C1–C3, E1, M1, E2, E3), ranking observado frente al previsto, curvas de aprendizaje, análisis de fallos y conclusión global | Añade filas a `results.csv`, `ranking_mejoras.csv`, `ranking_fusiones.csv`, `delta_ap_por_clase_test.csv`, `ensemble_grid_val*.csv` y figuras en `figs/` | `Grupo_N_Output_Mejoras.zip` |

---

## 2. Entorno de ejecución

Los cuadernos están desarrollados y ejecutados en **Kaggle Notebooks con GPU** (Python 3.13, CUDA). Es el entorno recomendado, porque los tiempos y resultados del informe se midieron allí.

**Requisitos de la sesión de Kaggle**

- Acelerador: **GPU** activada.
- **Internet activado** (se descargan los pesos de COCO, el dataset desde Hugging Face y se compila Detectron2).
- Para reutilizar trabajo previo, añadir la salida de otro cuaderno como *Input*.

**Dependencias.** No se fijan versiones: se usan las preinstaladas en Kaggle (`torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`, `opencv-python`, `pycocotools`, `datasets`) más lo que instala la primera celda de cada cuaderno:

| Paquete | Cuaderno | Instalación (ya incluida en la primera celda) |
|---|---|---|
| `detectron2` | Baseline y Mejoras | `pip install 'git+https://github.com/facebookresearch/detectron2.git' --no-build-isolation` (se omite si ya está instalado) |
| `ensemble-boxes` (Weighted Boxes Fusion) | Mejoras | `pip install ensemble-boxes` |

> La compilación de Detectron2 tarda unos minutos. Si la sesión pide reiniciar el kernel tras instalarlo, hay que reiniciarlo y continuar desde la celda de imports (no hace falta repetir la instalación).

**Ejecución en local (opcional).** El código detecta si no está en Kaggle (`IN_KAGGLE = False`) y usa el directorio actual (`./work`, `./data`) en lugar de `/kaggle/working`. Hace falta una GPU con CUDA, PyTorch con torchvision y las dos instalaciones anteriores. Los tiempos y el uso de memoria no están garantizados fuera de Kaggle.

---

## 3. Origen de los datos

No hay que descargar nada a mano. La celda de configuración busca el dataset en este orden:

1. Datos ya preparados en `data/raw` (formato Roboflow: `train/`, `valid/`, `test/`).
2. Carpetas Roboflow o un `dataset.tar.gz` añadidos como *Input* del cuaderno.
3. Descarga desde Hugging Face (`Francesco/lettuce-pallets`) y exportación al mismo formato Roboflow.

Se usan las particiones `train / validation / test` originales (1060 / 151 / 299 imágenes de 640×640). Después, una limpieza común deja anotaciones COCO en `data/clean/`:

- Se elimina la clase fantasma `lettuce` (id 0) y se renumeran las 5 clases reales de 1 a 5.
- Se recortan las cajas a la imagen y se descartan las degeneradas (< 1 px, que afecta a una única anotación de test).
- Se conservan las imágenes sin objetos para la evaluación.

**Protocolo:** se entrena en *train*, todas las decisiones se toman en *val* y la cifra que se reporta es la de *test*.

---

## 4. Cómo reproducir los resultados

### 4.1. Fase 1 — Baselines (`Grupo_N_Baseline.ipynb`)

1. Crear un cuaderno de Kaggle con GPU e Internet, y subir `Grupo_N_Baseline.ipynb`.
2. Ejecutar **de arriba abajo** (*Run All*). El flujo es:
   `instalar dependencias → configurar → cargar y limpiar datos → análisis exploratorio → infraestructura común → baseline SSD300 → baseline Cascade R-CNN → comparativa`.
3. Al terminar, todo queda en `/kaggle/working/work` (checkpoints en `ckpt/` y `d2/`, predicciones en `preds/`, figuras en `figs/` y `results.csv`).

Si un entrenamiento ya existe en `work/`, se reutiliza y solo se recalcula la evaluación.

Tiempo aproximado: **SSD300 ≈ 20 min** y **Cascade R-CNN ≈ 1 h** de entrenamiento.

### 4.2. Fase 2 — Mejoras (`Grupo_N_Mejoras.ipynb`)

1. Subir `Grupo_N_Mejoras.ipynb` a Kaggle (GPU + Internet).
2. **Recomendado:** añadir como *Input* la salida del cuaderno de baselines (*Add Input → Notebook Output*). La función `import_previous_work` enlaza sus checkpoints, predicciones y `results.csv` y los baselines **no se reentrenan** (aun así se reevalúan, para medir los tiempos de inferencia en esta misma sesión).
   Si no se añade, el cuaderno entrena los baselines con exactamente la misma receta (≈ 80 min más).
3. Ejecutar de arriba abajo.

### 4.3. Reparto en varias sesiones

Cada experimento guarda su checkpoint y sus predicciones y se salta si ya está hecho. Por eso se puede repartir el trabajo entre sesiones, añadiendo la salida de la sesión anterior como *Input*, y apagando bloques con el diccionario `RUN` de la celda de configuración:

```python
RUN = {"control_seed": True,  # S0: SSD baseline con otra semilla (ruido entre ejecuciones)   ≈ 20 min
       "ssd_aug":      True,  # S1 hflip, S2 vflip, S3 rot90, S4 color                         ≈ 4 × 20 min
       "ssd_lr":       True,  # S5: LR del backbone × 0,1                                      ≈ 20 min
       "cascade":      True,  # C1 LR × 10, C2 vflip, C3 color                                 ≈ 3 × 1 h
       "inferencia":   True,  # S6/S7 TTA y E1 ensemble (solo inferencia)                      ≈ 5–10 min
       "fusiones":     True}  # M1 (SSD hflip + color) y ensembles E2/E3                       ≈ 25 min
CASCADE_EXPERIMENTS = ["C1", "C2", "C3"]   # quitar ids para repartir los entrenamientos de Cascade
```

Tiempo total estimado de la fase 2 desde cero: **≈ 7 h** (≈ 5,5 h si se importan los baselines).

> Los bloques que dependen de otros (p. ej. E2/E3 necesitan C1 y M1) avisan y se saltan si falta algún componente.

### 4.4. Experimentos incluidos

| ID | Experimento | Línea de trabajo |
|---|---|---|
| S0 | Control de ruido: SSD baseline con otra semilla (`SEED + 1`) | — |
| S1 / S2 / S3 / S4 | SSD con volteo horizontal / volteo vertical / rotación 90° / jitter de color (±25 %) | Aumento de datos |
| S5 | SSD con LR del backbone × 0,1 | Transfer learning |
| S6 / S7 | TTA en SSD: original + H-flip / original + H-flip + V-flip (fusión WBF) | Inferencia |
| C1 | Cascade con LR × 10 (0,00025 → 0,0025) | Hiperparámetros |
| C2 / C3 | Cascade con volteo vertical / jitter de color | Aumento de datos |
| E1 | Ensemble WBF de ambos baselines | Ensemble |
| M1 | SSD con volteo horizontal + color a la vez | Fusión de mejoras |
| E2 / E3 | Ensemble WBF de C1 + SSD baseline / C1 + M1 | Ensemble |

Cada experimento cambia una sola cosa respecto al baseline de su detector. Los pesos y el umbral de IoU de los ensembles se eligen con una rejilla solo en validación.

---

## 5. Reproducibilidad

- Semilla global `SEED = 2710` (`random`, `numpy`, `torch`, `torch.cuda`, `PYTHONHASHSEED`) mediante `seed_everything()`; cuDNN en modo determinista (`deterministic=True`, `benchmark=False`).
- `DataLoader` con `generator` fijo y semilla por worker derivada de `torch.initial_seed()`, de modo que el aumento de datos es reproducible pero distinto en cada época.
- Todos los experimentos usan los mismos datos, la misma semilla, los mismos umbrales de inferencia (`score_thresh = 0,001`, `NMS IoU = 0,5`, `MAX_DETS = 25`) y la misma evaluación (`evaluate_coco`, basada en `pycocotools`).
- Los tiempos de inferencia se miden con un único protocolo (`time_inference`): lote de 1 imagen, imágenes ya en memoria, calentamiento previo y sincronización de GPU. En TTA y ensembles incluye todas las pasadas más la fusión WBF.
- El control de semilla (S0) mide el ruido entre ejecuciones: 0,73 puntos de mAP. Una mejora solo se considera clara si lo supera tanto en val como en test.
- Aun con semillas fijas, pueden aparecer pequeñas diferencias entre GPUs o versiones de librerías.

### Configuración de los baselines

| | SSD300-VGG16 | Cascade R-CNN R-50-FPN |
|---|---|---|
| Optimizador | SGD (momentum 0,9, weight decay 5e-4) | SGD (por defecto de Detectron2) |
| LR inicial | 0,002, ÷10 cada 5 épocas (StepLR) | 0,00025, ÷10 al 70 % y 90 % |
| Duración | 15 épocas, lote de 4 | 5300 iteraciones (≈ 10 épocas), lote de 2, calentamiento de 1000 it. |
| Entrada | 300×300 | 800 px lado corto (multiescala en train) |
| Aumento de datos | ninguno | el de Detectron2 por defecto (volteo horizontal + multiescala) |
| Selección de checkpoint | Menor pérdida en val | Último checkpoint (`model_final.pth`) |

---

## 6. Resultados principales (test)

| Modelo | mAP@[.5:.95] | mAP@.5 | mAP@.75 | ms/img |
|---|:---:|:---:|:---:|:---:|
| SSD300 baseline | 65,4 | 93,5 | 79,4 | 36 |
| Cascade R-CNN baseline | 65,5 | 91,8 | 80,0 | 172 |
| C1: Cascade con LR × 10 | 69,6 | 94,9 | 85,9 | 170 |
| E2: C1 + SSD baseline (WBF) | **71,0** | 95,6 | 85,9 | 214 |

- Los dos baselines están empatados en precisión, pero SSD300 es ≈ 4,7× más rápido y tiene ≈ 2,8× menos parámetros (24,3 M frente a 69,1 M).
- Las únicas mejoras que superan el umbral de ruido son C1, E1 y los ensembles E2 y E3. El volteo vertical, la rotación de 90°, el TTA con volteo vertical y el LR reducido del backbone de SSD (S5, −7,09) empeoran los resultados.
- Dificultades que persisten: la clase `Ready` (localización fina y confusión con `young`) y la confusión `germination` ↔ `pod`.

Las tablas completas, las curvas PR, las matrices de confusión y los ejemplos cualitativos están en los cuadernos y en `figs/` dentro de los zips.

---

## 7. Solución de problemas típicos

| Problema | Solución |
|---|---|
| `ModuleNotFoundError: detectron2` tras instalarlo | Reiniciar el kernel y ejecutar desde la celda de imports. |
| Falla la descarga del dataset o de los pesos | Comprobar que Internet está activado en la sesión de Kaggle. |
| Se agota el tiempo de sesión | Repartir los experimentos con `RUN` y `CASCADE_EXPERIMENTS` y encadenar sesiones con *Add Input → Notebook Output*. |
| Los baselines se reentrenan en el cuaderno de mejoras | No se añadió como *Input* la salida del cuaderno de baselines. |
| Quiero repetir un experimento | Borrar su checkpoint/predicciones en `work/` (por ejemplo, `work/ckpt/ssd_S1_hflip.pth`) o su carpeta en `work/d2/`, y su fila en `results.csv`. |
