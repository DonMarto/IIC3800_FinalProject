# `ncc_utils`

Módulos del proyecto, agrupados por el tipo de corrida al que pertenecen. Aquí se resume qué hace cada archivo.
**Los detalles (decisiones de diseño, parámetros, formato de las salidas y modo de uso) están en el docstring al
inicio de cada archivo**, y los de cada función, en su propio docstring. Todos se ejecutan desde la raíz del proyecto
(por ejemplo `python -m ncc_utils.final_run`). Las rutas fijas a `D:/...` se explican en el `README.md` principal.

## 1. Batería final (`final_*.py`)

Conectividad por época (PLV y DTF; 50 canales en 5 ROIs, 5 bandas, 6 definiciones de tiempo), cuatro tareas, dos
particiones y ocho familias de modelos bajo un mismo régimen de evaluación. Es la batería del informe. Salidas en
`output/final/`; registro en `notes/final_notes.md`.

| Archivo | Qué hace |
|---|---|
| `final_data.py` | Capa de datos: definiciones (ROIs, bandas, casos de tiempo, tareas, restricciones), PLV y DTF por época en GPU, cachés de EEG (250 Hz para los GAT, 200 Hz para LaBraM), nombres de electrodos para LaBraM, índice de épocas, medias por sujeto, particiones y funciones de carga. Se ejecuta con `final_run --queue data`. |
| `final_run.py` | Punto de entrada. Ordena el trabajo en colas (`lr`, `labram`, `gat`, `braingb`, `restrict`, `hgat`, `restrict_hgat`) y grupos; los trabajadores toman cada grupo con archivos de bloqueo, de modo que pueden correr varios en paralelo. Incluye el límite adaptativo de épocas y `--bench` (tiempos sintéticos). |
| `final_lr.py` | Regresión logística L2 (estática, promedio temporal y dinámica completa), resuelta de forma exacta mediante el kernel lineal calculado por bloques en GPU; elige `C` en validación. |
| `final_labram.py` | LaBraM sobre EEG crudo: congelado (embeddings + la misma regresión logística) y ajustado (entrena todos los pesos con decaimiento por capa). |
| `final_braingb.py` | Red estilo BrainGB entrenada desde cero (perfiles de conexión, mensajes nodo-arista, lectura por concatenación). |
| `final_gat.py` | GATv2 denso: nodos con el EEG del canal, aristas con la conectividad (promediada en el tiempo o completa). |
| `final_hgat.py` | GAT heterogéneo: 5 tipos de nodo (ROIs), 25 relaciones, atención por relación y atención entre relaciones (pesos interpretables por par de ROIs). |
| `final_nn.py` | Maquinaria común de las redes: entrenamiento con detención temprana, codificador de EEG, estandarización y carga por lotes. |
| `final_eval.py` | Régimen de evaluación común: métricas, umbral binomial, prueba del signo, tabla de seis condiciones y guardado de cada corrida (`metrics.json`, `preds.csv.gz`). |
| `final_tables.py` | Reúne todas las corridas en tablas CSV (`output/final/tables/`): resumen por celda, pivotes por tarea, seis condiciones, por sujeto, restringidas y pesos de relación. |

Orden de ejecución: `final_run --queue data` → `final_run --chain ...` → `final_tables`.

## 2. Primera batería GNN (`gnn_*.py`, `epochwise.py`, `linear_baselines.py`)

Siete modelos (GATv2, LaBraM-A/B, BrainGB) para ITFW vs SPFW entre sujetos, a nivel de sujeto (conectividad
agrupada) y de época, con controles pre-estímulo y nulos de permutación. Salidas en `output/gnn/` y
`output/epochwise/`; registro en `notes/gnn_notes.md`.

| Archivo | Qué hace |
|---|---|
| `epochwise.py` | Conectividad de época única anterior (ventanas de 0.5 s cada 50 ms, con el evocado del registro restado): SPLV de 129 canales y SPLV/SDTF por ROI. Define las ROIs de 10 electrodos (`ROIS10`) y las 5 bandas (`BANDS5`), que la batería final reutiliza. |
| `gnn_data.py` | Capa de datos de esta batería: partición fija (semilla 42; la reutiliza la batería final), cachés de conectividad y EEG, centrado y estandarización por pliegue, topología top-k. También el vocabulario de electrodos de LaBraM. |
| `gnn_train.py` | Entrenamiento y evaluación genéricos (etapas, detención temprana, métricas, tablas) y línea de comandos de la batería. |
| `gnn_gatv2.py` | Modelo 1: GATv2 desde cero. |
| `gnn_labram_a.py` | Modelos 2–3: LaBraM-A congelado y ajustado, con la conectividad como tokens (uno por electrodo). |
| `gnn_labram_b.py` | Modelos 4–5: LaBraM-B congelado y ajustado (EEG crudo → LaBraM → GATv2). |
| `gnn_braingb.py` | Modelos 6–7: GCN oficial de BrainGB, congelado (aleatorio) y ajustado. |
| `gnn_null.py` | Nulo por permutación de etiquetas dentro de cada sujeto, para la validación cruzada por tríos. |
| `linear_baselines.py` | Líneas base lineales (al estilo del esquema 30) sobre las entradas de esta batería. Quedó incompleta. |

## 3. Esquemas de clasificación (`schemes.py`)

| Archivo | Qué hace |
|---|---|
| `schemes.py` | Define y ejecuta los 47 esquemas (qué se entrena con qué y sobre qué se prueba): entre sujetos (LOSO) e intra-sujeto (bloques de tiempo), controles pre-estímulo, variantes de características y clasificadores, y prueba de permutación. Guarda cada esquema en `output/schemes/<NN_nombre>/` y arma `schemes_report.pdf`. Se usa desde `schemes.ipynb` y `schemes_itfw_pairs.ipynb`. |

## 4. Resto

### Núcleo: datos y estimadores de conectividad

| Archivo | Qué hace |
|---|---|
| `data_io.py` | Carga de los archivos EEGLAB y rechazo de épocas (100 µV pico a pico); lista de los 14 sujetos usados. Lo usa todo el proyecto. |
| `connectivity.py` | Maquinaria común de los estimadores: manejo de entradas, contenedor de resultados `values[ventana, origen, destino, frecuencia]`, guardado y carga en memoria mapeada. |
| `mvar.py` | Ajuste de modelos autorregresivos multivariados (mínimos cuadrados con ridge), estabilidad y criterios de información. |
| `spectral.py` | Medidas dirigidas en frecuencia a partir del MVAR: matriz de transferencia, DTF, ffDTF y dDTF. |
| `sdtf.py` | SDTF: DTF de ventana móvil, agrupando todas las épocas de un registro (análisis principal). |
| `splv.py` | SPLV: PLV de ventana móvil (o global) con ondículas de Morlet, agrupando épocas. La batería final reutiliza de aquí las ondículas. |
| `pipeline.py` | Cálculo, guardado y carga de SDTF/SPLV para todos los sujetos y condiciones. |

### Análisis principal

| Archivo | Qué hace |
|---|---|
| `features.py` | Paso 1: características por banda y ROI (3 electrodos) para cada ventana a partir de SDTF/SPLV; tabla de características; mapeos de electrodos HydroCel a nombres 10-10/10-05. |
| `classification.py` | Pasos 2–3: regresión logística LOSO sobre las características por ventana, con `C` elegido por validación agrupada por sujeto y prueba de permutación. |
| `stats.py` | Estadística no paramétrica pareada: Wilcoxon sobre las cinco interacciones preespecificadas y comparación de modelos. |
| `report.py` | Informe PDF del análisis principal (lee los resultados guardados; no recalcula). |

### Exploración y utilidades

| Archivo | Qué hace |
|---|---|
| `explore.py` | Carga de resultados guardados (análisis principal, esquemas, tablas) y gráficos para los notebooks, incluidos mapas de cabeza de las ROIs. |
| `plotting.py` | Gráficos de resultados de conectividad (SDTF/SPLV). |
| `profiling.py` | Reporte de tiempos de cómputo y uso de memoria. |
| `mirror_output.py` | Copia la estructura de la carpeta de salidas externa a `output/` (un `.gitkeep` por carpeta) junto con los archivos livianos; los pesados (`.npy`, `.npz`) se omiten. |
| `__init__.py` | Expone directamente en `ncc_utils` las funciones del núcleo: carga de datos (`get_epochs`, `SUBJECTS`, ...), MVAR, medidas espectrales, `sdtf`, `splv` y el pipeline. |
