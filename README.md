# Sincronización y conectividad dinámica en EEG (PLV y DTF)

Proyecto final IIC3800. Clasificación de condiciones de escucha (italiano, español y japonés, al derecho y al revés)
a partir de conectividad de EEG (PLV y DTF), con regresión logística y redes neuronales de grafos (GATv2, HeteroGAT,
BrainGB) y LaBraM.

## 1. Entorno

El proyecto usa la instalación de **MNE-Python (Python 3.13)** como base, más un entorno virtual que agrega PyTorch
(CUDA), `torch_geometric`, `timm` y `einops`. Los paquetes adicionales están en `requirements_gnn.txt`.

**Opción A: script (crea el entorno completo).** Desde la raíz del proyecto, en PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File setup_gnn_env.ps1 -MnePython "<ruta a MNE>\python.exe" -EnvDir "<carpeta del entorno>"
```

Crea un venv con `--system-site-packages` sobre MNE (reutiliza mne, numpy, scipy, scikit-learn y pandas), instala
`requirements_gnn.txt` y verifica que torch vea la GPU.

**Opción B: a mano.**

```powershell
<ruta a MNE>\python.exe -m venv --system-site-packages <carpeta del entorno>
<carpeta del entorno>\Scripts\python.exe -m pip install -r requirements_gnn.txt
```

También se puede instalar `requirements_gnn.txt` directamente en el Python de MNE, sin crear un venv.

Requisitos: conexión a internet (la rueda de PyTorch pesa varios GB) y, para usar la GPU, un driver NVIDIA compatible
con CUDA 13.0. Sin GPU todo funciona, pero en CPU y mucho más lento.

## 2. Datos y preprocesamiento

Los datos (archivos EEGLAB `.set` + `.fdt`) van en `data/`, una carpeta por condición (ver `data/README.md`):

```
data/itfw/epch_prp_s01_renamed.set (+ .fdt)
data/itbw/...   data/spfw/...   data/spbw/...   data/jafw/...   data/jabw/...
```

Los datos llegan ya preprocesados (ICA, filtro pasa-bajos de 40 Hz, referencia promedio y línea base en
$[-1, 0]$ s). **No hay un paso de preprocesamiento que ejecutar.** La eliminación de épocas y sujetos se aplica
automáticamente al cargar, en `ncc_utils/data_io.py`:

- **Épocas:** `get_epochs()` descarta toda época con amplitud pico a pico mayor que 100 µV
  (`DEFAULT_REJECT = dict(eeg=100e-6)`, vía `epochs.drop_bad` de MNE). Quedan 2702 de 2831 épocas.
- **Sujetos:** `SUBJECTS` lista los 14 sujetos usados. Se excluyen 02, 09, 17 y 20 (pierden más de dos tercios de
  sus épocas con ese umbral) y 12 (sin ITFW). El 07 no existe en los datos. El análisis que justifica estas
  exclusiones está en `exploratory_2.ipynb`.

Para cambiar el umbral o los sujetos, basta con editar esas dos constantes.

## 3. Ejecutar la batería final

### 3.1 Rutas a ajustar

El código se escribió con las salidas y los repositorios externos en un disco aparte (`D:/...`). Antes de ejecutar,
hay que apuntar estas constantes a carpetas del equipo propio, por ejemplo dentro del proyecto:

| Archivo | Constante | Qué es | Sugerencia |
|---|---|---|---|
| `ncc_utils/final_data.py` | `OUT` | salidas de la batería final (~17 GB) | `"output/final"` |
| `ncc_utils/final_data.py` | `DATA_DIR` | datos `.set` | `"data"` (si la ruta no existe, ya cae en `data/` automáticamente) |
| `ncc_utils/final_data.py` | `GNN_SPLIT` | partición fija entre sujetos (ver 3.2) | `"output/gnn/subject_split.json"` |
| `ncc_utils/final_data.py` | `SFP` | posiciones de electrodos | `"data/GSN-HydroCel-129.sfp"` |
| `ncc_utils/final_labram.py` | `LABRAM_DIR` | repositorio de LaBraM | `"external/LaBraM"` |
| `ncc_utils/gnn_data.py` | `OUT`, `EXTERNAL` | salidas de la batería GNN anterior y repositorios externos (la batería final lee de aquí el vocabulario de LaBraM) | `"output"`, `"external"` |

Las rutas relativas se resuelven desde la raíz del proyecto, que es desde donde se deben ejecutar los comandos.

### 3.2 Dependencias externas

- **LaBraM:** clonar el repositorio oficial (<https://github.com/935963004/LaBraM>) en la carpeta de `LABRAM_DIR`.
  El código usa `modeling_finetune.py`, `utils.py` (vocabulario de electrodos) y el checkpoint
  `checkpoints/labram-base.pth`.
- **Partición entre sujetos:** la batería final reutiliza la partición de la batería GNN anterior (semilla 42;
  prueba: 01, 14, 16; validación: 03, 15). Si `GNN_SPLIT` no existe, se genera con:

  ```powershell
  python -c "from ncc_utils.gnn_data import subject_split; subject_split('output/gnn/subject_split.json')"
  ```

### 3.3 Comandos

Desde la raíz del proyecto, con el entorno activado (o usando su `python.exe`):

```powershell
python -m ncc_utils.final_run --queue data
python -m ncc_utils.final_run --chain lr labram gat braingb restrict hgat restrict_hgat
python -m ncc_utils.final_tables
```

1. **Datos** (~15 min con GPU): cachés de EEG, tensores PLV/DTF de los 84 registros, medias por sujeto y
   particiones. Conviene ejecutarlo solo: compartir la GPU con un entrenamiento puede saturar la memoria y dejar
   ambos procesos detenidos sin error.
2. **Modelos** (~6–8 h con GPU): las 2012 corridas, en el orden de las colas indicadas. Se puede lanzar el mismo
   comando en dos terminales para usar dos trabajadores; cada grupo de corridas lo toma uno solo (archivos de
   bloqueo en `OUT/locks`). También se puede filtrar por partición y tarea con `cola:partición:tarea`, por ejemplo
   `gat:across:itfw_spfw`.
3. **Tablas:** CSV de resultados en `OUT/tables/`.

Todo es reanudable: las corridas con `metrics.json` y los grupos con `.done` se saltan. Si un proceso se interrumpe
y deja un archivo `.lock2` huérfano, se puede borrar o usar `--reclaim`. Para repetir desde cero, basta con cambiar
`OUT` a una carpeta vacía.

Cada archivo `ncc_utils/final_*.py` comienza con un docstring con sus decisiones de diseño. El registro detallado
de la batería (decisiones, problemas y estado) está en `notes/final_notes.md`.

## 4. Otras partes del proyecto

### `ncc_utils/` (no usados por la batería final)

| Archivo | Contenido |
|---|---|
| `connectivity.py`, `mvar.py`, `spectral.py` | maquinaria común de conectividad: ajuste MVAR, DTF/ffDTF/dDTF, contenedor de resultados |
| `sdtf.py`, `splv.py` | SDTF y SPLV agrupando épocas (análisis principal, ventanas de 0.5 s cada 10 ms, 129 canales). `final_data.py` reutiliza de `splv.py` solo las ondículas de Morlet |
| `pipeline.py` | cálculo, guardado y carga de la conectividad agrupada por sujeto y condición |
| `features.py` | características por ROI (3 electrodos) y banda a partir de SDTF/SPLV; mapeo de electrodos a nombres 10-10 |
| `classification.py` | clasificación del análisis principal (regresión logística LOSO y permutaciones) |
| `stats.py` | estadística no paramétrica pareada: Wilcoxon sobre las cinco interacciones preespecificadas y comparación de modelos |
| `schemes.py` | los 47 esquemas de clasificación (entre e intra sujeto, controles pre-estímulo) |
| `epochwise.py` | conectividad de época única anterior (ventanas de 0.5 s, con el evocado restado). `final_data.py` reutiliza de aquí las ROIs de 10 electrodos y las bandas |
| `gnn_*.py` | primera batería de redes de grafos (GATv2, LaBraM-A/B y BrainGB a nivel de sujeto y de época, con su nulo de permutaciones). `final_data.py` reutiliza de `gnn_data.py` el vocabulario de LaBraM y la partición |
| `linear_baselines.py` | líneas base lineales de la primera batería GNN (incompletas) |
| `explore.py` | carga de resultados guardados (análisis principal, esquemas, tablas de características) y gráficos de exploración para los notebooks |
| `plotting.py` | gráficos de resultados de conectividad (SDTF, SPLV) |
| `report.py` | informe PDF del análisis principal |
| `profiling.py` | reporte de tiempos de cómputo y uso de memoria |
| `data_io.py` | carga de datos y rechazo de épocas (usado por todo el proyecto) |

### Notebooks

| Notebook | Contenido |
|---|---|
| `exploratory.ipynb` | primera carga de los datos, concatenación de épocas y rechazo de épocas de un sujeto |
| `exploratory_2.ipynb` | tasas de rechazo por sujeto, idioma y dirección: origen de las exclusiones de sujetos |
| `exploratory_3.ipynb` | intento de dDTF de época única con 129 canales (no estimable), que motivó la SDTF agrupada |
| `sdtf_analysis.ipynb`, `splv_analysis.ipynb` | desarrollo, pruebas y ejecución completa de SDTF y SPLV agrupadas |
| `results_analysis.ipynb` | resultados del análisis principal (clasificación y pesos del modelo) |
| `explore_results.ipynb` | exploración de resultados, incluido el efecto al derecho vs al revés en español |
| `schemes.ipynb`, `schemes_itfw_pairs.ipynb` | ejecución y resultados de los esquemas 1--37 y 38--47 |
| `gnn_models.ipynb` | visor y lanzador de la primera batería de redes de grafos |

### Otras carpetas

- `notes/`: instrucciones, notas de trabajo (`gnn_notes.md`, `final_notes.md`) y presentaciones parciales.
- `report/`: informe en LaTeX.
- `example/`: código de ejemplo del curso.
- `directory_weight.py`: utilidad para listar los archivos de una carpeta agrupados por tipo y tamaño.
