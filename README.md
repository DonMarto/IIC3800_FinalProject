# Sincronización y conectividad dinámica en EEG (PLV y DTF)

Proyecto final IIC3800. Clasificación de condiciones de escucha (italiano, español y japonés, al derecho y al revés)
a partir de conectividad de EEG (PLV y DTF), con regresión logística y redes neuronales de grafos (GATv2, HeteroGAT,
BrainGB) y LaBraM. Cualqueir problema con su ejecución, consultar a m.alcantara@uc.cl

Este proyecto se realizó con uso de Claude Code (Opus 5.5, esfuerzo medio) para la elaboración de código. La formulación
teórica de las diferentes partes del proyecto, planteamiento de las hipótesis, y posibles interpretaciones se realizaron
de manera externa (basado en conocimiento propio, conocimientos del curso, y con ayuda parcial de Claude Desktop Opus 5.5, 
esfuerzo medio, principalmente usado para la búsqueda de bibliografía, y de proyectos similares). De esta manera, se 
mantiene autonomía a Claude Code, y solo es usado para ahorrar tiempo de programación, y poder monitorear errores de 
códigos que tardan horas en correr.

> Este documento detalla las diferentes consideraciones para correr el código del informe final, y posiblemente el resto
> del repositorio. En caso de no querer leer el README completo, para correr los códigos usados para la entrega final,
> debería bastar correr los siguientes comandos en la consola del entorno de MNE. Considere que esto descargará algunas
> librerías al entorno, repositorios de GitHub (~500MB), se crearán los tensores de datos (~200GB), y se correrán y
> tabularán los modelos descritos (un total de ~8h de cómputo con GPU mi RTX4050, paralelizando donde es posible).:

```
pip install requirements_gnn.txt
mkdir external
pushd external
git clone https://github.com/HennyJie/BrainGB.git
git clone https://github.com/935963004/LaBraM.git
popd
python -m ncc_utils.final_run --queue data
python -m ncc_utils.final_run --chain lr labram gat braingb restrict hgat restrict_hgat
python -m ncc_utils.final_tables
```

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

## 3. Ejecución de códigos para la entrega final

### 3.1 Rutas a ajustar

El código se escribió con las salidas y los repositorios externos en un disco aparte (`D:/...`). Antes de ejecutar,
hay que apuntar estas constantes a carpetas del equipo propio, por ejemplo dentro del proyecto:

| Archivo | Constante | Qué es | Sugerencia |
|---|---|---|---|
| `ncc_utils/final_data.py` | `OUT` | carpeta con las salidas de los códigos (~17 GB) | `"output/final"` |
| `ncc_utils/final_data.py` | `DATA_DIR` | datos `.set` | `"data"` (si la ruta no existe, ya cae en `data/` automáticamente) |
| `ncc_utils/final_data.py` | `GNN_SPLIT` | partición fija para la comparación | `"output/gnn/subject_split.json"` |
| `ncc_utils/final_data.py` | `SFP` | posiciones de electrodos | `"data/GSN-HydroCel-129.sfp"` |
| `ncc_utils/final_labram.py` | `LABRAM_DIR` | repositorio de LaBraM | `"external/LaBraM"` |
| `ncc_utils/gnn_data.py` | `OUT`, `EXTERNAL` | salidas de GNN anterior y repositorios externos (LaBraM y BrainGB) | `"output"`, `"external"` |

Las rutas relativas se resuelven desde la raíz del proyecto, que es desde donde se deben ejecutar los comandos.

### 3.2 Dependencias externas

- **LaBraM:** clonar el [repositorio oficial](https://github.com/935963004/LaBraM) en la carpeta external.
  El código usa `modeling_finetune.py`, `utils.py` (vocabulario de electrodos) y el checkpoint
  `checkpoints/labram-base.pth`.
- **BrainGB:** clonar el [repositorio oficial](https://github.com/HennyJie/BrainGB) en la carpeta de external.
  No se usa de manera explícita, dado que el repositorio no cuenta con pesos preentrenados, sino que define únicamente
  una estructura de red.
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
   ambos procesos detenidos sin error. NOTA: este primer código genera ~200GB de espacio, así que es necesario
   tener almacenamiento disponible para correrlo (y por consecuencia los códigos siguientes). El grosor de esto
   son los tensores de PLV y DTF. Intenté realizarlo en memoria o de manera dinámica (ir eliminando los archivos
   una vez ya son usados), pero aumentaba drásticamente los tiempos de cómputo, ya que el código debería, para
   cada modelo, calcular uno o más de estos tensores, luego correr el código que depende de ellos, y descartarlos
   (aún cuando serían útiles por otros modelos).
3. **Modelos** (~6–8 h con GPU): las 2012 corridas, en el orden de las colas indicadas. Se puede lanzar el mismo
   comando en dos terminales para usar dos trabajadores; cada grupo de corridas lo toma uno solo (archivos de
   bloqueo en `OUT/locks`). También se puede filtrar por partición y tarea con `cola:partición:tarea`, por ejemplo
   `gat:across:itfw_spfw`.
4. **Tablas:** CSV de resultados en `OUT/tables/`.

Todo es reanudable: las corridas con `metrics.json` y los grupos con `.done` se saltan. Si un proceso se interrumpe
y deja un archivo `.lock2` huérfano, se puede borrar o usar `--reclaim`. Para repetir desde cero, basta con cambiar
`OUT` a una carpeta vacía.

Cada archivo `ncc_utils/final_*.py` comienza con un docstring con sus decisiones de diseño. El registro detallado
de la batería (decisiones, problemas y estado) está en `notes/final_notes.md`.

## 4. Versiones de anteriores del proyecto
Se decidió crear un flujo único para el proyecto final, con el fin de asegurar que todos los modelos tengan la misma
estructura (lean el mismo tipo de datos, tengan los mismos supuestos, etc.). Estos son los archivos final_*.py.

Esto significa que todos los otros archivos en ncc_utils, así como los jupyter notebooks fueron usados para versiones 
anteriores del proyecto. Se mantienen en el proyecto por completitud, pero no fueron ejecutadas ni utilizadas para 
los resultados del informe final. Mayor detalle de los archivos se encuentra en el README de ncc_utils, así como
en los docstrings de cada archivo por separado.


### `ncc_utils/` (no usados para el batch final)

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

- `notes/`: Contiene tres cosas.
  Primero, los archivos que realicé para la presentación parcial (el ppt propiamente tal).
  Segundo, instrucciones para Claude Code. Al realizarlo en un archivo externo, puedo leerlo e iterarlo de manera externa.
  Esto me asegura que aquello que genere Claude Code sea lo que yo definí, y poder entenderlo, justificarlo, y haberlo
  planteado yo, por lo que Claude se encargaría únicamente de escribir el código descrito en esos archivos.
  Tercero, archivos de notas de trabajo. Estos los genera Claude Code al terminar un batch de trabajo. Esto me permite
  evaluar rápidamente los resultados, y posibles decisiones que tomó Claude sin mi aprobación explícita (en caso de haber
  sido impreciso en los archivos de instrucciones), para poder iterar y lograr lo que en verdad buscaba realizar.
- `report/`: informe en LaTeX.
- `example/`: código de ejemplo del curso, principalmente para DTF.
- `directory_weight.py`: utilidad para listar los archivos de una carpeta agrupados por tipo y tamaño, el cual fue
  usado en un checkeo que hice. Algunos resultados generaban datos del mismo peso entre categorías, y quería revisar
  que eso no fuese una regla general (puesto que podría implicar que extraje mal los datos). Esto resultó solo ocurrir
  para el sujeto 01, y a lo largo de tres categorías (exactamente las que estaba revisando).
