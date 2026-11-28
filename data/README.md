# IIC3800 – Datos de EEG (habla: hacia adelante vs. hacia atrás)

Registros de EEG de 19 participantes adultos escuchando frases en tres idiomas,
reproducidas normalmente (hacia adelante) o invertidas en el tiempo (hacia atrás).

Los participantes se identifican solo con códigos (`s01`–`s20`). Se eliminaron
todos los nombres y fechas de registro: los tiempos de los eventos se
desplazaron para que cada sesión comience el 2000-01-01 a las 00:00:00. Las
*diferencias* de tiempo entre eventos se mantienen exactas.

## Estructura de carpetas

| Carpeta | Idioma    | Dirección       | Contenido | Tamaño |
|---------|-----------|-----------------|-----------|--------|
| `itfw/` | italiano  | hacia adelante  | épocas | 1,2 GB |
| `itbw/` | italiano  | hacia atrás     | épocas | 1,3 GB |
| `spfw/` | español   | hacia adelante  | épocas | 1,3 GB |
| `spbw/` | español   | hacia atrás     | épocas | 1,3 GB |
| `jafw/` | japonés   | hacia adelante  | épocas | 1,3 GB |
| `jabw/` | japonés   | hacia atrás     | épocas | 1,3 GB |

Cada carpeta de condición contiene un par de archivos por participante:
`epch_prp_sXX_renamed.set` + `epch_prp_sXX_renamed.fdt`.

**Datos faltantes**
- El participante `s07` fue eliminado del conjunto de datos por tener datos
  incompletos.
- `s12` no tiene datos en `itfw/`.

## Parámetros del registro

- 129 canales, red EGI HydroCel Geodesic Sensor Net (128 + referencia en el vértex)
- Frecuencia de muestreo: 500 Hz
- Épocas: de −1,5 s a +3,5 s alrededor del inicio de cada frase (2500 muestras),
  referencia promedio, entre 24 y 36 épocas por participante y condición

## Formato de los archivos

El archivo `.set` contiene los metadatos (canales, eventos, …) y el archivo
`.fdt` contiene la señal. **Mantén siempre cada par `.set`/`.fdt` juntos en la
misma carpeta y no les cambies el nombre.**

### Cargar los datos en Python (MNE)

```python
# pip install mne
import mne

epochs = mne.io.read_epochs_eeglab("itfw/epch_prp_s01_renamed.set")
X = epochs.get_data()          # forma: (n_épocas, 129, 2500), en volts
print(epochs)
```

## Cómo obtener los datos

Los datos están en una carpeta de OneDrive compartida solo con cuentas UC
(el link está en Canvas; inicia sesión con tu cuenta `@uc.cl` / `@estudiante.uc.cl`).

1. Descarga solo los `.zip` de las condiciones que necesites (`itfw.zip`,
   `itbw.zip`, `spfw.zip`, `spbw.zip`, `jafw.zip`, `jabw.zip`; ~1,3 GB cada
   uno).
   Descarga cada archivo `.zip` por separado (no la carpeta completa).
2. Descarga también `SHA256SUMS.txt` y verifica que los archivos llegaron
   completos (en la carpeta donde descargaste los `.zip`):

   ```bash
   sha256sum -c SHA256SUMS.txt                    # Linux
   shasum -a 256 -c SHA256SUMS.txt                # macOS
   ```
   ```powershell
   Get-FileHash itfw.zip -Algorithm SHA256        # Windows: compara con SHA256SUMS.txt
   ```
3. Descomprime todos los `.zip` en una misma carpeta, por ejemplo `IIC_3800/`.

**¿Prefieres Google Colab?** Sube a tu propio Google Drive los `.zip` que
necesites, descomprímelos en Colab y carga los datos desde ahí:

```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q mne
!unzip -q /content/drive/MyDrive/itfw.zip -d /content/IIC_3800

import mne
epochs = mne.io.read_epochs_eeglab('/content/IIC_3800/itfw/epch_prp_s01_renamed.set')
```

## Condiciones de uso

Estos datos provienen de participantes humanos y se entregan **solo para uso en
el curso IIC3800**. No los redistribuyas, no los subas a repositorios públicos
y no intentes reidentificar a los participantes.
