# ROIs for the single-epoch features

Seeds: the 3 electrodes of each original ROI (`features.ROIS` via `HYDROCEL128_1010`). Each ROI is grown as a ball around the centroid of its seeds (3-D positions, MNE `GSN-HydroCel-129` montage, identical up to scale to the .sfp files): the ROIs take turns adding their nearest electrode not yet in any ROI until each has 10, so no electrode is in two ROIs.

| ROI | radius (mm) | electrodes (seeds in bold) |
|---|---|---|
| LF | 50 | **E24** (F3), **E33** (F7), **E34** (FT7), E27 (F5), E28 (FC5), E26 (AF7), E35 (FCC5h), E23 (AF3), E20 (FFC3h), E29 (FC3) |
| RF | 50 | **E124** (F4), **E122** (F8), **E116** (FT8), E123 (F6), E117 (FC6), E2 (AF8), E110 (FCC6h), E3 (AF4), E118 (FFC4h), E111 (FC4) |
| LT | 50 | **E45** (T7), **E57** (TP9), **E46** (TP7), E50, E58 (P7), E39, E40, E51 (P5), E64 (P9), E47 (CP5) |
| RT | 50 | **E108** (T8), **E100** (TP10), **E102** (TP8), E101, E96 (P8), E115, E109, E97 (P6), E95 (P10), E98 (CP6) |
| CP | 45 | **Cz** (Cz), **E62** (Pz), **E55** (CPz), E54 (CPP1h), E79 (CPP2h), E31 (CCP1h), E80 (CCP2h), E61, E78, E87 (CP2) |

Names: official EGI 10-10 equivalents, else nearest 10-05 position (`features.HYDROCEL128_NAMES`); blank = no 10-05 position nearby.

Note: the grown ROIs include the official EGI FC5 / FC6 / CP5 / CP6 electrodes (E28 / E117 / E47 / E98), which differ from the seeds' E34 / E116 / E46 / E102.
