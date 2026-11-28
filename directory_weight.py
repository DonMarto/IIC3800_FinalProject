"""Group the files of a folder by type (extension) with their sizes.

    >>> from ncc_utils.directory_weight import directory_weight
    >>> directory_weight("output/sdtf_125hz/s01")
    {'.json': [('sdtf_s01_itbw.json', 2996), ...], '.npy': [('sdtf_s01_itbw.npy', 69492944), ...]}

Also usable from the command line: ``python -m ncc_utils.directory_weight <folder>``.
"""

from __future__ import annotations

import os
import math

NO_EXTENSION = ""  # key used for files without an extension


def directory_weight(folder: str) -> dict[str, list[tuple[str, int]]]:
    """Return ``{extension: [(file_name, size_in_bytes), ...]}`` for the files in ``folder``.

    Only files directly inside ``folder`` are considered (subfolders are ignored).
    Extensions are lower-cased and include the dot (``".npy"``); files without an extension
    go under ``""``. Each list is sorted by file name.
    """
    if not os.path.isdir(folder):
        raise NotADirectoryError(f"Not a folder: {folder}")
    result: dict[str, list[tuple[str, int]]] = {}
    with os.scandir(folder) as entries:
        for entry in entries:
            if not entry.is_file():  # skips subfolders
                continue
            ext = os.path.splitext(entry.name)[1].lower() or NO_EXTENSION
            result.setdefault(ext, []).append((entry.name, math.ceil(entry.stat().st_size/1024)))
    for files in result.values():
        files.sort()
    return result


if __name__ == "__main__":
    import sys
    from pprint import pprint
    for fold in ["itfw", "itbw", "jafw", "jabw", "spfw", "spbw"]:
        dw_dict = directory_weight(f"data/{fold}")
        for data_ty in [".fdt", ".set"]:
            print(f"Folder {fold} - Data {data_ty}")
            pprint([elem[1] for elem in dw_dict[data_ty]])
    # pprint(dw_dict)
