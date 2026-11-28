"""Dataset-level helpers: compute / save / load connectivity per subject and condition.

``method="sdtf"`` (default, sliding-window DTF) or ``method="splv"`` (sliding / global PLV).
"""

from __future__ import annotations

import os
import time
import warnings

from .data_io import DEFAULT_DATA_DIR, get_epochs, iter_conditions
from .sdtf import SDTF, SDTFResult, _COMPUTE_KEYS

METHODS = ("sdtf", "splv")


def _method(method):
    """(estimator class, result class, compute-keyword names) of a method."""
    if method == "sdtf":
        return SDTF, SDTFResult, _COMPUTE_KEYS
    if method == "splv":
        from .splv import COMPUTE_KEYS, SPLV, SPLVResult
        return SPLV, SPLVResult, COMPUTE_KEYS
    raise ValueError(f"method must be one of {METHODS}, got {method!r}")


def result_stem(out_dir: str, subj: str, lang: str, direction: str, tag: str = "sdtf") -> str:
    """Path (without extension) of a result: ``<out_dir>/s<subj>/<tag>_s<subj>_<lang><dir>``."""
    return os.path.join(out_dir, f"s{subj}", f"{tag}_s{subj}_{lang}{direction}")


def compute_condition(subj, lang, direction, data_dir=DEFAULT_DATA_DIR, method="sdtf", **kwargs):
    """Load one subject/condition and compute its connectivity.

    kwargs as in :func:`ncc_utils.sdtf` (``method="sdtf"``) or :func:`ncc_utils.splv`
    (``method="splv"``).
    """
    Estimator, _, keys = _method(method)
    epochs = get_epochs(subj, lang, direction, data_dir=data_dir)
    compute_kw = {k: kwargs.pop(k) for k in list(kwargs) if k in keys}
    res = Estimator(epochs, **kwargs).compute(**compute_kw)
    res.params.update(subject=subj, language=lang, direction=direction,
                      n_epochs=len(epochs))
    if compute_kw.get("out_path"):
        res.save(compute_kw["out_path"])  # refresh metadata with subject info
    return res


def run_all(out_dir, subjects=None, languages=None, directions=None, overwrite=False,
            data_dir=DEFAULT_DATA_DIR, tag=None, method="sdtf", **kwargs):
    """Compute and save the connectivity of every subject/condition to ``out_dir``.

    Each result is written as ``<out_dir>/s<subj>/<tag>_s<subj>_<lang><dir>.npy`` + ``.json``
    through a memory map (never fully held in RAM); ``tag`` defaults to the method name.
    Existing results are skipped unless ``overwrite=True``. Returns the list of written stems.
    """
    _method(method)  # validate early
    tag = method if tag is None else tag
    os.makedirs(out_dir, exist_ok=True)
    with warnings.catch_warnings():
        warnings.simplefilter("once")  # e.g. the data-rank warning is shown only once per run
        return _run_all(out_dir, subjects, languages, directions, overwrite, data_dir, tag,
                        dict(kwargs, method=method))


def _run_all(out_dir, subjects, languages, directions, overwrite, data_dir, tag, kwargs):
    written = []
    for s, l, d in iter_conditions(subjects, languages, directions):
        stem = result_stem(out_dir, s, l, d, tag)
        if not overwrite and os.path.exists(stem + ".json"):
            print(f"skip {stem} (exists)")
            continue
        t0 = time.perf_counter()
        res = compute_condition(s, l, d, data_dir=data_dir, out_path=stem, **kwargs)
        print(f"{stem}: {res.values.shape} in {time.perf_counter() - t0:.1f} s")
        del res
        written.append(stem)
    return written


def load_condition(out_dir, subj, lang, direction, tag=None, mmap_mode="r", method="sdtf",
                   **selection):
    """Load a result written by :func:`run_all` (``tag`` defaults to the method name).

    Without ``selection`` the values are memory-mapped (nothing is read until indexed).
    With ``selection`` (``tmin``, ``tmax``, ``fmin``, ``fmax``, ``bands``, ``sources``,
    ``targets``) only that snippet is read into RAM, e.g.
    ``load_condition(out_dir, "01", "it", "fw", fmin=8, fmax=12)``.
    """
    _, Result, _ = _method(method)
    tag = method if tag is None else tag
    return Result.load(result_stem(out_dir, subj, lang, direction, tag),
                       mmap_mode=mmap_mode, **selection)
