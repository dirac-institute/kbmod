"""Explicit, in-memory reuse of one psi/phi preparation across several searches.

``SearchRunner`` builds a new ``StackSearch`` (and so a new psi/phi array) for every call. When several
searches of one stack differ only in their search settings (starting bounds, cuts, results per pixel), the
preparation is identical each time. A ``PreparedSearch`` holds one prepared ``StackSearch`` together with a
fingerprint of the *effective* stack it was built from: the images that reach ``do_core_search`` after
color scaling and layer selection. A later search may use it only if its effective stack has the same
fingerprint; otherwise the search is rejected (the default) or the stack is prepared again.

The fingerprint covers everything the preparation reads: the number, order and shape of the layers, every
science and variance pixel (masks are NaN pixels by this point), every PSF kernel, the zeroed times and the
encoding. It does not cover search settings, which are reapplied in full for every search.

Nothing here is used unless a caller passes ``prepared=`` to ``SearchRunner``; the default path is unchanged.

Example::

    prepared = PreparedSearch()
    for config in configs_for_the_same_stack:
        results = SearchRunner().run_search(config, stack, prepared=prepared)
    prepared.close()
"""

import hashlib
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import kbmod.search as kb

logger = logging.getLogger(__name__)


class PreparedStackMismatch(ValueError):
    """The stack offered for a search is not the stack the psi/phi array was prepared from."""


def _digest(array, dtype):
    """Digest of an array's values, shape and type (the bytes the C++ preparation would read)."""
    data = np.ascontiguousarray(array, dtype=dtype)
    h = hashlib.blake2b(digest_size=16)
    h.update(str((data.shape, data.dtype.str)).encode())
    h.update(memoryview(data).cast("B"))
    return h.hexdigest()


def _default_workers():
    """Hashing threads: a Slurm allocation or OMP_NUM_THREADS if set, else 1. Never the machine's core count."""
    for name in ("KBMOD_FINGERPRINT_THREADS", "SLURM_CPUS_PER_TASK", "OMP_NUM_THREADS"):
        value = os.environ.get(name)
        if value and value.isdigit() and int(value) > 0:
            return int(value)
    return 1


def normalize_num_bytes(num_bytes):
    """-1 and 4 both mean unencoded floats."""
    num_bytes = int(num_bytes)
    if num_bytes in (-1, 4):
        return 4
    if num_bytes in (1, 2):
        return num_bytes
    raise ValueError(f"Invalid encoding size. Must be -1, 1, 2 or 4. Got {num_bytes}")


def stack_fingerprint(stack, num_bytes, workers=None):
    """Fingerprint of everything the psi/phi preparation reads from an image stack.

    Parameters
    ----------
    stack : `ImageStackPy`
        The effective stack (after any scaling and layer selection).
    num_bytes : `int`
        The psi/phi encoding (-1 or 4 for floats, 1 or 2 for scaled integers).
    workers : `int`, optional
        Threads used for hashing. Defaults to KBMOD_FINGERPRINT_THREADS, a Slurm allocation
        (SLURM_CPUS_PER_TASK) or OMP_NUM_THREADS, whichever is set first, else 1.

    Returns
    -------
    fingerprint : `dict`
        Plain values that compare equal exactly when the preparation inputs are identical.
    """
    num_times = int(stack.num_times)
    jobs = []
    for i in range(num_times):
        jobs.append((stack.sci[i], np.float32))
        jobs.append((stack.var[i], np.float32))
        jobs.append((stack.psfs[i], np.float32))
    workers = max(1, min(workers or _default_workers(), len(jobs) or 1))
    if workers == 1:
        digests = [_digest(a, t) for a, t in jobs]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            digests = list(pool.map(lambda job: _digest(*job), jobs))
    return {
        "num_bytes": normalize_num_bytes(num_bytes),
        "num_times": num_times,
        "height": int(stack.height),
        "width": int(stack.width),
        "zeroed_times": _digest(np.asarray(stack.zeroed_times, dtype=np.float64), np.float64),
        "sci": digests[0::3],
        "var": digests[1::3],
        "psf": digests[2::3],
    }


def describe_mismatch(expected, found):
    """Name the first parts of two fingerprints that differ."""
    reasons = []
    for key in ("num_bytes", "num_times", "height", "width", "zeroed_times"):
        if expected[key] != found[key]:
            reasons.append(f"{key}: prepared {expected[key]}, offered {found[key]}")
    if expected["num_times"] == found["num_times"]:
        for key in ("sci", "var", "psf"):
            layers = [i for i, (a, b) in enumerate(zip(expected[key], found[key])) if a != b]
            if layers:
                reasons.append(f"{key} differs in {len(layers)} layer(s), first {layers[0]}")
    return "; ".join(reasons) if reasons else "no difference"


class PreparedSearch:
    """One psi/phi preparation that searches of the same effective stack can share.

    The prepared psi/phi array stays in host memory until `close` is called or this object is deleted.
    A GPU search copies it to the GPU and frees the GPU copy again, as an unshared search does.

    Parameters
    ----------
    on_mismatch : `str`
        What to do when a search's effective stack differs from the prepared one: ``"raise"`` (default)
        raises `PreparedStackMismatch`; ``"rebuild"`` discards the preparation and builds a new one.
    workers : `int`, optional
        Threads used to fingerprint the stack (see `stack_fingerprint`).

    Attributes
    ----------
    builds : `int`
        Preparations made through this object.
    reuses : `int`
        Searches served without a new preparation.
    last_fingerprint_seconds : `float`
        Wall time of the most recent fingerprint.
    """

    def __init__(self, on_mismatch="raise", workers=None):
        if on_mismatch not in ("raise", "rebuild"):
            raise ValueError(f"on_mismatch must be 'raise' or 'rebuild', got {on_mismatch!r}")
        self.on_mismatch = on_mismatch
        self.workers = workers
        self.builds = 0
        self.reuses = 0
        self.last_fingerprint_seconds = 0.0
        self._search = None
        self._fingerprint = None

    @property
    def fingerprint(self):
        """The fingerprint of the prepared stack, or None before the first preparation."""
        return self._fingerprint

    def acquire(self, stack, num_bytes):
        """Return a `StackSearch` prepared from ``stack``, building it only if needed.

        Result storage left by the previous search is released here, after that search has finished
        extracting its results, and before this one starts.

        Parameters
        ----------
        stack : `ImageStackPy`
            The effective stack (after any scaling and layer selection).
        num_bytes : `int`
            The psi/phi encoding (-1 or 4 for floats, 1 or 2 for scaled integers).

        Returns
        -------
        search : `kbmod.search.StackSearch`
            The prepared search. Its search settings are whatever the previous search left;
            the caller must set all of them (see `kbmod.run_search.configure_kb_search_stack`).

        Raises
        ------
        Raises a `PreparedStackMismatch` if the stack differs from the prepared one and
        ``on_mismatch`` is ``"raise"``.
        """
        t0 = time.monotonic()
        found = stack_fingerprint(stack, num_bytes, workers=self.workers)
        self.last_fingerprint_seconds = time.monotonic() - t0

        if self._search is not None and found != self._fingerprint:
            reason = describe_mismatch(self._fingerprint, found)
            if self.on_mismatch == "raise":
                raise PreparedStackMismatch(
                    f"The stack differs from the one psi/phi was prepared from ({reason}). "
                    "Prepare it again or pass on_mismatch='rebuild'."
                )
            logger.warning(f"Prepared psi/phi does not match this stack ({reason}); preparing again.")
            self.close()

        if self._search is None:
            self._search = kb.StackSearch(stack.sci, stack.var, stack.psfs, stack.zeroed_times, num_bytes)
            self._fingerprint = found
            self.builds += 1
        else:
            self._search.clear_results()
            self.reuses += 1
        return self._search

    def close(self):
        """Release the prepared psi/phi array and any result storage."""
        self._search = None
        self._fingerprint = None
