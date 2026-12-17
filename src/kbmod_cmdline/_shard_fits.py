"""Read-only validation of the reprojected WorkUnit FITS dialect.

Inspect physical headers first (VAR is a compressed binary table). Never
serialize a header or load an entire science image to produce the staged file.
"""

import hashlib
import math
import os
import warnings

import numpy as np
from astropy.io import fits

BLOCK = 2880
CHUNK = 1024 * 1024


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def chunks(file, count):
    while count:
        data = file.read(min(CHUNK, count))
        require(data, "unexpected EOF")
        count -= len(data)
        yield data


def integer(header, key, minimum=1):
    value = header[key]
    require(type(value) is int and value >= minimum, f"invalid {key}")
    return value


def physical(file, size, limit):
    """Bound header parsing, even for malformed files, and account for every block."""
    offset = 0
    result = []
    while offset < size:
        require(len(result) < limit, "extra HDU or trailer")
        file.seek(offset)
        raw = bytearray()
        while True:
            block = file.read(BLOCK)
            require(len(block) == BLOCK and len(raw) < CHUNK, "short or oversized FITS header")
            raw.extend(block)
            end = next((i for i in range(0, BLOCK, 80) if block[i : i + 8] == b"END     "), None)
            if end is not None:
                require(not block[end + 3 :].strip(b" "), "invalid END padding")
                break
        h = fits.Header.fromstring(raw.decode("ascii"))
        keys = [key for key in h if key not in ("COMMENT", "HISTORY", "")]
        require(len(keys) == len(set(keys)), "duplicate FITS keyword")
        require(h.get("EXTVER", 1) == 1 and h.get("EXTLEVEL", 1) == 1, "unsupported version")
        require("ZHECKSUM" not in h and "ZDATASUM" not in h, "unsupported logical checksum")
        if not result:
            require(h["SIMPLE"] is True and h["EXTEND"] is True and "XTENSION" not in h, "bad primary")
            require(not {"PCOUNT", "GCOUNT", "GROUPS"} & set(h), "unexpected primary groups")
        else:
            require("SIMPLE" not in h and "EXTEND" not in h and h["GCOUNT"] == 1, "extension groups")
            require(h["XTENSION"] in ("IMAGE", "BINTABLE"), "unknown extension")
        axes = integer(h, "NAXIS", 0)
        require(axes in (0, 2) and h["BITPIX"] in (8, -32, -64), "unsupported dimensions or type")
        count = integer(h, "NAXIS1") * integer(h, "NAXIS2") if axes else 0
        if h.get("XTENSION") == "BINTABLE":
            require(h["BITPIX"] == 8, "table type")
            count += integer(h, "PCOUNT", 0)
        elif result:
            require(h["PCOUNT"] == 0, "unexpected heap")
        length = count * abs(h["BITPIX"]) // 8
        span = (length + BLOCK - 1) // BLOCK * BLOCK
        result.append((h, offset, len(raw), span))
        offset += len(raw) + span
    require(offset == size and result, "invalid FITS length")
    return result


def geometry(h):
    keys = ("DIMM1 DIMM2 WCSAXES CRPIX1 CRPIX2 CDELT1 CDELT2 CTYPE1 CTYPE2 CRVAL1 CRVAL2").split()
    require(h["WCSAXES"] == 2 and all(h[k] for k in ("CTYPE1", "CTYPE2", "CDELT1", "CDELT2")), "bad WCS")
    return {
        key: h[key]
        for key in keys
        + [
            k
            for k in h
            if k.startswith(
                ("PC1_", "PC2_", "CD1_", "CD2_", "CUNIT", "RADESYS", "LONPOLE", "LATPOLE", "MJDREF")
            )
        ]
    }


def validate_head(headers):
    primary, config, meta = headers
    require(primary["NAXIS"] == 0 and primary["REPRJCTD"] is True, "expected reprojected head")
    for table, name in [(config, "KBMOD_CONFIG"), (meta, "IMG_META")]:
        require(table["XTENSION"] == "BINTABLE" and table["EXTNAME"] == name, "invalid head table")
    n = integer(primary, "NUMIMG")
    count = integer(primary, "NCON")
    require(n <= count == meta["NAXIS2"], "head layer/constituent count")
    return dict(layers=n, constituents=count, geometry=geometry(primary))


def validate_shard(headers, index, head):
    require(0 <= index < head["layers"] and len(headers) in (4, 5), "layer index or HDU count")
    science, var, mask, psf = headers[:4]
    for h, kind in zip(headers, ("SCI", "VAR", "MSK", "PSF", "SCI")):
        require(h["EXTNAME"] == f"{kind}_{index}" and h["NAXIS"] == 2, "wrong layer, order or name")
        if h is not science:
            require(h["XTENSION"] == ("BINTABLE" if kind == "VAR" else "IMAGE"), "wrong HDU type")
    for h in (science, var, psf):
        require(h.get("BSCALE", 1) == 1 and h.get("BZERO", 0) == 0 and "BLANK" not in h, "unexpected scaling")
    require(
        mask.get("BSCALE", 1) == 1 and mask.get("BZERO") == -128 and "BLANK" not in mask,
        "unexpected mask scaling",
    )
    require(science["BITPIX"] == -32 and mask["BITPIX"] == 8 and psf["BITPIX"] in (-32, -64), "plane type")
    require(psf["NAXIS1"] == psf["NAXIS2"] and psf["NAXIS1"] % 2, "invalid PSF")
    require(
        var["ZIMAGE"] is True
        and var["ZBITPIX"] == -32
        and var["ZNAXIS"] == 2
        and var["ZCMPTYPE"] == "RICE_1"
        and var["ZTILE2"] == 1
        and var["NAXIS1"] == 32
        and var["TFIELDS"] == 4
        and var["TTYPE1"] == "COMPRESSED_DATA"
        and var["TTYPE2"] == "GZIP_COMPRESSED_DATA"
        and var["TTYPE3"] == "ZSCALE"
        and var["TTYPE4"] == "ZZERO",
        "unexpected VAR compression",
    )
    width, height = science["NAXIS1"], science["NAXIS2"]
    require(
        width <= 65536 and height <= 65536 and var["ZTILE1"] == width and var["NAXIS2"] == height,
        "tile bounds",
    )
    for h in (science, var, mask):
        prefix = "Z" if h is var else ""
        require(
            (h[prefix + "NAXIS1"], h[prefix + "NAXIS2"]) == (width, height) == (h["DIMM1"], h["DIMM2"]),
            "shape mismatch",
        )
        require(
            geometry(h) == head["geometry"] and math.isfinite(h["MJD"]) and h["MJD"] == science["MJD"],
            "WCS or MJD mismatch",
        )
    count = integer(science, "NIND")
    require(
        count <= head["constituents"] and sum(k.startswith("IND_") for k in science) == count, "NIND mismatch"
    )
    indices = [integer(science, f"IND_{j}", 0) for j in range(count)]
    require(max(indices) < head["constituents"] and len(set(indices)) == count, "bad constituent indices")
    if len(headers) == 5:
        # Compare all non-structural cards, including comments, order, scaling and BLANK.
        def cards(h, structural):
            return [c.image for c in h.cards if c.keyword not in structural | {"CHECKSUM", "DATASUM"}]

        require(
            cards(science, {"SIMPLE", "EXTEND"}) == cards(headers[-1], {"XTENSION", "PCOUNT", "GCOUNT"}),
            "science metadata differs",
        )
    return dict(indices=indices, mjd=science["MJD"])


def checksum(data, total):
    # FITS one's-complement addition, on block-aligned physical bytes.
    total += int(np.frombuffer(data, dtype=">u4").sum(dtype=np.uint64))
    while total >> 32:
        total = (total & 0xFFFFFFFF) + (total >> 32)
    return total


def hashes(file, layout):
    file.seek(0)
    digest = hashlib.sha256()
    science = None
    for i, (h, offset, length, span) in enumerate(layout):
        if i == 4:
            prefix = digest.hexdigest()
        header = file.read(length)
        require(len(header) == length, "short header")
        digest.update(header)
        payload = hashlib.sha256()
        total = 0
        for data in chunks(file, span):
            digest.update(data)
            if i in (0, 4):
                payload.update(data)
            if "DATASUM" in h or "CHECKSUM" in h:
                total = checksum(data, total)
        if "DATASUM" in h:
            require(str(h["DATASUM"]).strip().isdigit() and int(h["DATASUM"]) == total, "invalid DATASUM")
        if "CHECKSUM" in h:
            require(len(h["CHECKSUM"]) == 16 and checksum(header, total) == 0xFFFFFFFF, "invalid CHECKSUM")
        if i == 0:
            science = payload.digest()
        if i == 4:
            require(payload.digest() == science, "science bytes differ")
    return dict(sha256=digest.hexdigest(), staged_sha256=prefix if len(layout) == 5 else digest.hexdigest())


def inspect_fits(file, index=None, head=None, estimate=False):
    """Classify source and staged files with the same rules. None denotes a head."""
    size = os.fstat(file.fileno()).st_size
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        layout = physical(file, size, 3 if index is None else 5)
        headers = [row[0] for row in layout]
        details = validate_head(headers) if index is None else validate_shard(headers, index, head)
        after = layout[4][1] if len(layout) == 5 else size
        if not estimate:
            details.update(hashes(file, layout))
            # Check Astropy's logical interpretation, including KBMOD's string lookup.
            file.seek(0)
            with os.fdopen(os.dup(file.fileno()), "rb") as stream, fits.open(stream, memmap=False) as hdus:
                hdus.verify("exception")
                require(len(hdus) == len(layout), "logical HDU count")
                if index is not None:
                    require(
                        hdus[f"SCI_{index}"] is hdus[0] and isinstance(hdus[1], fits.CompImageHDU),
                        "unexpected reader selection",
                    )
                    # Decode the compressed variance in bounded strips.
                    rows = max(1, CHUNK // (4 * headers[0]["NAXIS1"]))
                    for y in range(0, headers[0]["NAXIS2"], rows):
                        hdus[1].section[y : y + rows, :]
        return dict(before=size, after=after, index=index, **details)
