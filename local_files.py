"""Read selected raw image planes from large local microscopy files.

Never reads the entire container into Python bytes. LIF uses frame-level
access; TIFF uses a read-only mapping or individually addressed pages.
"""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import os
import math
import struct
import numpy as np
import tifffile
from liffile import LifFile

MAX_PIXELS = 20_000_000
MAX_PLANE_BYTES = 160_000_000
SUFFIXES = {".lif", ".tif", ".tiff"}

@dataclass(frozen=True)
class SeriesInfo:
    name: str
    axes: tuple
    shape: tuple
    dtype: str
    channel_axis: str | None

    @property
    def sizes(self):
        return dict(zip(self.axes, self.shape))

    @property
    def selectors(self):
        return {k: v for k, v in self.sizes.items()
                if k not in ("X", "Y", self.channel_axis)}

    @property
    def channel_count(self):
        return self.sizes.get(self.channel_axis, 0)

def info(name, axes, shape, dtype, lif=False):
    axes,shape=tuple(axes),tuple(int(v) for v in shape)
    channel = "C" if "C" in axes else ("S" if "S" in axes and not lif else None)
    # tifffile may label the leading 3-plane index Q or I without explicit metadata.
    if not lif and channel is None and axes in (("Q","Y","X"),("I","Y","X")) and shape[0]==3:
        channel=axes[0]
    return SeriesInfo(str(name),axes,shape,str(np.dtype(dtype)),channel)

def enable_local(address, env=None):
    """Off by default, even when repository is deployed on an internet host."""
    env=os.environ if env is None else env
    return env.get("RETINAQUANT_ENABLE_LOCAL_FILES")=="1" and address in ("127.0.0.1","localhost","::1")

def validate_path(value):
    value=value.strip()
    if len(value)>=2 and value[0]==value[-1] and value[0] in "\"'":
        value=value[1:-1]
    p=Path(value).expanduser()
    if p.suffix.lower() not in SUFFIXES:
        raise ValueError("Choose a local .lif, .tif or .tiff file.")
    p=p.resolve(strict=True)
    if not p.is_file() or p.suffix.lower() not in SUFFIXES:
        raise ValueError("Select an existing microscopy file, not a folder or other file type.")
    return p

def identity(path):
    s=path.stat()
    return (str(path),s.st_size,s.st_mtime_ns)

def selection_id(file_id,series,selectors,channels):
    return hashlib.sha256(json.dumps([file_id,series,selectors,channels],sort_keys=True).encode()).hexdigest()

def check_lif_header(path):
    # Reject XML/external-reference containers masquerading as .lif, and
    # unexpectedly huge headers, before LifFile parses them.
    with path.open("rb") as f:
        header=f.read(13)
    if len(header)!=13:
        raise ValueError("Incomplete LIF header.")
    marker, size, separator, chars=struct.unpack("<IIBI",header)
    if marker!=0x70 or separator!=0x2A or chars*2>64_000_000 or chars*2+13>path.stat().st_size:
        raise ValueError("Expected a binary Leica LIF container with a valid metadata header.")

def inspect_file(path):
    if path.suffix.lower()==".lif":
        check_lif_header(path)
        with LifFile(path) as f:
            if f.type.name!="LIF": raise ValueError("Only self-contained binary LIF files are supported.")
            return [info(im.name, im.dims, im.shape, im.dtype, lif=True) for im in f.images]
    with tifffile.TiffFile(path) as f:
        return [info(getattr(s,"name","") or f"Image series {i+1}",s.axes,s.shape,s.dtype)
                for i,s in enumerate(f.series)]

def validate_selection(meta,selectors,channels):
    if len(set(meta.axes))!=len(meta.axes) or not {"X","Y"}.issubset(meta.axes):
        raise ValueError("Series must have unique axes including X and Y.")
    if meta.channel_axis is None or meta.channel_count<3:
        raise ValueError("Series must contain at least three separately stored channels. Do not use an RGB screenshot or a single-channel series.")
    if set(selectors)!=set(meta.selectors):
        raise ValueError("Select an index for every non-spatial dimension.")
    for k,v in selectors.items():
        if not isinstance(v,(int,np.integer)) or not 0<=v<meta.sizes[k]:
            raise ValueError(f"Invalid {k} index.")
    if len(channels)!=3 or len(set(channels))!=3 or any(not isinstance(c,(int,np.integer)) or not 0<=c<meta.channel_count for c in channels):
        raise ValueError("Choose three distinct valid channels.")
    h,w=meta.sizes["Y"],meta.sizes["X"]
    dtype=np.dtype(meta.dtype)
    if min(h,w)<8 or h*w>MAX_PIXELS or h*w*dtype.itemsize>MAX_PLANE_BYTES:
        raise ValueError("Selected plane exceeds the safe analysis size (20 million pixels/channel and 160 MB/channel). Select a smaller series or crop with Fiji. Container size is not the limiting factor.")
    if dtype.kind not in "ufi":
        raise ValueError("Series data must contain real numeric raw intensities.")

def _checked_plane(a,meta,remaining_axes=("Y","X")):
    a=np.asarray(a)
    if tuple(remaining_axes)==("X","Y"):
        a=a.T
    elif tuple(remaining_axes)!=("Y","X"):
        raise ValueError("Cannot identify spatial dimensions unambiguously.")
    if a.shape!=(meta.sizes["Y"],meta.sizes["X"]):
        raise ValueError(f"Unexpected decoded plane dimensions {a.shape}. No implicit reshape or projection is performed.")
    if a.dtype.kind not in "ufi" or not np.isfinite(a).all() or a.min()<0:
        raise ValueError("Expected nonnegative, finite raw fluorescence intensity values.")
    return a

def _read_lif(path,series,selectors,channels):
    check_lif_header(path)
    with LifFile(path) as f:
        if f.type.name!="LIF": raise ValueError("Only self-contained binary LIF files are supported.")
        im=f.images[series]
        meta=info(im.name,im.dims,im.shape,im.dtype,lif=True)
        validate_selection(meta,selectors,channels)
        # frame() reads the selected channel/Z/T frame from its byte offset.
        # Never call asarray() on a stack or container.
        frame_axes=tuple(im.frames.frame_sizes.keys())
        if frame_axes not in (("Y","X"),("X","Y")):
            raise ValueError(f"Unsupported LIF frame layout: {frame_axes}. Export planar raw channels using Fiji.")
        return np.stack([_checked_plane(im.frame(**{**selectors,meta.channel_axis:c}),meta,frame_axes)
                         for c in channels])

def _read_tiff(path,series,selectors,channels):
    with tifffile.TiffFile(path) as f:
        s=f.series[series]
        meta=info(s.name,s.axes,s.shape,s.dtype)
        validate_selection(meta,selectors,channels)
        axes=meta.axes
        def index(c,axes):
            return tuple(slice(None) if a in ("Y","X") else c if a==meta.channel_axis else selectors[a]
                         for a in axes)
        remaining=tuple(a for a in axes if a in ("Y","X"))
        try:
            mm=tifffile.memmap(path,series=series,mode="r")
        except (ValueError, OSError, TypeError, NotImplementedError):
            mm=None
        if mm is not None:
            try:
                if mm.shape!=meta.shape: raise ValueError("Unexpected mapped series shape.")
                return np.stack([_checked_plane(mm[index(c,axes)],meta,remaining) for c in channels])
            finally:
                del mm
        # Compressed/segmented TIFF: only decode addressed pages, never s.asarray().
        pages=s.pages
        if not len(pages):
            raise ValueError("TIFF contains no readable pages.")
        page0=pages[0]
        if page0 is None:
            raise ValueError("TIFF series has missing pages.")
        page_shape=tuple(page0.shape)
        if len(page_shape)>len(meta.shape) or meta.shape[-len(page_shape):]!=page_shape:
            raise ValueError("TIFF page layout is not a safe axis-aligned stack. Re-export as a conventional planar TIFF.")
        split=len(axes)-len(page_shape)
        outer,inner=axes[:split],axes[split:]
        if not {"Y","X"}.issubset(inner) or len(pages)!=math.prod(meta.shape[:split]):
            raise ValueError("TIFF page count/layout cannot be mapped unambiguously to selected axes.")
        if math.prod(page_shape)*np.dtype(meta.dtype).itemsize>3*MAX_PLANE_BYTES:
            raise ValueError("Compressed TIFF page contains too many data samples to decode safely.")
        # Reject ambiguous inner layouts, e.g. mislabeled RGB samples.
        pa=tuple(page0.axes)
        if len(pa)!=len(inner) or any(a!=b and not ({a,b}<={"C","S","Q","I"}) for a,b in zip(pa,inner)):
            raise ValueError(f"TIFF page axes {pa} do not match series axes {inner}.")
        cache={}
        result=[]
        for c in channels:
            idx=tuple(c if a==meta.channel_axis else selectors[a] for a in outer)
            flat=int(np.ravel_multi_index(idx,meta.shape[:split])) if outer else 0
            if flat not in cache:
                page=pages[flat]
                if page is None or tuple(page.shape)!=page_shape:
                    raise ValueError("Selected TIFF page is missing or has unexpected shape.")
                cache.clear()  # keep at most one decompressed source page
                cache[flat]=page.asarray()
            a=cache[flat][index(c,inner)]
            result.append(_checked_plane(a,meta,tuple(a for a in inner if a in ("Y","X"))).copy())
        return np.stack(result)

def read_selected(path,series,selectors,channels):
    """Returns raw CYX ordered as the requested nuclear, EdU, Rbpms channels."""
    before=identity(path)
    if path.suffix.lower()==".lif":
        a=_read_lif(path,series,selectors,channels)
    else:
        a=_read_tiff(path,series,selectors,channels)
    if identity(path)!=before:
        raise ValueError("File changed during loading. Re-open the image.")
    return a
