"""RetinaQuant: notebook V1 algorithm, parameterized without changing default rules."""
from dataclasses import dataclass, asdict
import io
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import distance_transform_edt, binary_fill_holes
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops
from skimage.feature import peak_local_max
from skimage.segmentation import watershed

@dataclass(frozen=True)
class Settings:
    minimum_area: int = 5
    peak_distance: int = 3
    ring_width: int = 3
    edu_threshold: float = 400
    rbpms_threshold: float = 570
    edu_fraction: float = .10
    rbpms_fraction: float = .30
    half_width: int = 30
    tile_width: int = 200
    padding: int = 12

REFERENCE_POINTS = [(0,132),(100,160),(200,190),(300,210),(400,225),
 (500,230),(600,230),(700,236),(800,240),(900,234),(1000,240),
 (1100,210),(1200,165),(1300,120),(1436,52)]
BASE_COLUMNS = ["Cell_ID", "EdU_Fraction", "Rbpms_Fraction", "EdU_Positive",
    "Rbpms_Positive", "Double_Positive", "Nuclear_Area", "EdU_Mean", "EdU_Max",
    "Rbpms_Mean", "Ring_Area"]
FULL_COLUMNS = BASE_COLUMNS + ["Global_X", "Global_Y", "GCL_ID", "Tile_Start"]
REVIEW_COLUMNS = ["Review_Status", "Manual_EdU", "Manual_Rbpms", "Review_Notes"]

def read_tiff(data, max_samples=60_000_000):
    """Reject unsupported stacks rather than silently project or misread channels."""
    with tifffile.TiffFile(io.BytesIO(data)) as tf:
        series = tf.series[0]
        if len(series.shape) != 3 or np.prod(series.shape) > max_samples:
            raise ValueError(f"Provide one 2D three-channel image (CYX or YXC), up to {max_samples:,} total samples.")
        a = series.asarray()
        axes = series.axes
    if axes in ("YXS", "YXC") and a.shape[-1] == 3:
        a = np.moveaxis(a, -1, 0)
    elif axes in ("CYX", "SYX", "QYX", "IYX") and a.shape[0] == 3:
        pass
    else:
        raise ValueError(f"Unsupported axes {axes} {a.shape}. Export your selected 2D image as CYX TIFF.")
    if not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all() or a.min() < 0:
        raise ValueError("Expected nonnegative, finite raw fluorescence intensities.")
    if min(a.shape[1:]) < 8:
        raise ValueError("Image is too small.")
    return a, axes

def centerline_from_points(points, shape):
    h, w = shape
    a = np.asarray(points, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("Provide at least two finite X/Y centerline points.")
    a = a[np.argsort(a[:,0])]
    if np.any(np.diff(a[:,0]) <= 0):
        raise ValueError("Each centerline point must have a unique X coordinate.")
    if np.any(a[:,0]<0) or np.any(a[:,0]>w-1) or np.any(a[:,1]<0) or np.any(a[:,1]>h-1):
        raise ValueError("Centerline points must be within the image.")
    if a[0,0] != 0 or a[-1,0] != w-1:
        raise ValueError("Set first X to 0 and last X to image width minus 1.")
    return np.interp(np.arange(w), a[:,0], a[:,1])

def segment(mask, area, spacing):
    labels = label(mask, connectivity=2)
    kept = [r.label for r in regionprops(labels) if r.area >= area]
    clean = np.isin(labels, kept)
    distance = distance_transform_edt(clean)
    peaks = peak_local_max(distance, min_distance=spacing,
        labels=label(clean, connectivity=2), exclude_border=False)
    markers = np.zeros(clean.shape, dtype=int)
    for i, (y,x) in enumerate(peaks):
        markers[y,x] = i+1
    segmented = watershed(-distance, markers, mask=clean,
        connectivity=np.ones((3,3), dtype=bool))
    return segmented, int(np.sum(clean & (segmented==0)))

def analyze_roi(n, e, r, cfg=Settings()):
    segmented, unassigned = segment(n > threshold_otsu(n), cfg.minimum_area, cfg.peak_distance)
    dist, indices = distance_transform_edt(segmented == 0, return_indices=True)
    nearest = segmented[indices[0], indices[1]]
    rings = np.where((dist > 0) & (dist <= cfg.ring_width), nearest, 0)
    results = []
    for region in regionprops(segmented):
        nuclear_mask = segmented == region.label
        ring_mask = rings == region.label
        ev, rv = e[nuclear_mask], r[ring_mask]
        ef = np.mean(ev > cfg.edu_threshold)
        rf = np.mean(rv > cfg.rbpms_threshold) if rv.size else np.nan
        ep, rp = ef >= cfg.edu_fraction, rf >= cfg.rbpms_fraction
        results.append(dict(Cell_ID=region.label, EdU_Fraction=ef, Rbpms_Fraction=rf,
           EdU_Positive=ep, Rbpms_Positive=rp, Double_Positive=ep and rp,
           Nuclear_Area=region.area, EdU_Mean=ev.mean(), EdU_Max=ev.max(),
           Rbpms_Mean=rv.mean() if rv.size else np.nan, Ring_Area=rv.size))
    return pd.DataFrame(results, columns=BASE_COLUMNS), segmented, rings, unassigned

def analyze_gcl(n, e, r, centerline, cfg=Settings()):
    """Notebook cell 68: same tile crop, centerline membership and ID ordering."""
    h,w = n.shape
    if e.shape != n.shape or r.shape != n.shape or len(centerline)!=w:
        raise ValueError("Image channels and centerline dimensions differ.")
    rows, tiles, qc = [], {}, []
    for start in range(0,w,cfg.tile_width):
        end = min(start+cfg.tile_width,w)
        left,right = max(0,start-cfg.padding),min(w,end+cfg.padding)
        center = centerline[left:right]
        top = max(0,int(np.floor(center.min()-cfg.half_width-8)))
        bottom = min(h,int(np.ceil(center.max()+cfg.half_width+8))+1)
        d,s,rings,unassigned = analyze_roi(n[top:bottom,left:right],e[top:bottom,left:right],
                                          r[top:bottom,left:right],cfg)
        tiles[start] = (left,top,s,rings)
        qc.append(dict(Tile_Start=start, Unassigned_Foreground=unassigned,
                       Nuclear_Threshold=float(threshold_otsu(n[top:bottom,left:right]))))
        lookup = {int(x["Cell_ID"]):x for x in d.to_dict("records")}
        for reg in regionprops(s):
            y,x = reg.centroid
            gx,gy = x+left,y+top
            px = min(w-1,int(round(gx)))
            if start <= gx < end and abs(gy-centerline[px]) <= cfg.half_width:
                row = lookup[reg.label].copy()
                row.update(Global_X=gx,Global_Y=gy,GCL_ID=len(rows)+1,Tile_Start=start)
                rows.append(row)
    cells = pd.DataFrame(rows,columns=FULL_COLUMNS)
    cells["Review_Status"] = "Unreviewed"
    cells["Manual_EdU"] = "Not assessed"
    cells["Manual_Rbpms"] = "Not assessed"
    cells["Review_Notes"] = ""
    for c in ["EdU_Positive","Rbpms_Positive","Double_Positive"]:
        cells[c] = cells[c].astype(bool)
    return cells, tiles, pd.DataFrame(qc)

def outside_objects(r, centerline, half_width):
    # Notebook marker-first pass: global Otsu, fill holes, area 20, distance 3.
    threshold = threshold_otsu(r)
    segmented, _ = segment(binary_fill_holes(r > threshold),20,3)
    rows = []
    for reg in regionprops(segmented):
        y,x = reg.centroid
        if abs(y-centerline[min(r.shape[1]-1,int(round(x)))]) > half_width:
            rows.append(dict(Rbpms_ID=reg.label,X=x,Y=y,Area=reg.area))
    return pd.DataFrame(rows,columns=["Rbpms_ID","X","Y","Area"]), float(threshold)

def synthetic_demo():
    """Synthetic 16-bit test image, never labeled as actual biological data."""
    rng = np.random.default_rng(34)
    h,w = 260,960
    y,x = np.ogrid[:h,:w]
    curve = 72+82*np.sin(np.pi*np.arange(w)/(w-1))
    a = rng.poisson(18,(3,h,w)).astype(float)
    for i,px in enumerate(range(12,w-8,14)):
        py = float(curve[px])+rng.uniform(-4,4)
        d2 = (x-px)**2 + (y-py)**2
        a[0] += (750+rng.uniform(0,450))*np.exp(-d2/17)
        if i%7 in (0,1):
            a[1] += 1250*np.exp(-d2/12)
        if i%5!=0:
            d=np.sqrt(d2)
            a[2] += 1100*np.exp(-(d-5.2)**2/3.5)
    for px in range(10,w,19):
        py = min(h-7,curve[px]+52+rng.uniform(-14,20))
        d2 = (x-px)**2+(y-py)**2
        a[0]+=850*np.exp(-d2/12)
        if rng.random()>.5: a[1]+=1400*np.exp(-d2/10)
    xp=np.rint(np.linspace(0,w-1,12)).astype(int)
    return np.rint(a).astype(np.uint16),[(int(p),float(curve[p])) for p in xp]
