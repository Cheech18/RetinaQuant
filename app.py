import hashlib, io, json, zipfile
from dataclasses import asdict
import numpy as np
import pandas as pd
import streamlit as st
from analysis import (Settings, REFERENCE_POINTS, read_tiff, centerline_from_points,
                      analyze_gcl, outside_objects, synthetic_demo)
from viewer import image_rgb, plot_image, cell_crops, export_png
from local_files import (enable_local, validate_path, identity, inspect_file, read_selected,
                         selection_id, validate_selection)

st.set_page_config(page_title="RetinaQuant",page_icon="🔬",layout="wide")
st.markdown("""<style>
.block-container{padding-top:2.1rem;max-width:1450px;padding-bottom:3rem}
[data-testid="stMetric"]{border:1px solid #dce9eb;border-radius:14px;padding:14px 16px;background:#f8fbfb}
[data-testid="stMetricValue"]{font-size:2rem;color:#17313c}
[data-testid="stSidebar"]{border-right:1px solid #dce9eb}
h1{letter-spacing:-1.1px} h2,h3{letter-spacing:-.35px}
</style>""",unsafe_allow_html=True)
st.title("RetinaQuant")
st.caption("Zebrafish retinal image analysis  ·  Version 1.1  ·  Research prototype")
local_enabled=enable_local(st.get_option("server.address"))
if local_enabled:
    st.info("Local analysis • Rule-based computer vision • Results require researcher verification.")
else:
    st.info("Research prototype • Rule-based computer vision • Only upload microscopy data authorized for processing by this host.")

with st.sidebar:
    st.header("Image & settings")
    sources=["Synthetic demo","Upload TIFF"] + (["Open large local LIF / TIFF"] if local_enabled else [])
    source=st.radio("Image source",sources)
    uploaded=None
    if source=="Upload TIFF":
        uploaded=st.file_uploader("Raw 3-channel TIFF",type=["tif","tiff"])
        st.caption("Raw 2D CYX/YXC, up to 60 MB and 4 million pixels per channel. Use the local app for large stacks.")
    elif source=="Open large local LIF / TIFF":
        st.caption("Read selected planes directly from disk. The entire file is never uploaded.")
    elif not local_enabled:
        st.caption("Local file access is disabled. See README for trusted local-only setup.")
    fish=st.text_input("Fish / specimen ID",placeholder="e.g. Fish_01")
    sample=st.text_input("Image ID",placeholder="e.g. 9dpl_section_1")
    st.divider()
    st.subheader("Classification thresholds")
    edu_t=st.number_input("EdU intensity",min_value=0.,value=400.,step=25.)
    rbp_t=st.number_input("Rbpms intensity",min_value=0.,value=570.,step=25.)
    edu_f=st.slider("EdU nuclear fraction",0.,1.,.10,.01)
    rbp_f=st.slider("Rbpms ring fraction",0.,1.,.30,.01)
    with st.expander("Segmentation & tile settings"):
        area=st.number_input("Minimum component area (px²)",1,10000,5)
        peaks=st.number_input("Peak spacing (px)",1,30,3)
        ring=st.number_input("Measurement ring (px)",1,25,3)
        tile=st.number_input("Tile width (px)",32,2048,200)
        padding=st.number_input("Tile padding (px)",0,100,12)
        band=st.number_input("GCL half-width (px)",1,1000,30)
    cfg=Settings(area,peaks,ring,edu_t,rbp_t,edu_f,rbp_f,band,tile,padding)

source_metadata={}
local_mode=source=="Open large local LIF / TIFF"
if source=="Synthetic demo":
    raw, demo_points=synthetic_demo()
    source_id="demo-34"
    image_name="Synthetic demonstration"
    st.warning("Synthetic demonstration — generated test data, not your lab specimen or prior results.")
elif local_mode:
    st.subheader("Open a large microscopy file")
    st.caption("This path is on the computer running RetinaQuant. Copy the full file path from File Explorer, including .lif or .tif.")
    path_value=st.text_input("Local microscopy file path",placeholder=r"C:\Users\you\Documents\Retina.lif")
    if not path_value:
        st.info("Enter an existing file path to list the image series. No raw image data will be uploaded.")
        st.stop()
    try:
        path=validate_path(path_value)
        file_id=identity(path)
        if st.session_state.get("catalog_id")!=file_id:
            with st.spinner("Reading microscopy metadata…"):
                st.session_state.catalog=inspect_file(path)
                st.session_state.catalog_id=file_id
                st.session_state.pop("local_plane",None)
        catalog=st.session_state.catalog
        if not catalog:
            raise ValueError("No image series were found.")
        st.caption(f"{path.name} · {file_id[1]/1_000_000_000:.3f} GB on disk · {len(catalog)} series")
        def describe(i):
            m=catalog[i]
            return f"{i+1}. {m.name}  |  {' '.join(m.axes)}  |  {' × '.join(map(str,m.shape))}"
        series=st.selectbox("Image series",range(len(catalog)),format_func=describe)
        meta=catalog[series]
        st.write(f"Dimensions: {', '.join(f'{a}={v}' for a,v in meta.sizes.items())} · {meta.dtype}")
        if meta.channel_count<3:
            st.warning("Selected series does not contain three identifiable channels. Select a multichannel series.")
            st.stop()
        selector_values={}
        with st.container():
            for axis,count in meta.selectors.items():
                if count==1:
                    selector_values[axis]=0
                else:
                    friendly={"Z":"Z-slice","T":"Time point"}.get(axis,axis+" index")
                    selector_values[axis]=int(st.number_input(f"{friendly} (1–{count})",min_value=1,max_value=count,
                          value=1,key=f"axis-{file_id}-{series}-{axis}"))-1
        st.caption("Slice/time controls are one-based; exported indices are zero-based. Confirm the protocol’s slice-number convention.")
        col1,col2,col3=st.columns(3)
        actual_channels=[col1.selectbox("Nuclear channel (zero-based)",range(meta.channel_count),index=0,key=f"n-{file_id}-{series}"),
                  col2.selectbox("EdU channel (zero-based)",range(meta.channel_count),index=1,key=f"e-{file_id}-{series}"),
                  col3.selectbox("Rbpms channel (zero-based)",range(meta.channel_count),index=2,key=f"r-{file_id}-{series}")]
        validate_selection(meta,selector_values,actual_channels)
        source_id=selection_id(file_id,series,selector_values,actual_channels)
        if st.button("Load selected image plane",type="primary"):
            with st.spinner("Reading only the selected raw fluorescence frames…"):
                loaded=read_selected(path,series,selector_values,actual_channels)
                st.session_state.local_plane={"id":source_id,"raw":loaded}
        stored=st.session_state.get("local_plane")
        if not stored or stored["id"]!=source_id:
            st.info("Choose channels and plane, then click Load selected image plane.")
            st.stop()
        raw=stored["raw"]
        image_name=f"{path.name} / {meta.name}"
        source_metadata={"file_name":path.name,"series_index_zero_based":series,"series_name":meta.name,
                         "series_axes":list(meta.axes),"series_shape":list(meta.shape),
                         "selected_indices_zero_based":selector_values,"selected_channels_zero_based":actual_channels,
                         "container_size_bytes":file_id[1],"input_format":path.suffix.lower()}
        st.success(f"Loaded {raw.shape[0]} selected channels · {raw.shape[2]} × {raw.shape[1]} pixels · {raw.dtype} · {raw.nbytes/1_000_000:.2f} MB raw array")
        if raw.dtype.itemsize==1 or raw.max()<=255:
            st.warning("Intensities appear 8-bit or normalized; original thresholds may need recalibration.")
    except Exception as exc:
        st.error(f"Unable to open selected microscopy data: {exc}")
        st.stop()
else:
    if uploaded is None:
        st.subheader("Start a retinal analysis")
        st.write("Upload an original three-channel TIFF in the sidebar, or switch to Synthetic demo to explore the app.")
        st.stop()
    try:
        data=uploaded.getvalue()
        raw, axes=read_tiff(data,max_samples=12_000_000)
        source_id=hashlib.sha256(data).hexdigest()
        image_name=uploaded.name
        st.caption(f"{uploaded.name} · {axes} · {raw.dtype}")
        if raw.dtype.itemsize==1 or raw.max()<=255:
            st.warning("Intensities appear 8-bit or normalized. Original thresholds 400/570 are not appropriate unless you recalibrate them.")
    except Exception as exc:
        st.error(f"Unable to load image: {exc}")
        st.stop()

h,w=raw.shape[1:]
with st.sidebar:
    st.subheader("Channel assignment (zero-based)")
    if local_mode:
        nc,ec,rc=0,1,2
        st.caption(f"Selected source channels: nuclear {actual_channels[0]}, EdU {actual_channels[1]}, Rbpms {actual_channels[2]}")
    else:
        nc=st.selectbox("Nuclear stain",range(3),index=0)
        ec=st.selectbox("EdU",range(3),index=1)
        rc=st.selectbox("Rbpms",range(3),index=2)
    if len({nc,ec,rc})!=3:
        st.error("Each channel must be assigned once.")
        st.stop()
    st.caption(f"{w} × {h} pixels")
n,e,r=raw[[nc,ec,rc]]

st.subheader("1 · Define analysis region")
options=["Synthetic demo curve","Custom centerline"] if source=="Synthetic demo" else ["Custom centerline"]
if source!="Synthetic demo" and (h,w)==(540,1437):
    options.insert(0,"Load notebook ROI preset (review before use)")
preset=st.radio("Centerline source",options,horizontal=True)
if preset=="Synthetic demo curve":
    pts=demo_points
elif preset.startswith("Load notebook"):
    pts=REFERENCE_POINTS
else:
    xp=np.unique(np.rint(np.linspace(0,w-1, min(w,12))).astype(int))
    pts=[(int(p),h//2) for p in xp]
st.caption("Edit pixel coordinates to follow the GCL. X must span 0 to width − 1; Y increases downward.")
points=st.data_editor(pd.DataFrame(pts,columns=["X","Y"]).astype(float),num_rows="dynamic",
                       key="points-"+source_id+"-"+preset,hide_index=True,
                       column_config={"X":st.column_config.NumberColumn("X (px)",format="%.1f"),
                                      "Y":st.column_config.NumberColumn("Y (px)",format="%.1f")})
try:
    center=centerline_from_points(points[["X","Y"]].values,(h,w))
except ValueError as exc:
    st.error(str(exc)); st.stop()
st.plotly_chart(plot_image(image_rgb(n,e,r,"Nuclear stain"),center,band),key="region_preview")
region_key=hashlib.sha256(center.tobytes()+str(band).encode()+str(nc).encode()).hexdigest()
confirmed=st.checkbox("I have checked that the band follows the intended GCL.",key="confirmed-"+source_id+"-"+region_key)
if not confirmed and source!="Synthetic demo":
    st.caption("Confirm the region before running. This is an anatomical annotation, not an automatic GCL detector.")

params={"source_id":source_id,"channels":actual_channels if local_mode else [nc,ec,rc],"settings":asdict(cfg),"points":points.values.tolist(),"source_metadata":source_metadata}
signature=hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()
if st.button("Run cell analysis",type="primary",disabled=not confirmed and source!="Synthetic demo"):
    with st.spinner("Segmenting nuclei and measuring fluorescence…"):
        try:
            cells,tiles,qc=analyze_gcl(n,e,r,center,cfg)
            outside, marker_threshold=outside_objects(r,center,cfg.half_width)
            st.session_state.result={"signature":signature,"cells":cells,"tiles":tiles,"qc":qc,
                "outside":outside,"marker_threshold":marker_threshold,"params":params}
        except Exception as exc:
            st.error(f"Analysis could not finish: {exc}")
            st.stop()
result=st.session_state.get("result")
if not result or result["signature"]!=signature:
    if result: st.warning("Parameters changed. Run analysis again to obtain matching results. Review edits from the previous run will not carry over.")
    st.stop()

cells=result["cells"]; outside=result["outside"]
st.divider()
st.subheader("2 · Analysis results")
m=st.columns(4)
for col,title,value in zip(m,["Total GCL nuclei","Rbpms+","EdU+","Double-positive candidates"],
        [len(cells),int(cells.Rbpms_Positive.sum()),int(cells.EdU_Positive.sum()),int(cells.Double_Positive.sum())]):
    col.metric(title,value)
st.caption("Predicted counts, not confirmed biological classifications. Double positives are included in both marker counts.")
if result["qc"].Unassigned_Foreground.sum():
    st.warning("Some nuclear foreground was unassigned. Inspect tile diagnostics before using counts.")
a,b,c=st.columns([2,2,1])
mode=a.selectbox("Channels",["EdU + Rbpms","Nuclear stain","EdU","Rbpms","All channels"])
overlay=b.selectbox("Cell overlay",["All cells","Double positives","Review candidates","None"])
gain=c.slider("Display gain",.5,5.,1.,.5)
show_ids=st.checkbox("Show cell IDs",value=False)
rgb=image_rgb(n,e,r,mode,gain)
st.plotly_chart(plot_image(rgb,cells=None if overlay=="None" else cells,mode=overlay,labels=show_ids),
                key="result_plot")
st.caption("Scroll/zoom with the plot toolbar; hover over a cell for its ID and fractions. Display gain does not change measurements.")

st.subheader("3 · Cell review & annotation")
if len(cells):
    scope=st.radio("Review scope",["Double-positive candidates","All detected nuclei"],horizontal=True)
    subset=cells[cells.Double_Positive] if scope.startswith("Double") else cells
    if len(subset):
        sid=st.selectbox("Select GCL cell",subset.GCL_ID.tolist(),key="selected-"+signature+scope)
        i=cells.index[cells.GCL_ID==sid][0]; row=cells.loc[i]
        st.write(f"Cell {sid}  ·  X {row.Global_X:.1f} / Y {row.Global_Y:.1f}")
        boundaries=st.checkbox("Show nuclear mask and Rbpms measurement ring",value=True)
        cols=st.columns(3)
        for col,img,title in zip(cols,cell_crops(n,e,r,row,result["tiles"],show_boundaries=boundaries),
                                 ["Nuclear stain","EdU","Rbpms"]):
            col.image(img,caption=title,width=240)
        st.caption("Cyan = nuclear mask / center; yellow = measurement ring. Each channel uses one full-image maximum for display. Rings are not actual cell boundaries.")
        c1,c2,c3=st.columns(3)
        c1.metric("EdU fraction",f"{row.EdU_Fraction:.3f}")
        c2.metric("Rbpms fraction",f"{row.Rbpms_Fraction:.3f}")
        c3.metric("Nuclear area",f"{row.Nuclear_Area:.0f} px²")
        with st.form("review-"+signature+str(sid)):
            statuses=["Unreviewed","Likely positive","Uncertain","Likely false positive"]
            markers=["Not assessed","Positive","Negative","Uncertain"]
            status=st.selectbox("Double-positive review",statuses,index=statuses.index(row.Review_Status),
                                disabled=not row.Double_Positive)
            c1,c2=st.columns(2)
            me=c1.selectbox("Manual EdU",markers,index=markers.index(row.Manual_EdU))
            mr=c2.selectbox("Manual Rbpms",markers,index=markers.index(row.Manual_Rbpms))
            note=st.text_input("Review notes",value=row.Review_Notes)
            if st.form_submit_button("Save cell review",type="primary"):
                cells.loc[i,["Review_Status","Manual_EdU","Manual_Rbpms","Review_Notes"]]=[status,me,mr,note]
                st.session_state.result["cells"]=cells
                st.rerun()
    else:
        st.info("No cells in this review scope. Switch to all detected nuclei to inspect other cells.")
    review_counts=cells.loc[cells.Double_Positive,"Review_Status"].value_counts()
    st.dataframe(pd.DataFrame({"Review":list(["Unreviewed","Likely positive","Uncertain","Likely false positive"]),
                    "Count":[int(review_counts.get(k,0)) for k in ["Unreviewed","Likely positive","Uncertain","Likely false positive"]]}),
                    hide_index=True)
else:
    st.info("No nuclei detected inside the selected region.")

with st.expander("Detection table and tile diagnostics"):
    st.dataframe(cells,hide_index=True)
    st.dataframe(result["qc"],hide_index=True)
with st.expander("Rbpms signal objects outside GCL (separate marker-first pass)"):
    st.write(f"{len(outside)} candidate objects · global Otsu threshold {result['marker_threshold']:.1f}")
    st.caption("These are fluorescence objects, not validated cells; do not add them to the GCL cell count.")
    st.dataframe(outside,hide_index=True)

st.subheader("4 · Export results")
def csv(df): return df.to_csv(index=False).encode()
output=cells.copy()
output["Fish_ID"]=fish
output["Image_ID"]=sample or image_name
output["Synthetic_Demo"]=source=="Synthetic demo"
if local_mode:
    output["Source_Series_Index"]=series
    output["Source_Series_Name"]=meta.name
    for axis, value in selector_values.items(): output["Source_"+axis+"_Index"]=value
output["Manual_Classification"]=[
    ("Double positive" if a==b=="Positive" else "EdU only" if a=="Positive" and b=="Negative" else
     "Rbpms only" if a=="Negative" and b=="Positive" else "Double negative" if a==b=="Negative" else "")
    for a,b in zip(output.Manual_EdU,output.Manual_Rbpms)]
summary=pd.DataFrame({"Measurement":["Total GCL nuclei","Predicted GCL EdU+","Predicted GCL Rbpms+","Double-positive candidates",
    "Likely positive","Uncertain","Likely false positive","Unreviewed candidates","Rbpms objects outside GCL"],
    "Count":[len(output),int(output.EdU_Positive.sum()),int(output.Rbpms_Positive.sum()),int(output.Double_Positive.sum())]+
    [int((output.Double_Positive & (output.Review_Status==k)).sum()) for k in ["Likely positive","Uncertain","Likely false positive","Unreviewed"]]+[len(outside)]})
metadata={**params,"image_name":image_name,"fish_id":fish,"image_id":sample,
          "synthetic_demo":source=="Synthetic demo","image_shape":list(raw.shape),"dtype":str(raw.dtype),
          "outside_rbpms_threshold":result["marker_threshold"],"method":"Notebook V1 regional Otsu, distance watershed, nearest-nucleus ring",
          "warning":"Preliminary predictions. Review is not independent validation. Raw image not included."}
png=export_png(image_rgb(n,e,r),output)
allpng=export_png(image_rgb(n,e,r),output,review=False)
archive=io.BytesIO()
with zipfile.ZipFile(archive,"w",zipfile.ZIP_DEFLATED) as z:
    z.writestr("GCL_Cell_Classifications.csv",csv(output))
    z.writestr("Double_Positive_Review.csv",csv(output[output.Double_Positive]))
    z.writestr("Final_Summary.csv",csv(summary))
    z.writestr("Outside_GCL_Rbpms.csv",csv(outside))
    z.writestr("Tile_Diagnostics.csv",csv(result["qc"]))
    z.writestr("Double_Positive_Review.png",png)
    z.writestr("All_GCL_Cells.png",allpng)
    z.writestr("Analysis_Settings.json",json.dumps(metadata,indent=2))
cols=st.columns(3)
cols[0].download_button("Download cell CSV",csv(output),"GCL_Cell_Classifications.csv","text/csv")
cols[1].download_button("Download review image",png,"Double_Positive_Review.png","image/png")
cols[2].download_button("Download all results (ZIP)",archive.getvalue(),"RetinaQuant_Results.zip","application/zip",type="primary")
st.caption("Review edits are held in this browser session; download results before changing parameters or closing the app. " +
           ("Local mode reads files on this computer." if local_enabled else
            "Uploaded files are transferred to the server running the app. Use only authorized data."))
