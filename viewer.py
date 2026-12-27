import io
import numpy as np
from PIL import Image, ImageDraw
import plotly.graph_objects as go
from skimage.segmentation import find_boundaries
COLORS = {"Double positive":"#43ed83","EdU only":"#fa52e7",
          "Rbpms only":"#ffe34b","Double negative":"#c4cbd3"}
REVIEW_COLORS = {"Likely positive":"#43ed83","Uncertain":"#ffe34b",
                 "Likely false positive":"#ff535b","Unreviewed":"#9deaf4"}

def norm(a, maximum=None):
    m = float(a.max()) if maximum is None else float(maximum)
    return np.clip(a.astype(float)/m,0,1) if m>0 else np.zeros(a.shape,float)

def image_rgb(n,e,r,mode="EdU + Rbpms",gain=1):
    nn,ee,rr=(np.clip(norm(a)*gain,0,1) for a in (n,e,r))
    zero=np.zeros(n.shape)
    if mode=="Nuclear stain": rgb=np.stack([nn]*3,axis=-1)
    elif mode=="EdU": rgb=np.stack([ee,zero,ee],axis=-1)
    elif mode=="Rbpms": rgb=np.stack([rr,zero,zero],axis=-1)
    elif mode=="All channels": rgb=np.stack([np.maximum(rr,ee),nn,np.maximum(nn,ee)],axis=-1)
    else: rgb=np.stack([np.maximum(rr,ee),zero,ee],axis=-1)
    return np.rint(rgb*255).astype("uint8")

def classes(cells):
    return np.select([cells.Double_Positive,cells.EdU_Positive,cells.Rbpms_Positive],
                     ["Double positive","EdU only","Rbpms only"],default="Double negative")

def plot_image(rgb,center=None,half_width=0,cells=None,mode="All cells",labels=False):
    h,w=rgb.shape[:2]
    # Downsample only the display for large images; preserve original coordinates.
    stride=max(1,int(np.ceil(np.sqrt(h*w/1_500_000))))
    fig=go.Figure(go.Image(z=rgb[::stride,::stride],dx=stride,dy=stride,hoverinfo="skip"))
    if center is not None:
        x=np.arange(w)
        fig.add_trace(go.Scatter(x=np.r_[x,x[::-1]],y=np.r_[center-half_width,(center+half_width)[::-1]],
            fill="toself",fillcolor="rgba(60,219,138,.14)",line=dict(width=0),name="GCL band",hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x,y=center,line=dict(color="#f4e641",width=1.2),name="Centerline",hoverinfo="skip"))
    if cells is not None and len(cells):
        data=cells.copy()
        if mode=="Review candidates":
            data=data[data.Double_Positive].copy()
            groups="Review_Status"; colors=REVIEW_COLORS
        else:
            groups="Class"; data[groups]=classes(data); colors=COLORS
            if mode=="Double positives": data=data[data.Double_Positive]
        for name,color in colors.items():
            d=data[data[groups]==name]
            if d.empty: continue
            fig.add_trace(go.Scatter(x=d.Global_X,y=d.Global_Y,mode="markers+text" if labels else "markers",
                 text=d.GCL_ID.astype(str),textposition="top right",textfont=dict(color=color,size=10),
                 marker=dict(symbol="circle-open",size=12,color=color,line=dict(width=1.5)),
                 name=name,customdata=d[["GCL_ID","EdU_Fraction","Rbpms_Fraction"]],
                 hovertemplate="Cell %{customdata[0]}<br>X %{x:.1f}, Y %{y:.1f}<br>EdU %{customdata[1]:.3f}<br>Rbpms %{customdata[2]:.3f}<extra></extra>"))
    fig.update_xaxes(range=[-.5,w-.5],title="X (pixels)",showgrid=False,zeroline=False)
    fig.update_yaxes(range=[h-.5,-.5],title="Y (pixels)",scaleanchor="x",showgrid=False,zeroline=False)
    fig.update_layout(height=max(310,min(620,int(1050*h/w)+100)),margin=dict(l=12,r=12,t=12,b=45),
          legend=dict(orientation="h",y=-.13),paper_bgcolor="#ffffff",plot_bgcolor="#080c12",dragmode="pan")
    return fig

def cell_crops(n,e,r,row,tiles,radius=14,show_boundaries=True):
    x,y=int(round(row.Global_X)),int(round(row.Global_Y))
    h,w=n.shape
    x1,x2=max(0,x-radius),min(w,x+radius+1)
    y1,y2=max(0,y-radius),min(h,y+radius+1)
    left,top,seg,rings=tiles[int(row.Tile_Start)]
    nuclear=np.zeros((y2-y1,x2-x1),bool); ring=nuclear.copy()
    a,b=max(x1,left),min(x2,left+seg.shape[1]); c,d=max(y1,top),min(y2,top+seg.shape[0])
    if a<b and c<d:
        nuclear[c-y1:d-y1,a-x1:b-x1]=seg[c-top:d-top,a-left:b-left]==int(row.Cell_ID)
        ring[c-y1:d-y1,a-x1:b-x1]=rings[c-top:d-top,a-left:b-left]==int(row.Cell_ID)
    output=[]
    for i,channel in enumerate((n,e,r)):
        raw=channel[y1:y2,x1:x2]
        grey=np.rint(norm(raw,channel.max())*255).astype(np.uint8)
        rgb=np.stack([grey]*3,axis=-1)
        if show_boundaries:
            rgb[find_boundaries(nuclear,mode="inner")]=[49,230,255]
            if i==2: rgb[find_boundaries(ring,mode="inner")]=[255,224,60]
        pic=Image.fromarray(rgb).resize((240,240),Image.Resampling.NEAREST)
        draw=ImageDraw.Draw(pic)
        cx=(x-x1+.5)*240/(x2-x1); cy=(y-y1+.5)*240/(y2-y1)
        draw.ellipse((cx-4,cy-4,cx+4,cy+4),outline=(49,230,255),width=1)
        output.append(pic)
    return output

def export_png(rgb,cells,review=True):
    # Original image + plotted labels, no dependency on external image renderer.
    scale=2 if rgb.shape[0]*rgb.shape[1]<=4_000_000 else 1
    im=Image.fromarray(rgb).resize((rgb.shape[1]*scale,rgb.shape[0]*scale),Image.Resampling.NEAREST)
    draw=ImageDraw.Draw(im)
    for _,row in cells.iterrows():
        if review and not row.Double_Positive: continue
        if review: color=REVIEW_COLORS[row.Review_Status]
        else: color=COLORS["Double positive" if row.Double_Positive else "EdU only" if row.EdU_Positive else "Rbpms only" if row.Rbpms_Positive else "Double negative"]
        x,y=scale*row.Global_X,scale*row.Global_Y
        draw.ellipse((x-10,y-10,x+10,y+10),outline=color,width=2)
        draw.text((x+11,y-13),str(int(row.GCL_ID)),fill=color)
    out=io.BytesIO(); im.save(out,format="PNG"); return out.getvalue()
