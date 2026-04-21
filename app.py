import streamlit as st
import numpy as np
from PIL import Image, ImageFilter
import io
import time
import os
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

# ── Model path ────────────────────────────────────────────────────────────────
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH  = os.path.join(_SCRIPT_DIR, "RDASNet_v2_latest.keras")
MODEL_TILE   = 128          # The model was trained on 128×128 patches
TILE_OVERLAP = 16           # Overlap between tiles to avoid seam artifacts

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RDASNet — Satellite Image Denoising",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');
html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
.stApp { background: #060810; color: #dde3f0; }
.hero { background:#090c18;border:1px solid #1a2240;border-radius:16px;padding:2rem 2.5rem;margin-bottom:1.5rem; }
.hero-tag { font-size:.65rem;color:#5a7abf;text-transform:uppercase;letter-spacing:.15em;font-weight:600;margin-bottom:.5rem; }
.hero-title { font-size:2.4rem;font-weight:800;color:#eef2ff;line-height:1;letter-spacing:-.02em; }
.hero-title span { color:#4f83f5; }
.hero-sub { color:#5a7abf;font-size:.85rem;margin-top:.4rem; }
.hero-pills { display:flex;gap:.5rem;margin-top:1rem;flex-wrap:wrap; }
.pill { background:#0f1628;border:1px solid #1a2240;border-radius:20px;padding:4px 12px;font-size:.65rem;color:#7a9fd4;font-weight:500; }
.pill.active { background:rgba(79,131,245,.12);border-color:rgba(79,131,245,.4);color:#4f83f5; }
.section-lbl { font-size:.68rem;color:#3d5a8a;text-transform:uppercase;letter-spacing:.12em;font-weight:600;margin-bottom:.8rem;padding-bottom:.4rem;border-bottom:1px solid #0f1628; }
.metric-box { background:#0a0e1c;border:1px solid #151c35;border-radius:10px;padding:1rem;text-align:center; }
.metric-box.hi { border-color:rgba(79,131,245,.4);background:rgba(79,131,245,.06); }
.metric-lbl { font-size:.58rem;color:#3d5a8a;text-transform:uppercase;letter-spacing:.1em;margin-bottom:.3rem; }
.metric-num { font-size:1.5rem;font-weight:700;font-family:'IBM Plex Mono',monospace;color:#eef2ff; }
.metric-unit { font-size:.6rem;color:#5a7abf;margin-top:.15rem; }
.metric-badge { font-size:.6rem;color:#34c78a;font-weight:600;margin-top:.3rem; }
.metric-badge.warn { color:#f59e0b; }
.img-lbl { font-size:.62rem;color:#3d5a8a;text-transform:uppercase;letter-spacing:.1em;text-align:center;margin-bottom:.35rem;font-weight:600; }
.img-lbl.rdas { color:#4f83f5; }
.status-ok   { background:rgba(52,199,138,.07);border:1px solid rgba(52,199,138,.25);border-radius:8px;padding:.4rem 1rem;font-size:.7rem;color:#34c78a;font-family:'IBM Plex Mono',monospace;margin-bottom:1rem;display:inline-block; }
.status-warn { background:rgba(245,158,11,.07);border:1px solid rgba(245,158,11,.25);border-radius:8px;padding:.4rem 1rem;font-size:.7rem;color:#f59e0b;font-family:'IBM Plex Mono',monospace;margin-bottom:1rem;display:inline-block; }
[data-testid="stFileUploader"] { background:#090c18;border:2px dashed #1a2240;border-radius:12px; }
.stButton > button { background:#4f83f5;border:none;border-radius:10px;color:white;font-family:'Syne',sans-serif;font-weight:700;font-size:.88rem;padding:.65rem 2rem;width:100%;letter-spacing:.02em;transition:background .15s,transform .1s; }
.stButton > button:hover { background:#3a6be0;transform:translateY(-1px); }
hr { border-color:#151c35; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# MODEL LOADING — monkey-patch Dense.from_config to swallow quantization_config
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    import tensorflow as tf

    if not os.path.exists(_MODEL_PATH):
        return None, False, f"Model file not found: {_MODEL_PATH}"

    _real_from_config = tf.keras.layers.Dense.from_config.__func__

    _DENSE_OK = {
        "name","trainable","dtype","units","activation","use_bias",
        "kernel_initializer","bias_initializer","kernel_regularizer",
        "bias_regularizer","activity_regularizer","kernel_constraint","bias_constraint",
    }

    @classmethod          # type: ignore[misc]
    def _safe_from_config(cls, config):
        return cls(**{k: v for k, v in config.items() if k in _DENSE_OK})

    tf.keras.layers.Dense.from_config = _safe_from_config
    try:
        m = tf.keras.models.load_model(_MODEL_PATH, compile=False, safe_mode=False)
        return m, True, None
    except Exception as e:
        return None, False, str(e)
    finally:
        tf.keras.layers.Dense.from_config = classmethod(_real_from_config)  # type: ignore[misc]


# ══════════════════════════════════════════════════════════════════════════════
# TILE-BASED INFERENCE  ← this is the key fix for the shape error
# ══════════════════════════════════════════════════════════════════════════════
def predict_tiled(model, img_uint8: np.ndarray,
                  tile: int = MODEL_TILE, overlap: int = TILE_OVERLAP) -> np.ndarray:
    """
    Run a model that only accepts (None, tile, tile, 3) on an image of ANY size.

    How it works:
      1. Pad the image so its H and W are exact multiples of (tile - overlap).
      2. Extract overlapping tiles of size (tile × tile).
      3. Run each tile through the model.
      4. Paste the inner (non-overlap) region of each output tile back into
         a full-size canvas — the overlap border is discarded so you never see seams.
      5. Crop back to the original size.
    """
    H, W, C = img_uint8.shape
    step    = tile - overlap          # stride between tile starts

    # Pad so we cover the whole image
    pad_h = (step - (H % step)) % step + overlap
    pad_w = (step - (W % step)) % step + overlap
    padded = np.pad(
        img_uint8,
        ((overlap, pad_h), (overlap, pad_w), (0, 0)),
        mode='reflect'
    )
    PH, PW = padded.shape[:2]

    canvas  = np.zeros((PH, PW, C), dtype=np.float32)
    weights = np.zeros((PH, PW, C), dtype=np.float32)

    # Gaussian weight mask — centre of tile contributes more than edges
    lin   = np.linspace(0, 1, tile)
    gauss = np.sin(lin * np.pi)          # rises 0→1→0
    mask  = np.outer(gauss, gauss)[:, :, np.newaxis]   # (tile, tile, 1)

    rows = list(range(0, PH - tile + 1, step))
    cols = list(range(0, PW - tile + 1, step))

    for r in rows:
        for c in cols:
            patch = padded[r:r+tile, c:c+tile, :]      # uint8 tile
            arr   = patch.astype(np.float32) / 255.0
            pred  = model.predict(arr[np.newaxis], verbose=0)
            pred  = np.squeeze(pred)                   # (tile, tile, C)
            canvas[r:r+tile, c:c+tile, :]  += pred * mask
            weights[r:r+tile, c:c+tile, :] += mask

    # Normalise by accumulated weights
    canvas /= np.maximum(weights, 1e-8)

    # Crop back to original size and convert
    result = canvas[overlap:overlap+H, overlap:overlap+W, :]
    return np.clip(result * 255.0, 0, 255).astype(np.uint8)


# ══════════════════════════════════════════════════════════════════════════════
# CLASSICAL FILTERS
# ══════════════════════════════════════════════════════════════════════════════
def add_gaussian_noise(img: np.ndarray, sigma: float) -> np.ndarray:
    return np.clip(img.astype(np.float32) + np.random.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)

def apply_gaussian_filter(img: np.ndarray, radius: float = 1.5) -> np.ndarray:
    return np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(radius=radius)))

def apply_median_filter(img: np.ndarray, size: int = 3) -> np.ndarray:
    if img.ndim == 3:
        return np.stack([median_filter(img[:,:,c], size=size) for c in range(img.shape[2])], axis=-1).astype(np.uint8)
    return median_filter(img, size=size).astype(np.uint8)

def demo_rdas(img: np.ndarray) -> np.ndarray:
    return np.array(Image.fromarray(img).filter(ImageFilter.GaussianBlur(1.0)))


# ══════════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════════
def mse_fn(a, b):   return float(np.mean((a.astype(np.float64)-b.astype(np.float64))**2))
def psnr_fn(a, b):
    e = mse_fn(a,b); return 100.0 if e<1e-10 else float(20*np.log10(255/np.sqrt(e)))
def ssim_fn(a, b):
    a,b=a.astype(np.float64),b.astype(np.float64)
    m1,m2=a.mean(),b.mean(); s1,s2=a.std(),b.std(); s12=np.mean((a-m1)*(b-m2))
    C1,C2=(0.01*255)**2,(0.03*255)**2
    return float((2*m1*m2+C1)*(2*s12+C2)/((m1**2+m2**2+C1)*(s1**2+s2**2+C2)))
def uqi_fn(a, b):
    a,b=a.astype(np.float64).flatten(),b.astype(np.float64).flatten()
    ma,mb=a.mean(),b.mean(); sa,sb=a.std(),b.std(); sab=np.mean((a-ma)*(b-mb))
    if sa*sb<1e-12: return 1.0 if np.allclose(a,b) else 0.0
    return float(np.clip((sab/(sa*sb))*(2*ma*mb/(ma**2+mb**2+1e-9))*(2*sa*sb/(sa**2+sb**2+1e-9)),-1,1))
def compute_all(ref, recon):
    return {"PSNR":psnr_fn(ref,recon),"SSIM":ssim_fn(ref,recon),"MSE":mse_fn(ref,recon),"UQI":uqi_fn(ref,recon)}


# ══════════════════════════════════════════════════════════════════════════════
# BAR CHART
# ══════════════════════════════════════════════════════════════════════════════
def draw_bar_chart(metrics_dict):
    methods=list(metrics_dict.keys())
    fig,axes=plt.subplots(1,4,figsize=(15,4.8)); fig.patch.set_facecolor('#090c18')
    for ax,(mkey,mtitle) in zip(axes,[("PSNR","PSNR (dB)"),("SSIM","SSIM"),("MSE","MSE"),("UQI","UQI")]):
        ax.set_facecolor('#0a0e1c')
        vals=[metrics_dict[m][mkey] for m in methods]
        colors=["#4f83f5" if m=="RDASNet" else "#2a3d6b" for m in methods]
        bars=ax.bar(methods,vals,color=colors,width=0.55,edgecolor='none',zorder=3)
        for bar,m in zip(bars,methods):
            if m=="RDASNet": bar.set_edgecolor('#7aaaf8'); bar.set_linewidth(1.8)
        ymax=max(abs(v) for v in vals) if vals else 1
        for bar,val in zip(bars,vals):
            fmt=f"{val:.2f}" if mkey=="PSNR" else (f"{val:.1f}" if mkey=="MSE" else f"{val:.4f}")
            ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+ymax*0.025,fmt,
                    ha='center',va='bottom',fontsize=7.5,color='#7a9fd4',fontfamily='monospace',fontweight='bold')
        ax.set_title(mtitle,color='#7a9fd4',fontsize=9.5,fontweight='bold',pad=10,fontfamily='monospace')
        ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods,color='#5a7abf',fontsize=8.5,fontfamily='monospace')
        ax.tick_params(colors='#3d5a8a',which='both')
        for sp in ['bottom','left']: ax.spines[sp].set_color('#1a2240')
        for sp in ['top','right']:   ax.spines[sp].set_visible(False)
        ax.tick_params(axis='y',labelcolor='#3d5a8a',labelsize=7)
        ax.set_ylim(0,ymax*1.25); ax.grid(axis='y',color='#151c35',linewidth=0.7,zorder=0); ax.set_axisbelow(True)
    plt.tight_layout(pad=1.8); return fig


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    st.markdown("""
    <div class="hero">
        <div class="hero-tag">Deep Learning · Remote Sensing</div>
        <div class="hero-title">RDAS<span>Net</span> v2</div>
        <div class="hero-sub">Residual Dense Attention Network for Satellite Image Denoising</div>
        <div class="hero-pills">
            <span class="pill active">RDASNet v2</span>
            <span class="pill">Dense Connections</span>
            <span class="pill">Residual Blocks</span>
            <span class="pill">Attention Mechanism</span>
            <span class="pill">PSNR · SSIM · MSE · UQI</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    model, model_ok, model_err = load_model()

    if model_ok:
        st.markdown('<div class="status-ok">✓ RDASNet v2 loaded — tile-based inference active (any image size supported)</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-warn">⚠ Model load failed — demo mode</div>', unsafe_allow_html=True)
        with st.expander("🔧 Fix: re-save your model from Colab", expanded=True):
            st.markdown(f"**Error:** `{model_err}`\n\n"
                "Run this in your Colab to create a version-agnostic file:\n"
                "```python\nmodel.save('RDASNet_v2_latest.h5')   # HDF5 — no version issues\n```\n"
                "Then replace your `.keras` file with the `.h5` file and update `_MODEL_PATH`.")

    # ── Controls ───────────────────────────────────────────────────────────────
    col_up, col_s, col_m = st.columns([3,1,1])
    with col_up:
        uploaded = st.file_uploader("Upload a satellite image (PNG / JPG / TIF)",
                                    type=["png","jpg","jpeg","tif","tiff"])
    with col_s:
        st.markdown("<br>", unsafe_allow_html=True)
        noise_sigma = st.slider("Noise σ", 10, 60, 25, 5,
            help="RDASNet was trained on noisy images. Set σ to match your training noise level (usually 25).")
    with col_m:
        st.markdown("<br>", unsafe_allow_html=True)
        med_size = st.select_slider("Median kernel", [3,5,7], value=3)

    if not uploaded:
        st.markdown("""
        <div style="background:#090c18;border:2px dashed #1a2240;border-radius:14px;
                    padding:4rem;text-align:center;margin-top:1rem;">
            <div style="font-size:3rem;margin-bottom:1rem">🛰️</div>
            <div style="color:#3d5a8a;font-size:1rem;margin-bottom:.4rem">Upload a satellite image to begin</div>
            <div style="color:#151c35;font-size:.8rem">PNG · JPG · TIFF supported — any resolution</div>
        </div>""", unsafe_allow_html=True)
        return

    img_pil  = Image.open(uploaded).convert("RGB")
    original = np.array(img_pil)
    H, W     = original.shape[:2]

    st.caption(f"Image loaded: {W}×{H} px — inference will use {MODEL_TILE}×{MODEL_TILE} overlapping tiles")

    btn_col, _ = st.columns([1,4])
    with btn_col:
        run = st.button("▶  Run Denoising Comparison", use_container_width=True)

    if run:
        with st.spinner("Processing…"):
            prog = st.progress(0, text="Adding Gaussian noise…")
            noisy = add_gaussian_noise(original, sigma=noise_sigma)

            prog.progress(18, text="Gaussian filter…")
            gauss_out = apply_gaussian_filter(noisy)

            prog.progress(35, text="Median filter…")
            median_out = apply_median_filter(noisy, size=med_size)

            prog.progress(52, text=f"RDASNet — tiling {W}×{H} image into {MODEL_TILE}×{MODEL_TILE} patches…")
            if model_ok:
                try:
                    rdas_out = predict_tiled(model, noisy, tile=MODEL_TILE, overlap=TILE_OVERLAP)
                except Exception as ex:
                    st.warning(f"Inference error: {ex}")
                    rdas_out = demo_rdas(noisy)
            else:
                rdas_out = demo_rdas(noisy)

            prog.progress(88, text="Computing metrics…")
            metrics = {
                "Noisy":    compute_all(original, noisy),
                "Gaussian": compute_all(original, gauss_out),
                "Median":   compute_all(original, median_out),
                "RDASNet":  compute_all(original, rdas_out),
            }
            prog.progress(100); time.sleep(0.15); prog.empty()

        st.session_state["res"] = {
            "original":original,"noisy":noisy,"gauss":gauss_out,
            "median":median_out,"rdas":rdas_out,"metrics":metrics,
            "sigma":noise_sigma,"med":med_size,
        }

    if "res" not in st.session_state:
        return

    R=st.session_state["res"]; metrics=R["metrics"]; rdas_m=metrics["RDASNet"]; noisy_m=metrics["Noisy"]

    st.markdown("---")

    # ── Section 1 — Visuals ────────────────────────────────────────────────────
    st.markdown('<div class="section-lbl">🖼 Visual Output Comparison</div>', unsafe_allow_html=True)
    c1,c2,c3,c4 = st.columns(4)
    for col,arr,lbl,rdas in [
        (c1,R["noisy"],  f"Noisy (σ={R['sigma']})",False),
        (c2,R["gauss"],  "Gaussian Filter",False),
        (c3,R["median"], f"Median ({R['med']}×{R['med']})",False),
        (c4,R["rdas"],   "✦  RDASNet Output",True),
    ]:
        with col:
            st.markdown(f'<div class="img-lbl {"rdas" if rdas else ""}">{lbl}</div>', unsafe_allow_html=True)
            st.image(arr, use_container_width=True)

    st.markdown("---")

    # ── Section 2 — Metrics ────────────────────────────────────────────────────
    st.markdown('<div class="section-lbl">📐 RDASNet Performance Metrics (vs Original)</div>', unsafe_allow_html=True)
    m1,m2,m3,m4=st.columns(4)
    pg=rdas_m["PSNR"]-noisy_m["PSNR"]; sg=rdas_m["SSIM"]-noisy_m["SSIM"]
    md=noisy_m["MSE"]-rdas_m["MSE"];   ug=rdas_m["UQI"]-noisy_m["UQI"]

    with m1: st.markdown(f"""<div class="metric-box hi"><div class="metric-lbl">PSNR</div>
        <div class="metric-num">{rdas_m['PSNR']:.2f}</div><div class="metric-unit">dB — higher is better</div>
        <div class="metric-badge">+{pg:.2f} dB vs Noisy</div></div>""",unsafe_allow_html=True)
    with m2: st.markdown(f"""<div class="metric-box hi"><div class="metric-lbl">SSIM</div>
        <div class="metric-num">{rdas_m['SSIM']:.4f}</div><div class="metric-unit">Structural Similarity — max 1.0</div>
        <div class="metric-badge">+{sg:.4f} vs Noisy</div></div>""",unsafe_allow_html=True)
    with m3: st.markdown(f"""<div class="metric-box hi"><div class="metric-lbl">MSE</div>
        <div class="metric-num">{rdas_m['MSE']:.2f}</div><div class="metric-unit">Mean Squared Error — lower is better</div>
        <div class="metric-badge warn">↓ {md:.2f} vs Noisy</div></div>""",unsafe_allow_html=True)
    with m4: st.markdown(f"""<div class="metric-box hi"><div class="metric-lbl">UQI</div>
        <div class="metric-num">{rdas_m['UQI']:.4f}</div><div class="metric-unit">Universal Quality Index — max 1.0</div>
        <div class="metric-badge">+{ug:.4f} vs Noisy</div></div>""",unsafe_allow_html=True)

    st.markdown("---")

    # ── Section 3 — Bar chart ──────────────────────────────────────────────────
    st.markdown('<div class="section-lbl">📊 Method Comparison — Bar Graph</div>', unsafe_allow_html=True)
    fig=draw_bar_chart(metrics); st.pyplot(fig,use_container_width=True); plt.close(fig)

    st.markdown("---")

    # ── Section 4 — Table ─────────────────────────────────────────────────────
    st.markdown('<div class="section-lbl">📋 Complete Metrics Table</div>', unsafe_allow_html=True)
    import pandas as pd
    st.dataframe(pd.DataFrame([
        {"Method":m,"PSNR (dB)":f"{v['PSNR']:.4f}","SSIM":f"{v['SSIM']:.4f}",
         "MSE":f"{v['MSE']:.4f}","UQI":f"{v['UQI']:.4f}"}
        for m,v in metrics.items()
    ]),use_container_width=True,hide_index=True)

    st.markdown("<br>",unsafe_allow_html=True)
    dl,_=st.columns([1,5])
    with dl:
        buf=io.BytesIO(); Image.fromarray(R["rdas"]).save(buf,format="PNG")
        st.download_button("⬇  Download RDASNet Output",buf.getvalue(),"rdas_denoised.png","image/png")


if __name__ == "__main__":
    main()
