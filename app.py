import streamlit as st
import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="EmotionAI",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
#  CUSTOM CSS  ─  dark editorial aesthetic
# ─────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&family=Syne:wght@700;800&display=swap');

/* ── Global reset ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {
    background: #080c14 !important;
    color: #e2e8f0 !important;
    font-family: 'DM Sans', sans-serif !important;
}

/* ── Fine grid background ── */
[data-testid="stAppViewContainer"]::before {
    content: '';
    position: fixed;
    inset: 0;
    background-image:
        linear-gradient(rgba(255,255,255,0.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,0.025) 1px, transparent 1px);
    background-size: 48px 48px;
    pointer-events: none;
    z-index: 0;
}

/* ── Ambient orbs ── */
[data-testid="stAppViewContainer"]::after {
    content: '';
    position: fixed;
    top: -100px; left: -100px;
    width: 420px; height: 420px;
    border-radius: 50%;
    background: rgba(37,99,235,0.07);
    filter: blur(80px);
    pointer-events: none;
    z-index: 0;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.02) !important;
    border-right: 1px solid rgba(255,255,255,0.07) !important;
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
[data-testid="stSidebarContent"] { padding: 28px 20px !important; }

/* ── Sidebar branding ── */
.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 12px;
    padding-bottom: 22px;
    border-bottom: 1px solid rgba(255,255,255,0.07);
    margin-bottom: 22px;
}
.sidebar-logo {
    width: 38px; height: 38px;
    background: linear-gradient(135deg, #2563eb, #7c3aed);
    border-radius: 10px;
    display: flex; align-items: center; justify-content: center;
    font-size: 20px;
}
.sidebar-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 16px;
    letter-spacing: -0.01em;
    line-height: 1.1;
}
.sidebar-sub {
    font-family: 'DM Mono', monospace;
    font-size: 10px;
    color: #475569 !important;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Badges ── */
.badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 99px;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    font-family: 'DM Mono', monospace;
}
.badge-blue  { background: rgba(37,99,235,0.12);  color: #60a5fa; border: 1px solid rgba(37,99,235,0.22); }
.badge-green { background: rgba(34,197,94,0.10);  color: #4ade80; border: 1px solid rgba(34,197,94,0.22); }
.badge-dot   { width:6px; height:6px; border-radius:50%; display:inline-block; }

/* ── Glass panel ── */
.panel {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 20px;
    padding: 24px;
    backdrop-filter: blur(16px);
    position: relative;
    overflow: hidden;
}

/* ── Section label ── */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #475569;
    margin-bottom: 16px;
}

/* ── Emotion card ── */
.emotion-card {
    border-radius: 20px;
    padding: 36px 24px;
    text-align: center;
    position: relative;
    overflow: hidden;
}
.emotion-glow {
    position: absolute;
    top: 50%; left: 50%;
    transform: translate(-50%,-50%);
    width: 200px; height: 200px;
    border-radius: 50%;
    filter: blur(50px);
    pointer-events: none;
    z-index: 0;
}
.emotion-emoji  { font-size: 64px; line-height: 1; margin-bottom: 14px; position: relative; z-index: 1; }
.emotion-label  {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 30px;
    letter-spacing: -0.02em;
    position: relative;
    z-index: 1;
    margin-bottom: 10px;
}
.emotion-conf {
    font-family: 'DM Mono', monospace;
    font-size: 13px;
    opacity: 0.75;
    display: inline-block;
    padding: 5px 18px;
    border-radius: 99px;
    position: relative;
    z-index: 1;
}

/* ── Bar chart rows ── */
.bar-row {
    display: flex;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
}
.bar-emoji { font-size: 15px; width: 20px; text-align: center; }
.bar-label {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    width: 62px;
}
.bar-track { flex: 1; height: 6px; background: rgba(255,255,255,0.06); border-radius: 99px; overflow: hidden; }
.bar-fill  { height: 100%; border-radius: 99px; transition: width 0.8s ease; }
.bar-val {
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    width: 42px;
    text-align: right;
}

/* ── System info table ── */
.info-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    border-bottom: 1px solid rgba(255,255,255,0.04);
    font-size: 12px;
}
.info-key   { color: #475569; }
.info-val   { font-family: 'DM Mono', monospace; color: #94a3b8; }
.info-green { color: #4ade80 !important; }
.info-amber { color: #fbbf24 !important; }

/* ── Webcam panel ── */
.webcam-feed {
    height: 110px;
    background: rgba(0,0,0,0.3);
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.05);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-direction: column;
    gap: 6px;
    opacity: 0.35;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #94a3b8;
}

/* ── Streamlit button overrides ── */
.stButton > button {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    border-radius: 10px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
    padding: 8px 20px !important;
    transition: all 0.2s !important;
    letter-spacing: 0.02em !important;
}
.stButton > button:first-child {
    background: linear-gradient(135deg, #14532d, #16a34a) !important;
    color: white !important;
    border: none !important;
}
.stButton > button:first-child:hover {
    transform: translateY(-1px);
    box-shadow: 0 6px 20px rgba(22,163,74,0.3) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.02) !important;
    border: 1.5px dashed rgba(255,255,255,0.12) !important;
    border-radius: 16px !important;
    padding: 24px !important;
    transition: all 0.3s !important;
}
[data-testid="stFileUploader"]:hover {
    border-color: rgba(99,179,237,0.4) !important;
    background: rgba(99,179,237,0.03) !important;
}
[data-testid="stFileUploader"] label { color: #94a3b8 !important; }

/* ── Divider ── */
hr { border-color: rgba(255,255,255,0.06) !important; }

/* ── Spinner ── */
[data-testid="stSpinner"] > div { color: #60a5fa !important; }

/* ── Footer ── */
.footer {
    text-align: center;
    font-family: 'DM Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.08em;
    color: #1e293b;
    padding: 20px 0 10px;
    text-transform: uppercase;
}

/* ── Hide Streamlit default chrome ── */
#MainMenu, footer, header { visibility: hidden; }
[data-testid="stDecoration"] { display: none; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  EMOTION CONFIG
# ─────────────────────────────────────────────
EMOTIONS = {
    "happy":    {"emoji": "😄", "label": "Happy",    "color": "#00e5a0", "glow": "rgba(0,229,160,0.25)"},
    "sad":      {"emoji": "😢", "label": "Sad",      "color": "#4d96ff", "glow": "rgba(77,150,255,0.25)"},
    "angry":    {"emoji": "😡", "label": "Angry",    "color": "#ff4757", "glow": "rgba(255,71,87,0.25)"},
    "surprise": {"emoji": "😲", "label": "Surprise", "color": "#ffd93d", "glow": "rgba(255,217,61,0.25)"},
    "fear":     {"emoji": "😨", "label": "Fear",     "color": "#a855f7", "glow": "rgba(168,85,247,0.25)"},
    "disgust":  {"emoji": "🤢", "label": "Disgust",  "color": "#22c55e", "glow": "rgba(34,197,94,0.25)"},
    "neutral":  {"emoji": "😐", "label": "Neutral",  "color": "#94a3b8", "glow": "rgba(148,163,184,0.25)"},
}

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
if "run_webcam" not in st.session_state:
    st.session_state.run_webcam = False

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
        <div class="sidebar-logo">🎭</div>
        <div>
            <div class="sidebar-title">EmotionAI</div>
            <div class="sidebar-sub">Facial Analysis System</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="display:flex; gap:8px; flex-wrap:wrap; margin-bottom:20px;">
        <span class="badge badge-blue">
            <span class="badge-dot" style="background:#60a5fa;"></span>DeepFace
        </span>
        <span class="badge badge-green">
            <span class="badge-dot" style="background:#4ade80;"></span>Live
        </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-label">🎥 Webcam Controls</div>', unsafe_allow_html=True)

    col_s, col_e = st.columns(2)
    with col_s:
        if st.button("▶ Start", use_container_width=True):
            st.session_state.run_webcam = True
    with col_e:
        if st.button("■ Stop", use_container_width=True):
            st.session_state.run_webcam = False

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">ℹ️ About</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:12px; color:#475569; line-height:1.7;">
        Powered by <span style="color:#94a3b8;">DeepFace</span> and 
        <span style="color:#94a3b8;">OpenCV</span>. Detects 7 core 
        emotions from images or live webcam feed in real time.
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div style="padding: 8px 0 32px;">
    <div style="font-family:'Syne',sans-serif; font-weight:800; font-size:28px;
                letter-spacing:-0.02em; margin-bottom:6px;">
        🎭 Real-Time Emotion Detection
    </div>
    <div style="font-size:14px; color:#475569;">
        AI-powered facial emotion recognition system
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  TWO-COLUMN LAYOUT
# ─────────────────────────────────────────────
left_col, right_col = st.columns([1, 1], gap="large")

# ════════════════════════════════════════════
#  LEFT COLUMN  ─  Upload + System Info
# ════════════════════════════════════════════
with left_col:

    # ── Upload Section ──
    st.markdown('<div class="section-label">📤 Upload Image Analysis</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")

    result = None
    analyzing = False

    if uploaded_file:
        image = Image.open(uploaded_file)
        img_array = np.array(image)

        st.markdown('<div style="margin-top:12px;">', unsafe_allow_html=True)
        st.markdown('<div class="section-label">🖼️ Input Image</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

        with st.spinner("Scanning facial features…"):
            analyzing = True
            try:
                raw = DeepFace.analyze(img_array, actions=["emotion"], enforce_detection=False)
                result = raw[0] if isinstance(raw, list) else raw
                analyzing = False
            except Exception as e:
                st.error(f"❌ Analysis failed: {e}")
                analyzing = False

    # ── System Info Panel ──
    st.markdown("<br>", unsafe_allow_html=True)
    status_class = "info-amber" if analyzing else ("info-green" if result else "")
    status_text  = "Processing…"  if analyzing else ("Complete"   if result else "Awaiting Input")

    st.markdown(f"""
    <div class="panel">
        <div class="section-label">System Info</div>
        <div class="info-row">
            <span class="info-key">Model</span>
            <span class="info-val">DeepFace v0.0.93</span>
        </div>
        <div class="info-row">
            <span class="info-key">Backend</span>
            <span class="info-val">OpenCV + TensorFlow</span>
        </div>
        <div class="info-row">
            <span class="info-key">Mode</span>
            <span class="info-val">Image Analysis</span>
        </div>
        <div class="info-row" style="border:none;">
            <span class="info-key">Status</span>
            <span class="info-val {status_class}">{status_text}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ════════════════════════════════════════════
#  RIGHT COLUMN  ─  Result + Breakdown + Webcam
# ════════════════════════════════════════════
with right_col:

    # ── Dominant Emotion Card ──
    st.markdown('<div class="section-label">🧠 Analysis Result</div>', unsafe_allow_html=True)

    if result:
        dominant_key  = result["dominant_emotion"]
        emotion_data  = EMOTIONS.get(dominant_key, {"emoji": "❓", "label": dominant_key.title(), "color": "#94a3b8", "glow": "rgba(148,163,184,0.2)"})
        confidence    = result["emotion"][dominant_key]

        st.markdown(f"""
        <div class="panel emotion-card" style="background: rgba(255,255,255,0.03);">
            <div class="emotion-glow" style="background:{emotion_data['glow']};"></div>
            <div class="emotion-emoji">{emotion_data['emoji']}</div>
            <div class="emotion-label" style="color:{emotion_data['color']};">
                {emotion_data['label'].upper()}
            </div>
            <div class="emotion-conf"
                 style="background:{emotion_data['glow']};
                        color:{emotion_data['color']};
                        border:1px solid {emotion_data['color']}30;">
                {confidence:.2f}% confidence
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:
        placeholder_icon = "⚙️" if analyzing else "🔍"
        placeholder_text = "Processing…" if analyzing else "Awaiting Analysis"
        st.markdown(f"""
        <div class="panel" style="min-height:200px; display:flex;
             align-items:center; justify-content:center; text-align:center;">
            <div style="opacity:0.3;">
                <div style="font-size:40px; margin-bottom:10px;">{placeholder_icon}</div>
                <div style="font-family:'DM Mono',monospace; font-size:12px;
                            letter-spacing:0.12em; text-transform:uppercase; color:#475569;">
                    {placeholder_text}
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Emotion Breakdown ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">📊 Emotion Breakdown</div>', unsafe_allow_html=True)

    bars_html = '<div class="panel">'
    if result:
        sorted_emotions = sorted(result["emotion"].items(), key=lambda x: x[1], reverse=True)
        for key, val in sorted_emotions:
            e        = EMOTIONS.get(key, {"emoji": "❓", "label": key, "color": "#94a3b8"})
            is_top   = (key == dominant_key)
            bar_col  = e["color"] if is_top else "rgba(255,255,255,0.15)"
            lbl_col  = e["color"] if is_top else "#475569"
            val_col  = e["color"] if is_top else "#475569"
            weight   = "700"     if is_top else "400"
            bars_html += f"""
            <div class="bar-row">
                <span class="bar-emoji">{e['emoji']}</span>
                <span class="bar-label" style="color:{lbl_col}; font-weight:{weight};">{e['label']}</span>
                <div class="bar-track">
                    <div class="bar-fill" style="width:{val:.1f}%; background:{bar_col};
                         box-shadow:{'0 0 8px ' + e['color'] if is_top else 'none'};"></div>
                </div>
                <span class="bar-val" style="color:{val_col}; font-weight:{weight};">{val:.1f}%</span>
            </div>"""
    else:
        for key, e in EMOTIONS.items():
            bars_html += f"""
            <div class="bar-row">
                <span class="bar-emoji" style="opacity:0.25;">{e['emoji']}</span>
                <span class="bar-label" style="color:#1e293b;">{e['label']}</span>
                <div class="bar-track"></div>
                <span class="bar-val" style="color:#1e293b;">—</span>
            </div>"""

    bars_html += "</div>"
    st.markdown(bars_html, unsafe_allow_html=True)

    # ── Webcam Section ──
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("""
    <div class="panel">
        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:14px;">
            <div>
                <div style="font-size:14px; font-weight:600; margin-bottom:2px;">Live Webcam</div>
                <div style="font-size:11px; color:#475569; font-family:'DM Mono',monospace;">Real-time detection</div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    wc_frame   = st.empty()
    wc_result  = st.empty()
    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  WEBCAM LOOP
# ─────────────────────────────────────────────
if st.session_state.run_webcam:
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        st.sidebar.warning("⚠️ Webcam not accessible")
    else:
        while st.session_state.run_webcam:
            ret, frame = cap.read()
            if not ret:
                st.sidebar.error("⚠️ Failed to capture frame")
                break

            try:
                raw = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False)
                res = raw[0] if isinstance(raw, list) else raw

                dom_key    = res["dominant_emotion"]
                dom_conf   = res["emotion"][dom_key]
                e_data     = EMOTIONS.get(dom_key, {"emoji": "❓", "label": dom_key, "color": "#94a3b8"})

                cv2.putText(frame, f"{e_data['label']} {e_data['emoji']}",
                            (20, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 128), 2, cv2.LINE_AA)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                wc_frame.image(frame_rgb, channels="RGB", use_container_width=True)

                wc_result.markdown(f"""
                <div style="background:rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07);
                            border-radius:14px; padding:14px 18px; display:flex;
                            align-items:center; gap:14px; margin-top:10px;">
                    <span style="font-size:30px;">{e_data['emoji']}</span>
                    <div>
                        <div style="font-family:'Syne',sans-serif; font-weight:800; font-size:18px;
                                    color:{e_data['color']}; letter-spacing:-0.01em;">
                            {e_data['label'].upper()}
                        </div>
                        <div style="font-family:'DM Mono',monospace; font-size:11px; color:#475569;">
                            {dom_conf:.2f}% confidence
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

            except Exception as e:
                wc_result.error(f"❌ {e}")
                break

    cap.release()
    cv2.destroyAllWindows()

# ─────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────
st.markdown("<br><hr>", unsafe_allow_html=True)
st.markdown("""
<div class="footer">
    💡 Tip — Ensure good lighting and clear face visibility for best results
</div>
""", unsafe_allow_html=True)
