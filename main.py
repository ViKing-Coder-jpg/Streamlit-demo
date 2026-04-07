import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Neural Networks Explorer",
    page_icon="⬡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600&display=swap');

html, body, [class*="css"] {
    font-family: 'JetBrains Mono', monospace;
}
.stApp { background-color: #0d1117; color: #e6edf3; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #161b22 !important;
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* Metric cards */
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    padding: 12px 16px;
}
[data-testid="stMetricValue"] { color: #58a6ff !important; font-size: 1.6rem !important; }
[data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.75rem !important; letter-spacing: 1px; }

/* Tabs */
[data-testid="stTabs"] button {
    background: #161b22;
    color: #8b949e;
    border: 1px solid #30363d;
    border-radius: 4px 4px 0 0;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.5px;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom-color: #58a6ff !important;
    background: #0d1117 !important;
}

/* Buttons */
.stButton > button {
    background: #1f2937;
    color: #e6edf3;
    border: 1px solid #30363d;
    border-radius: 4px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 0.5px;
    transition: all 0.2s;
}
.stButton > button:hover {
    background: #1f6feb;
    border-color: #58a6ff;
    color: white;
}

/* Select boxes */
.stSelectbox > div > div { background: #161b22 !important; border-color: #30363d !important; color: #e6edf3 !important; }

/* Sliders */
.stSlider [data-baseweb="slider"] { background: transparent; }

/* Info boxes */
.insight-box {
    background: #161b22;
    border-left: 3px solid #58a6ff;
    border-radius: 0 6px 6px 0;
    padding: 10px 14px;
    margin-top: 12px;
    font-size: 0.78rem;
    color: #8b949e;
    line-height: 1.7;
}
.insight-box b { color: #58a6ff; }

/* Code / formula boxes */
.formula-box {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 10px 14px;
    font-size: 0.85rem;
    text-align: center;
    color: #bc8cff;
    margin: 8px 0;
}

/* Section headers */
.section-header {
    font-size: 0.7rem;
    color: #8b949e;
    letter-spacing: 2px;
    text-transform: uppercase;
    border-bottom: 1px solid #21262d;
    padding-bottom: 6px;
    margin-bottom: 12px;
}

/* Tag pills */
.tag {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 12px;
    font-size: 0.7rem;
    margin: 2px;
}
.tag-blue  { background: rgba(88,166,255,0.15); color: #58a6ff; border: 1px solid rgba(88,166,255,0.3); }
.tag-orange{ background: rgba(240,136,62,0.15); color: #f0883e; border: 1px solid rgba(240,136,62,0.3); }
.tag-green { background: rgba(63,185,80,0.15);  color: #3fb950; border: 1px solid rgba(63,185,80,0.3); }
.tag-red   { background: rgba(248,81,73,0.15);  color: #f85149; border: 1px solid rgba(248,81,73,0.3); }
.tag-purple{ background: rgba(188,140,255,0.15);color: #bc8cff; border: 1px solid rgba(188,140,255,0.3);}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# ACTIVATION FUNCTIONS
# ─────────────────────────────────────────────
def relu(z):    return np.maximum(0, z)
def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -500, 500)))
def tanh_fn(z): return np.tanh(z)

def activate(z, fn):
    return {"relu": relu, "sigmoid": sigmoid, "tanh": tanh_fn}[fn](z)

def activate_deriv(a, fn):
    if fn == "relu":    return (a > 0).astype(float)
    if fn == "sigmoid": return a * (1 - a)
    return 1 - a ** 2

# ─────────────────────────────────────────────
# DATA GENERATION
# ─────────────────────────────────────────────
def generate_data(dataset, noise, n=120):
    np.random.seed(42)
    if dataset == "Linear (XOR-like)":
        X = np.random.randn(n, 2)
        Y = ((X[:, 0] + X[:, 1]) > 0).astype(float)
    elif dataset == "Nonlinear (Spiral)":
        X = np.random.randn(n, 2)
        Y = (X[:, 0]**2 + X[:, 1]**2 < 1).astype(float)
    else:
        X = np.random.randn(n, 2)
        Y = (np.random.rand(n) > 0.3).astype(float)
    if noise:
        X += np.random.randn(n, 2) * 0.4
    return X, Y

# ─────────────────────────────────────────────
# NETWORK UTILS
# ─────────────────────────────────────────────
def build_structure(n_hidden, n_neurons):
    return [2] + [n_neurons] * n_hidden + [1]

def init_weights(structure):
    W, B = [], []
    for i in range(1, len(structure)):
        scale = np.sqrt(2.0 / structure[i - 1])
        W.append(np.random.randn(structure[i], structure[i - 1]) * scale)
        B.append(np.zeros((structure[i], 1)))
    return W, B

def forward_pass(X, W, B, act_fn):
    a = X.reshape(-1, 1) if X.ndim == 1 else X.T
    activations = [a]
    for li in range(len(W)):
        z = W[li] @ a + B[li]
        a = sigmoid(z) if li == len(W) - 1 else activate(z, act_fn)
        activations.append(a)
    return activations

def compute_loss(y_pred, y_true, loss_fn):
    eps = 1e-9
    y_pred = np.clip(y_pred, eps, 1 - eps)
    if loss_fn == "Mean Squared Error":
        return 0.5 * np.mean((y_pred - y_true) ** 2)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

def train_network(X, Y, structure, lr, epochs, act_fn, loss_fn):
    np.random.seed(0)
    W, B = init_weights(structure)
    history = []
    W_snapshots, grad_snapshots = [], []

    for ep in range(epochs):
        total_loss = 0
        dW = [np.zeros_like(w) for w in W]
        dB = [np.zeros_like(b) for b in B]

        for i in range(len(X)):
            acts = forward_pass(X[i], W, B, act_fn)
            y_pred = acts[-1][0, 0]
            y_true = Y[i]

            loss = compute_loss(y_pred, y_true, loss_fn)
            total_loss += loss

            # Backprop
            if loss_fn == "Mean Squared Error":
                delta = np.array([[y_pred - y_true]])
            else:
                eps = 1e-9
                delta = np.array([[(y_pred - y_true) / (y_pred * (1 - y_pred) + eps)]])
            # output sigmoid derivative
            delta = delta * acts[-1] * (1 - acts[-1])

            for li in range(len(W) - 1, -1, -1):
                dW[li] += delta @ acts[li].T
                dB[li] += delta
                if li > 0:
                    da = W[li].T @ delta
                    delta = da * activate_deriv(acts[li], act_fn)

        n = len(X)
        W = [W[li] - lr * dW[li] / n for li in range(len(W))]
        B = [B[li] - lr * dB[li] / n for li in range(len(B))]
        history.append(total_loss / n)

        if ep % max(1, epochs // 10) == 0:
            W_snapshots.append([w.copy() for w in W])
            grad_snapshots.append([dw / n for dw in dW])

    return history, W, B, W_snapshots, grad_snapshots

# ─────────────────────────────────────────────
# PLOTLY THEME
# ─────────────────────────────────────────────
PLOT_BG   = "#0d1117"
PAPER_BG  = "#0d1117"
GRID_COL  = "#21262d"
AXIS_COL  = "#6e7681"
TEXT_COL  = "#8b949e"
BLUE      = "#58a6ff"
GREEN     = "#3fb950"
ORANGE    = "#f0883e"
PURPLE    = "#bc8cff"
RED       = "#f85149"
TEAL      = "#39d353"

def base_layout(**kwargs):
    layout = dict(
        paper_bgcolor=PAPER_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(
            family="JetBrains Mono, monospace",
            color=TEXT_COL,
            size=11
        ),
        margin=dict(l=40, r=20, t=30, b=40),
        xaxis=dict(
            gridcolor=GRID_COL,
            zerolinecolor="#30363d",
            color=AXIS_COL
        ),
        yaxis=dict(
            gridcolor=GRID_COL,
            zerolinecolor="#30363d",
            color=AXIS_COL
        ),
    )

    # 🔥 KEY FIX — safely merge overrides
    if "xaxis" in kwargs:
        layout["xaxis"].update(kwargs.pop("xaxis"))

    if "yaxis" in kwargs:
        layout["yaxis"].update(kwargs.pop("yaxis"))

    layout.update(kwargs)
    return layout

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⬡ Neural Network")
    st.markdown("<p style='color:#8b949e;font-size:0.75rem;'>Interactive Explorer</p>", unsafe_allow_html=True)
    st.divider()

    dataset    = st.selectbox("DATASET", ["Linear (XOR-like)", "Nonlinear (Spiral)", "Noisy (Gaussian)"])
    lr         = st.slider("LEARNING RATE", 0.001, 1.0, 0.1, 0.001, format="%.3f")
    n_hidden   = st.slider("HIDDEN LAYERS", 1, 4, 2)
    n_neurons  = st.slider("NEURONS PER LAYER", 2, 8, 4)
    epochs     = st.slider("EPOCHS", 10, 500, 100, 10)
    act_fn     = st.selectbox("ACTIVATION FUNCTION", ["sigmoid", "relu", "tanh"])
    loss_fn    = st.selectbox("LOSS FUNCTION", ["Mean Squared Error", "Cross-Entropy"])
    add_noise  = st.toggle("Add Noise", value=False)
    show_grads = st.toggle("Show Gradients", value=True)
    st.divider()
    train_btn  = st.button("▶  TRAIN NETWORK", use_container_width=True, type="primary")
    reset_btn  = st.button("↺  RESET", use_container_width=True)

structure = build_structure(n_hidden, n_neurons)

# Training state
if "history" not in st.session_state:
    st.session_state.history = []
    st.session_state.W_snaps = []
    st.session_state.grad_snaps = []
    st.session_state.trained = False

if reset_btn:
    st.session_state.history = []
    st.session_state.W_snaps = []
    st.session_state.grad_snaps = []
    st.session_state.trained = False
    st.rerun()

if train_btn:
    X, Y = generate_data(dataset, add_noise)
    with st.spinner("Training…"):
        hist, W_f, B_f, W_snaps, grad_snaps = train_network(
            X, Y, structure, lr, epochs, act_fn, loss_fn)
    st.session_state.history    = hist
    st.session_state.W_snaps    = W_snaps
    st.session_state.grad_snaps = grad_snaps
    st.session_state.trained    = True

# ─────────────────────────────────────────────
# TABS
# ─────────────────────────────────────────────
tabs = st.tabs([
    "01 · Neuron",
    "02 · Activations",
    "03 · Architecture",
    "04 · Forward Pass",
    "05 · Loss",
    "06 · Backprop",
    "07 · Complexity",
])

# ════════════════════════════════════════════
# TAB 1 — NEURON COMPUTATION
# ════════════════════════════════════════════
with tabs[0]:
    st.markdown("<div class='section-header'>NEURON COMPUTATION — WEIGHTED SUM + ACTIVATION</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("**Adjust Inputs & Weights**")
        x1 = st.slider("x₁ (input 1)", -2.0, 2.0, 0.8, 0.1, key="x1")
        x2 = st.slider("x₂ (input 2)", -2.0, 2.0, 0.5, 0.1, key="x2")
        w1 = st.slider("w₁ (weight 1)", -2.0, 2.0, 0.6, 0.1, key="w1")
        w2 = st.slider("w₂ (weight 2)", -2.0, 2.0, -0.3, 0.1, key="w2")
        b  = st.slider("b (bias)", -2.0, 2.0, 0.1, 0.1, key="bias")

        z  = w1 * x1 + w2 * x2 + b
        a  = float(activate(np.array([z]), act_fn)[0])

        st.markdown(f"""
        <div class='formula-box'>z = w₁·x₁ + w₂·x₂ + b<br>
        z = ({w1:.1f})·({x1:.1f}) + ({w2:.1f})·({x2:.1f}) + {b:.1f} = <b style='color:#58a6ff'>{z:.4f}</b></div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class='formula-box'>a = {act_fn}(z) = {act_fn}({z:.4f}) = <b style='color:#3fb950'>{a:.5f}</b></div>
        """, unsafe_allow_html=True)

        cm1, cm2, cm3 = st.columns(3)
        cm1.metric("z (pre-act)", f"{z:.4f}")
        cm2.metric("a (output)", f"{a:.4f}")
        cm3.metric("activation", act_fn.upper())

    with col2:
        # Neuron diagram
        fig = go.Figure()
        fig.update_layout(**base_layout(height=360, showlegend=False,
            xaxis=dict(visible=False, range=[-0.1, 1.1]),
            yaxis=dict(visible=False, range=[-0.1, 1.1])))

        # Input nodes
        for i, (xi, yi_pos, label, val) in enumerate(
                [(0.05, 0.75, "x₁", x1), (0.05, 0.25, "x₂", x2)]):
            fig.add_trace(go.Scatter(x=[xi], y=[yi_pos], mode="markers+text",
                marker=dict(size=38, color="#1a2332", line=dict(color="#30363d", width=1.5)),
                text=[f"{val:.2f}"], textposition="middle center",
                textfont=dict(color="#e6edf3", size=11)))
            fig.add_annotation(x=xi, y=yi_pos + 0.12, text=label,
                showarrow=False, font=dict(color="#8b949e", size=10))

        # Hidden neuron
        fig.add_trace(go.Scatter(x=[0.5], y=[0.5], mode="markers+text",
            marker=dict(size=52, color="#1a2640", line=dict(color="#1f6feb", width=2)),
            text=[f"z={z:.2f}"], textposition="middle center",
            textfont=dict(color="#e6edf3", size=10)))
        fig.add_annotation(x=0.5, y=0.65, text="Σ",
            showarrow=False, font=dict(color="#8b949e", size=14))

        # Output neuron
        fig.add_trace(go.Scatter(x=[0.92], y=[0.5], mode="markers+text",
            marker=dict(size=48, color="#142814", line=dict(color="#3fb950", width=2)),
            text=[f"a={a:.3f}"], textposition="middle center",
            textfont=dict(color="#e6edf3", size=10)))
        fig.add_annotation(x=0.92, y=0.65, text=act_fn,
            showarrow=False, font=dict(color="#8b949e", size=10))

        # Arrows
        w_cols = [BLUE if w1 >= 0 else RED, BLUE if w2 >= 0 else RED]
        for (xs, ys, xe, ye, lbl, col) in [
            (0.1, 0.75, 0.46, 0.54, f"w={w1:.1f}", w_cols[0]),
            (0.1, 0.25, 0.46, 0.46, f"w={w2:.1f}", w_cols[1]),
            (0.55, 0.5, 0.88, 0.5, act_fn, "#8b949e"),
        ]:
            fig.add_annotation(ax=xs, ay=ys, x=xe, y=ye, xref="x", yref="y",
                axref="x", ayref="y", showarrow=True,
                arrowhead=2, arrowwidth=2, arrowcolor=col)
            mx, my = (xs + xe) / 2, (ys + ye) / 2 + 0.06
            fig.add_annotation(x=mx, y=my, text=lbl, showarrow=False,
                font=dict(color=col, size=9))

        # Bias
        fig.add_annotation(x=0.5, y=0.2, text=f"b = {b:.2f}",
            showarrow=True, ax=0.5, ay=0.35, axref="x", ayref="y",
            xref="x", yref="y", arrowhead=2, arrowcolor="#6e7681",
            font=dict(color="#6e7681", size=9))

        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""<div class='insight-box'>
    <b>Observe:</b> The weighted sum z can be any real value. The activation function squashes it into
    a bounded range. The bias b shifts the decision threshold — it lets the neuron activate even when
    all inputs are zero. Try setting w₁ negative: the line from x₁ turns red.
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 2 — ACTIVATION FUNCTIONS
# ════════════════════════════════════════════
with tabs[1]:
    st.markdown("<div class='section-header'>ACTIVATION FUNCTIONS — NON-LINEARITY</div>", unsafe_allow_html=True)

    z_range  = np.linspace(-6, 6, 400)
    act_input = st.slider("Input z", -5.0, 5.0, 0.0, 0.1, key="act_z")

    info_map = {
        "relu":    dict(name="RELU",    range="[0, ∞)",  sat="No",  deriv="1 if z>0 else 0"),
        "sigmoid": dict(name="SIGMOID", range="(0, 1)",  sat="Yes", deriv="σ(z)·(1−σ(z))"),
        "tanh":    dict(name="TANH",    range="(−1, 1)", sat="Yes", deriv="1 − tanh²(z)"),
    }
    info = info_map[act_fn]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected", info["name"])
    c2.metric("Output Range", info["range"])
    c3.metric("Saturates?", info["sat"])
    c4.metric("Derivative", info["deriv"])

    fig = go.Figure()
    fig.update_layout(**base_layout(height=350,
        xaxis=dict(title="z (input)", gridcolor=GRID_COL, zerolinecolor="#30363d", color=AXIS_COL),
        yaxis=dict(title="a (output)", gridcolor=GRID_COL, zerolinecolor="#30363d", color=AXIS_COL),
        showlegend=True,
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1, font=dict(size=10))))

    colors = {"relu": BLUE, "sigmoid": ORANGE, "tanh": GREEN}
    fns    = {"relu": relu, "sigmoid": sigmoid, "tanh": tanh_fn}
    for name, fn in fns.items():
        y = fn(z_range)
        fig.add_trace(go.Scatter(x=z_range, y=y, name=name.upper(),
            line=dict(color=colors[name], width=2.5)))

    # Marker for selected act_fn at act_input
    marker_val = float(fns[act_fn](np.array([act_input]))[0])
    fig.add_trace(go.Scatter(x=[act_input], y=[marker_val], mode="markers",
        marker=dict(size=12, color="#fff", line=dict(color=PURPLE, width=2.5)),
        name=f"z={act_input:.2f} → {marker_val:.4f}", showlegend=True))
    fig.add_vline(x=act_input, line=dict(color="#8b949e", dash="dash", width=1))
    fig.add_hline(y=marker_val, line=dict(color="#8b949e", dash="dash", width=1))

    # Saturation shading for sigmoid
    fig.add_vrect(x0=3, x1=6, fillcolor=ORANGE, opacity=0.05, line_width=0, annotation_text="saturation", annotation_position="top left")
    fig.add_vrect(x0=-6, x1=-3, fillcolor=ORANGE, opacity=0.05, line_width=0)

    st.plotly_chart(fig, use_container_width=True)

    st.markdown(f"""
    <span class='tag tag-blue'>ReLU — max(0,z)</span>
    <span class='tag tag-orange'>Sigmoid — 1/(1+e⁻ᶻ)</span>
    <span class='tag tag-green'>Tanh — (eᶻ-e⁻ᶻ)/(eᶻ+e⁻ᶻ)</span>
    """, unsafe_allow_html=True)

    st.markdown("""<div class='insight-box'>
    <b>Observe:</b> ReLU is linear for positive inputs and zero for negatives — fast and avoids
    vanishing gradients. Sigmoid saturates near 0 and 1, causing gradients to vanish. Tanh is
    zero-centered, which helps gradient flow. The shaded regions highlight where saturation occurs.
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 3 — ARCHITECTURE
# ════════════════════════════════════════════
with tabs[2]:
    st.markdown("<div class='section-header'>NETWORK ARCHITECTURE — LAYERS & CONNECTIONS</div>", unsafe_allow_html=True)

    total_params = sum(structure[i] * structure[i-1] + structure[i] for i in range(1, len(structure)))
    total_conns  = sum(structure[i] * structure[i-1] for i in range(1, len(structure)))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Layers",   len(structure))
    c2.metric("Hidden Layers",  n_hidden)
    c3.metric("Parameters",     total_params)
    c4.metric("Connections",    total_conns)

    # Draw network diagram
    max_n = max(structure)
    fig   = go.Figure()
    fig.update_layout(**base_layout(height=420, showlegend=False,
        xaxis=dict(visible=False, range=[-0.05, 1.05]),
        yaxis=dict(visible=False, range=[-0.05, 1.05])))

    n_layers = len(structure)
    layer_x  = [i / (n_layers - 1) for i in range(n_layers)]
    layer_y  = []
    for n in structure:
        spacing = min(0.18, 0.9 / max(n, 1))
        ys = [0.5 + (j - (n - 1) / 2) * spacing for j in range(n)]
        layer_y.append(ys)

    layer_colors = ["#1a2a4a", "#1a2a3a", "#1a3a1a", "#2a2a1a", "#2a1a1a"]
    border_colors = ["#2f81f7", "#58a6ff", "#3fb950", "#f0883e", "#f85149"]
    labels = (["INPUT"] + [f"HIDDEN {i+1}" for i in range(n_hidden)] + ["OUTPUT"])

    # Edges
    for li in range(n_layers - 1):
        for yi in layer_y[li]:
            for yj in layer_y[li + 1]:
                fig.add_trace(go.Scatter(
                    x=[layer_x[li], layer_x[li + 1]],
                    y=[yi, yj], mode="lines",
                    line=dict(color="#21262d", width=0.7)))

    # Nodes
    for li, (lx, ys) in enumerate(zip(layer_x, layer_y)):
        nr = min(16, int(180 / max(len(ys), 1)))
        fig.add_trace(go.Scatter(
            x=[lx] * len(ys), y=ys, mode="markers",
            marker=dict(size=nr * 2,
                        color=layer_colors[li % len(layer_colors)],
                        line=dict(color=border_colors[li % len(border_colors)], width=1.5))))
        fig.add_annotation(x=lx, y=max(ys) + 0.08, text=labels[li],
            showarrow=False, font=dict(color="#8b949e", size=9))
        fig.add_annotation(x=lx, y=min(ys) - 0.07, text=f"{structure[li]}n",
            showarrow=False, font=dict(color="#6e7681", size=9))

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""<div class='insight-box'>
    <b>Observe:</b> Each circle is a neuron; each line is a weighted connection. Input layer
    receives raw features (2 here). Hidden layers learn abstract representations. Output layer
    gives the final prediction. More neurons and layers = more capacity, but also risk of overfitting.
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 4 — FORWARD PROPAGATION
# ════════════════════════════════════════════
with tabs[3]:
    st.markdown("<div class='section-header'>FORWARD PROPAGATION — DATA FLOW</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])

    with col1:
        np.random.seed(7)
        x_demo = np.random.randn(2)
        W_demo, B_demo = init_weights(structure)
        acts_demo = forward_pass(x_demo, W_demo, B_demo, act_fn)

        st.markdown("**Sample Input**")
        st.markdown(f"<div class='formula-box'>x = [{x_demo[0]:.4f}, {x_demo[1]:.4f}]</div>", unsafe_allow_html=True)

        for li, a in enumerate(acts_demo):
            vals = a.flatten()[:4]
            more = "…" if a.size > 4 else ""
            lname = "Input" if li == 0 else ("Output" if li == len(acts_demo) - 1 else f"Hidden {li}")
            col_s = GREEN if li == len(acts_demo) - 1 else BLUE
            st.markdown(f"""
            <div style='display:flex; align-items:center; gap:10px; padding:6px 8px;
                        background:#161b22; border-radius:4px; margin-bottom:6px;
                        border-left:3px solid {col_s};'>
                <span style='color:#8b949e;font-size:0.75rem;min-width:80px;'>{lname}</span>
                <span style='color:{col_s};font-size:0.78rem;'>[{", ".join(f"{v:.3f}" for v in vals)}{more}]</span>
            </div>""", unsafe_allow_html=True)

        pred = acts_demo[-1].flatten()[0]
        st.markdown(f"<div class='formula-box'><b>Prediction:</b> {pred:.5f}  →  class {'1' if pred > 0.5 else '0'}</div>", unsafe_allow_html=True)

    with col2:
        # Animated step-through network
        fig = go.Figure()
        n_layers = len(structure)
        layer_x  = [i / (n_layers - 1) for i in range(n_layers)]
        layer_y  = []
        for n in structure:
            sp = min(0.18, 0.9 / max(n, 1))
            layer_y.append([0.5 + (j - (n-1)/2)*sp for j in range(n)])

        fig.update_layout(**base_layout(height=400, showlegend=False,
            xaxis=dict(visible=False, range=[-0.05, 1.05]),
            yaxis=dict(visible=False, range=[-0.05, 1.05])))

        for li in range(n_layers - 1):
            for yi in layer_y[li]:
                for yj in layer_y[li+1]:
                    fig.add_trace(go.Scatter(
                        x=[layer_x[li], layer_x[li+1]], y=[yi, yj], mode="lines",
                        line=dict(color="#21262d", width=0.8)))

        for li, (lx, ys) in enumerate(zip(layer_x, layer_y)):
            acts = acts_demo[li].flatten()
            intensities = np.abs(acts[:len(ys)])
            intensities = intensities / (intensities.max() + 1e-9)
            nr = min(18, int(200 / max(len(ys), 1)))
            colors_nodes = [f"rgba(31,111,235,{0.3 + 0.7*v:.2f})" for v in intensities]
            fig.add_trace(go.Scatter(
                x=[lx]*len(ys), y=ys, mode="markers",
                marker=dict(size=nr*2, color=colors_nodes,
                            line=dict(color=BLUE if li > 0 else "#2f81f7", width=1.5)),
                hovertext=[f"{acts[j]:.3f}" for j in range(len(ys))],
                hoverinfo="text"))
            lname = "IN" if li == 0 else ("OUT" if li == n_layers-1 else f"H{li}")
            fig.add_annotation(x=lx, y=0.98, text=lname,
                showarrow=False, font=dict(color="#8b949e", size=9))

        st.plotly_chart(fig, use_container_width=True)
        st.caption("Node brightness ∝ activation magnitude. Hover for exact values.")

    st.markdown("""<div class='insight-box'>
    <b>Observe:</b> Data flows left → right. Each layer applies a linear transform then an activation.
    Brighter nodes have higher activations. The output neuron collapses everything into a single
    probability. Click <b>Train Network</b> in the sidebar and return here to see how activations shift.
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 5 — LOSS FUNCTION
# ════════════════════════════════════════════
with tabs[4]:
    st.markdown("<div class='section-header'>LOSS FUNCTION — MEASURING PREDICTION ERROR</div>", unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1])
    with col1:
        y_pred_sl = st.slider("Prediction ŷ", 0.01, 0.99, 0.70, 0.01, key="ypred")
        y_true_sl = st.slider("True Label y", 0.0, 1.0, 1.0, 0.01, key="ytrue")

    eps = 1e-9
    mse_val = 0.5 * (y_pred_sl - y_true_sl) ** 2
    ce_val  = -(y_true_sl * np.log(y_pred_sl + eps) + (1 - y_true_sl) * np.log(1 - y_pred_sl + eps))

    with col2:
        c1, c2, c3 = st.columns(3)
        c1.metric("MSE Loss", f"{mse_val:.4f}")
        c2.metric("CE Loss",  f"{ce_val:.4f}")
        c3.metric("Error |ŷ−y|", f"{abs(y_pred_sl - y_true_sl):.4f}")

    preds = np.linspace(0.01, 0.99, 300)
    mse_curve = 0.5 * (preds - y_true_sl)**2
    ce_curve  = np.minimum(5, -(y_true_sl * np.log(preds + eps) + (1 - y_true_sl) * np.log(1 - preds + eps)))

    fig = go.Figure()
    fig.update_layout(**base_layout(height=320,
        xaxis=dict(title="Prediction ŷ", gridcolor=GRID_COL, color=AXIS_COL),
        yaxis=dict(title="Loss", gridcolor=GRID_COL, color=AXIS_COL, range=[0, 3]),
        showlegend=True,
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1, font=dict(size=10))))

    fig.add_trace(go.Scatter(x=preds, y=mse_curve, name="MSE",
        line=dict(color=ORANGE, width=2.5)))
    fig.add_trace(go.Scatter(x=preds, y=ce_curve, name="Cross-Entropy",
        line=dict(color=PURPLE, width=2.5)))
    fig.add_trace(go.Scatter(x=[y_pred_sl], y=[mse_val], name="Current (MSE)",
        mode="markers", marker=dict(size=12, color=ORANGE, symbol="circle",
        line=dict(color="white", width=2))))
    fig.add_trace(go.Scatter(x=[y_pred_sl], y=[ce_val], name="Current (CE)",
        mode="markers", marker=dict(size=12, color=PURPLE, symbol="diamond",
        line=dict(color="white", width=2))))
    fig.add_vline(x=y_true_sl, line=dict(color=GREEN, dash="dot", width=1.5),
        annotation_text="y_true", annotation_font=dict(color=GREEN, size=10))

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("""<div class='insight-box'>
    <b>Observe:</b> MSE penalizes all errors proportionally (quadratic). Cross-Entropy explodes
    as ŷ → 0 when y=1, making confident wrong predictions very costly. As ŷ → y (true label),
    both losses approach 0. The vertical line shows the true label position.
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 6 — BACKPROPAGATION
# ════════════════════════════════════════════
with tabs[5]:
    st.markdown("<div class='section-header'>BACKPROPAGATION & GRADIENT DESCENT</div>", unsafe_allow_html=True)

    if not st.session_state.trained:
        st.markdown("""<div style='padding:40px; text-align:center; color:#8b949e;
            background:#161b22; border:1px dashed #30363d; border-radius:8px;'>
            Click <b style='color:#58a6ff'>▶ TRAIN NETWORK</b> in the sidebar to run backpropagation.
        </div>""", unsafe_allow_html=True)
    else:
        history    = st.session_state.history
        W_snaps    = st.session_state.W_snaps
        grad_snaps = st.session_state.grad_snaps

        col1, col2 = st.columns([3, 2])

        with col1:
            fig = go.Figure()
            fig.update_layout(**base_layout(height=280,
                xaxis=dict(title="Epoch", gridcolor=GRID_COL, color=AXIS_COL),
                yaxis=dict(title="Loss", gridcolor=GRID_COL, color=AXIS_COL),
                showlegend=False))
            fig.add_trace(go.Scatter(y=history, mode="lines",
                line=dict(color=BLUE, width=2),
                fill="tozeroy", fillcolor="rgba(88,166,255,0.05)"))
            st.plotly_chart(fig, use_container_width=True)

            # Training log
            st.markdown("<div class='section-header' style='margin-top:8px;'>TRAINING LOG</div>", unsafe_allow_html=True)
            log_rows = []
            step = max(1, len(history) // 12)
            for i in range(0, len(history), step):
                log_rows.append(f"<span style='color:#6e7681'>ep {str(i).zfill(4)}</span>  "
                                 f"<span style='color:{ORANGE}'>loss={history[i]:.5f}</span>  "
                                 f"<span style='color:{GREEN}'>Δ={history[i]-history[min(i+step,len(history)-1)]:.5f}</span>")
            st.markdown(f"""<div style='background:#0d1117; border:1px solid #30363d; border-radius:4px;
                padding:10px 12px; font-size:0.75rem; height:130px; overflow-y:auto; line-height:1.8;
                font-family:monospace;'>{"<br>".join(log_rows)}</div>""", unsafe_allow_html=True)

        with col2:
            st.markdown("<div class='section-header'>GRADIENT FLOW</div>", unsafe_allow_html=True)
            if show_grads and grad_snaps:
                gs = grad_snaps[-1]
                for li, g in enumerate(gs):
                    avg_g = np.mean(np.abs(g))
                    bar_w = min(100, int(avg_g * 500))
                    col_g = RED if avg_g > 0.1 else (ORANGE if avg_g > 0.01 else GREEN)
                    st.markdown(f"""<div style='padding:6px 8px; background:#161b22;
                        border-radius:4px; margin-bottom:6px; font-size:0.75rem;'>
                        <span style='color:#8b949e;'>← Layer {li+1}</span>
                        <span style='float:right; color:{col_g};'>|∂L/∂w| = {avg_g:.4f}</span>
                        <div style='height:4px; background:#21262d; border-radius:2px; margin-top:5px;'>
                          <div style='height:100%; width:{bar_w}%; background:{col_g}; border-radius:2px;'></div>
                        </div>
                    </div>""", unsafe_allow_html=True)

            st.markdown("<div class='section-header' style='margin-top:12px;'>UPDATE RULE</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='formula-box'>w ← w − η · ∂L/∂w<br>η = {lr:.3f}</div>", unsafe_allow_html=True)

            if W_snaps:
                ws = W_snaps[-1]
                for ri in range(min(2, ws[0].shape[0])):
                    for ci in range(min(2, ws[0].shape[1])):
                        w_old = W_snaps[-2][0][ri, ci] if len(W_snaps) > 1 else ws[0][ri, ci]
                        w_new = ws[0][ri, ci]
                        st.markdown(f"""<div style='display:flex; justify-content:space-between;
                            padding:4px 8px; background:#161b22; border-radius:4px; margin-bottom:4px;
                            font-size:0.72rem; border-left:2px solid #30363d;'>
                            <span style='color:#8b949e;'>w[{ri}][{ci}]</span>
                            <span style='color:#f0883e;'>{w_old:.4f}</span>
                            <span style='color:#6e7681;'>→</span>
                            <span style='color:#3fb950;'>{w_new:.4f}</span>
                        </div>""", unsafe_allow_html=True)

        final_loss = history[-1] if history else 0
        pct_reduction = (1 - final_loss / history[0]) * 100 if history and history[0] > 0 else 0
        c1, c2, c3 = st.columns(3)
        c1.metric("Initial Loss", f"{history[0]:.4f}")
        c2.metric("Final Loss",   f"{final_loss:.4f}")
        c3.metric("Loss ↓",       f"{pct_reduction:.1f}%")

    st.markdown("""<div class='insight-box'>
    <b>Observe:</b> The chain rule propagates errors backward through layers. Layers near the output
    receive large gradients; deep layers may receive tiny (vanishing) gradients. Each epoch, weights
    move opposite to the gradient direction — descending the loss surface.
    </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 7 — COMPLEXITY / OVERFITTING
# ════════════════════════════════════════════
with tabs[6]:
    st.markdown("<div class='section-header'>MODEL COMPLEXITY — DEPTH, WIDTH & OVERFITTING</div>", unsafe_allow_html=True)

    mode_sel = st.radio("Scenario", ["Underfitting", "Good Fit", "Overfitting"], horizontal=True)

    np.random.seed(42)
    n_ep = 200
    ep_ax = np.arange(1, n_ep + 1)

    configs = {
        "Underfitting": dict(train_end=0.45, val_end=0.47, speed=2.0, noise=0.015,
                             train_acc=54, val_acc=51, status="UNDERFIT", col=ORANGE),
        "Good Fit":     dict(train_end=0.08, val_end=0.12, speed=5.0, noise=0.008,
                             train_acc=92, val_acc=88, status="GOOD FIT", col=GREEN),
        "Overfitting":  dict(train_end=0.01, val_end=0.55, speed=7.0, noise=0.006,
                             train_acc=99, val_acc=63, status="OVERFIT", col=RED),
    }
    cfg = configs[mode_sel]

    def make_curve(end, speed, noise, n=n_ep):
        decay = np.exp(-speed * np.arange(n) / n)
        return end + (1 - end) * decay + np.random.randn(n) * noise

    train_loss = make_curve(cfg["train_end"], cfg["speed"], cfg["noise"])
    if mode_sel == "Overfitting":
        val_loss = 0.12 + (ep_ax / n_ep) * 0.7 + np.random.randn(n_ep) * 0.02
    else:
        val_loss = make_curve(cfg["val_end"], cfg["speed"] * 0.9, cfg["noise"] * 1.5)

    c1, c2, c3 = st.columns(3)
    c1.metric("Train Accuracy", f"{cfg['train_acc']}%")
    c2.metric("Val Accuracy",   f"{cfg['val_acc']}%")
    c3.metric("Status",         cfg["status"])

    fig = go.Figure()
    fig.update_layout(**base_layout(height=320,
        xaxis=dict(title="Epoch", gridcolor=GRID_COL, color=AXIS_COL),
        yaxis=dict(title="Loss", gridcolor=GRID_COL, color=AXIS_COL, range=[0, max(val_loss.max(), train_loss.max()) * 1.1]),
        showlegend=True,
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1, font=dict(size=10))))

    fig.add_trace(go.Scatter(x=ep_ax, y=train_loss, name="Train Loss",
        line=dict(color=GREEN, width=2.5)))
    fig.add_trace(go.Scatter(x=ep_ax, y=val_loss, name="Val Loss",
        line=dict(color=BLUE, width=2.5)))

    if mode_sel == "Overfitting":
        gap_x = np.arange(1, n_ep + 1)
        fig.add_trace(go.Scatter(
            x=np.concatenate([gap_x, gap_x[::-1]]),
            y=np.concatenate([val_loss, train_loss[::-1]]),
            fill="toself", fillcolor="rgba(248,81,73,0.07)",
            line=dict(color="rgba(0,0,0,0)"), name="Overfit Gap", showlegend=True))

    st.plotly_chart(fig, use_container_width=True)

    # Architecture comparison table
    st.markdown("<div class='section-header' style='margin-top:4px;'>ARCHITECTURE COMPARISON</div>", unsafe_allow_html=True)
    comp_data = {
        "Scenario":    ["Underfitting", "Good Fit", "Overfitting"],
        "Layers":      [1, 2, 4],
        "Neurons/Lyr": [2, 4, 8],
        "Parameters":  ["~14", "~65", "~585"],
        "Train Loss":  ["High", "Low", "Very Low"],
        "Val Loss":    ["High", "Low", "High ↑"],
        "Fix":         ["Add layers/neurons", "✓ Keep", "Dropout / Regularize"],
    }
    col_colors = {
        "Underfitting": ORANGE, "Good Fit": GREEN, "Overfitting": RED
    }
    fig2 = go.Figure(data=[go.Table(
        header=dict(
            values=["<b>Scenario</b>", "<b>Layers</b>", "<b>Neurons</b>",
                    "<b>Params</b>", "<b>Train Loss</b>", "<b>Val Loss</b>", "<b>Fix</b>"],
            fill_color="#161b22", font=dict(color="#8b949e", family="JetBrains Mono", size=10),
            align="left", line_color="#30363d"),
        cells=dict(
            values=list(comp_data.values()),
            fill_color=["#161b22", "#0d1117", "#0d1117", "#0d1117",
                        ["rgba(240,136,62,0.2)","rgba(63,185,80,0.2)","rgba(248,81,73,0.2)"],
                        ["rgba(240,136,62,0.2)","rgba(63,185,80,0.2)","rgba(248,81,73,0.2)"],
                        "#0d1117"],
            font=dict(color="#e6edf3", family="JetBrains Mono", size=10),
            align="left", line_color="#21262d", height=28)
    )])
    fig2.update_layout(paper_bgcolor=PAPER_BG, margin=dict(l=0, r=0, t=10, b=0), height=140)
    st.plotly_chart(fig2, use_container_width=True)

    st.markdown("""<div class='insight-box'>
    <b>Observe:</b> Underfitting — model too simple, both losses stay high. Good fit — both losses
    decrease and converge. Overfitting — train loss keeps falling but val loss rises, showing the
    model has memorized training data. Solutions: dropout, L2 regularization, early stopping, more data.
    </div>""", unsafe_allow_html=True)