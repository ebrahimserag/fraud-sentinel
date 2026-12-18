"""Fraud Sentinel - credit-card fraud detection with an economics-driven threshold.

One screen: upload a CSV of transactions, the model marks the frauds, and the page shows the
measured performance and the money behind the decision threshold.

Run locally:  double-click run_local.bat   (Windows)  /  ./run_local.sh  (macOS, Linux)
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import confusion_matrix, precision_recall_curve

ART = Path(__file__).parent / "artifacts"
ACCENT, SOFT, INK, MUTED = "#A8622D", "#F3E4D6", "#241F1A", "#6F665B"
LINE, GRID, BG = "#E6DCCB", "rgba(36,31,26,.08)", "#F7F1E6"

st.set_page_config(page_title="Fraud Sentinel - card fraud detection", page_icon="◆",
                   layout="wide", initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');

/* ---- remove the default Streamlit chrome ---- */
#MainMenu, header[data-testid="stHeader"], footer, [data-testid="stToolbar"],
[data-testid="stDecoration"], [data-testid="stStatusWidget"], .stDeployButton,
[data-testid="stAppDeployButton"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }
.block-container { padding: 2.2rem 3rem 3rem; max-width: 1240px; }

html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp { background: #F7F1E6; }
h1, h2, h3, h4, h5 { font-family: 'Fraunces', Georgia, serif !important; color: #241F1A !important; letter-spacing: -.01em; }
p, li, span, label, div { color: #2E2823; }
a { color: #A8622D !important; }

.masthead { background:#FFFFFF; border:1px solid #E6DCCB; border-radius:18px; padding:26px 30px;
  margin:2px 0 18px; box-shadow:0 1px 2px rgba(36,31,26,.05), 0 12px 30px rgba(36,31,26,.05); }
.masthead .eyebrow { font-size:11px; letter-spacing:.16em; text-transform:uppercase; color:#8A8377; font-weight:600; }
.masthead h1 { margin:8px 0 8px; font-size:2.2rem; line-height:1.15; }
.masthead p { margin:0; color:#57524A; font-size:1rem; max-width:64ch; line-height:1.6; }
.chips { margin-top:16px; }
.chip { display:inline-block; padding:5px 12px; margin:0 8px 6px 0; border-radius:999px; font-size:12px;
  font-weight:600; background:#F0E8DA; color:#6F665B; border:1px solid #E6DCCB; }
.chip.acc { background:#F3E4D6; color:#A8622D; border-color:#EBD8C4; }

.kpi-grid { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:14px; }
.kpi { background:#FFFFFF; border:1px solid #E6DCCB; border-radius:14px; padding:16px 18px;
  box-shadow:0 1px 2px rgba(36,31,26,.05); min-width:0; }
.kpi-label { color:#8A8377; font-size:11px; letter-spacing:.1em; text-transform:uppercase; font-weight:600;
  white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.kpi-value { color:#241F1A; font-family:'Fraunces',Georgia,serif; font-weight:700; font-size:1.85rem; line-height:1.3; }
.kpi-value.acc { color:#A8622D; }

.card { background:#FFFFFF; border:1px solid #E6DCCB; border-radius:16px; padding:20px 22px;
  box-shadow:0 1px 2px rgba(36,31,26,.05); }
.card h3 { margin:0 0 6px; font-size:1.05rem; }
.card p, .card li { color:#57524A; font-size:.9rem; line-height:1.65; margin:5px 0; }
.card b { color:#241F1A; }

.stButton > button, .stDownloadButton > button { border-radius:9px; border:1px solid #D8CDBA; background:#FFFFFF;
  color:#241F1A; font-weight:600; }
.stButton > button:hover, .stDownloadButton > button:hover { border-color:#A8622D; color:#A8622D; }
[data-testid="stFileUploader"] section { background:#FFFFFF; border:1.5px dashed #D8CDBA; border-radius:12px; padding:18px; }
[data-testid="stFileUploader"] section:hover { border-color:#A8622D; }
div[data-testid="stDataFrame"] { border:1px solid #E6DCCB; border-radius:12px; }
[data-testid="stVerticalBlockBorderWrapper"] { background:#FFFFFF; border:1px solid #E6DCCB !important;
  border-radius:16px; padding:18px 20px !important; box-shadow:0 1px 2px rgba(36,31,26,.05); }
[data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlockBorderWrapper"] { box-shadow:none; }
.stNumberInput input { border-radius:8px !important; border-color:#D8CDBA !important; background:#FFFFFF !important;
  color:#241F1A !important; font-weight:600; }
.stNumberInput button { background:#FFFFFF !important; border-color:#D8CDBA !important; color:#6F665B !important; }
.stNumberInput label { color:#6F665B !important; font-size:12px !important; font-weight:600; }
[data-testid="stCaptionContainer"], .stCaption { color:#6F665B !important; font-size:.82rem !important; }

.qwrap { max-height:308px; overflow:auto; border:1px solid #E6DCCB; border-radius:12px; background:#FFFFFF; }
table.qtable { width:100%; border-collapse:collapse; font-size:.86rem; }
table.qtable th { position:sticky; top:0; background:#F3EDE1; color:#6F665B; text-align:left; font-weight:600;
  font-size:11px; letter-spacing:.08em; text-transform:uppercase; padding:9px 12px; border-bottom:1px solid #E6DCCB; }
table.qtable td { padding:8px 12px; border-bottom:1px solid #F1EAE0; color:#2E2823; }
table.qtable tr:last-child td { border-bottom:none; }
table.qtable td.num { font-variant-numeric:tabular-nums; }
.tag { font-size:11px; font-weight:600; padding:2px 9px; border-radius:999px; white-space:nowrap; }
.tag.review { background:#F3E4D6; color:#A8622D; }
.tag.approve { background:#E8EFE6; color:#3F6B4A; }

.band { display:flex; align-items:baseline; justify-content:space-between; gap:16px; margin-top:14px;
  background:#F3E4D6; border:1px solid #EBD8C4; border-radius:14px; padding:14px 20px; }
.band-label { font-size:11px; letter-spacing:.1em; text-transform:uppercase; color:#8A5A32; font-weight:600; }
.band-value { font-family:'Fraunces',Georgia,serif; font-weight:700; font-size:1.7rem; color:#A8622D; }
hr { border-color:#E6DCCB; }
.cardhead { font-size:1.15rem !important; margin:0 0 6px !important; }
.hint { color:#8A8377; font-size:.82rem; margin-top:10px; }
.sec { font-family:'Fraunces',Georgia,serif; font-size:1.35rem; color:#241F1A; margin:26px 0 10px; }
@media (max-width:820px) {
  .block-container { padding:1.1rem 1rem 2rem; }
  .masthead { padding:18px; border-radius:14px; } .masthead h1 { font-size:1.6rem; } .masthead p { font-size:.93rem; }
  .kpi-value { font-size:1.45rem; } .kpi { padding:12px 13px; }
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ data
@st.cache_resource
def load_model():
    return joblib.load(ART / "model.joblib")

@st.cache_data
def load_json(name):
    import json
    return json.load(open(ART / name))

@st.cache_data
def load_scores():
    d = np.load(ART / "test_scores.npz")
    return d["proba"], d["y"].astype(int), d["amount"]

@st.cache_data
def load_sample():
    return pd.read_csv(ART / "sample_transactions.csv")

meta, metrics = load_json("model_meta.json"), load_json("metrics.json")
model, sample = load_model(), load_sample()
proba, y_test, amount_test = load_scores()

FEATS = meta["features"]
SCALED, CENTER, SCALE = meta["scaled_cols"], np.array(meta["scaler_center"]), np.array(meta["scaler_scale"])
THR, FN_COST, FP_COST = float(meta["threshold"]), float(meta["fn_cost"]), float(meta["fp_cost"])
T, D = metrics["test"], metrics["dataset"]


def score_frame(df: pd.DataFrame) -> np.ndarray:
    """Same column order and same scaling the model was trained with."""
    X = df[FEATS].astype(np.float64).copy()
    for j, c in enumerate(SCALED):
        X[c] = (X[c] - CENTER[j]) / SCALE[j]
    return model.predict_proba(X.values.astype(np.float32))[:, 1]


def kpis(items, accent_index=None):
    out = ""
    for i, (label, value) in enumerate(items):
        cls = "kpi-value acc" if i == accent_index else "kpi-value"
        out += f'<div class="kpi"><div class="kpi-label">{label}</div><div class="{cls}">{value}</div></div>'
    st.markdown(f'<div class="kpi-grid">{out}</div>', unsafe_allow_html=True)


def queue_table(q):
    """Plain HTML table so the queue matches the page instead of Streamlit's grid chrome."""
    head = ("<tr><th>Fraud probability</th><th>Amount</th><th>Decision</th>"
            "<th>True class</th></tr>")
    rows = ""
    for _, r in q.iterrows():
        tag = "review" if r["decision"] == "review" else "approve"
        tc = "&mdash;" if pd.isna(r.get("true_class")) else str(int(r["true_class"]))
        rows += (f'<tr><td class="num">{r["fraud_probability"]:.3f}</td>'
                 f'<td class="num">${r["amount_usd"]:,.2f}</td>'
                 f'<td><span class="tag {tag}">{tag}</span></td>'
                 f'<td class="num">{tc}</td></tr>')
    st.markdown(f'<div class="qwrap"><table class="qtable"><thead>{head}</thead>'
                f'<tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)


def chart(fig, height=330, title=""):
    fig.update_layout(template="simple_white", height=height, title=title,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#57524A", family="Inter", size=12),
                      title_font=dict(color="#241F1A", family="Fraunces, Georgia, serif", size=16),
                      margin=dict(l=10, r=10, t=48, b=10), legend=dict(bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#FFFFFF", font_color="#241F1A", bordercolor="#E6DCCB"))
    fig.update_xaxes(gridcolor=GRID, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=LINE)
    return fig


def econ(thr, fn_cost=FN_COST, fp_cost=FP_COST):
    pred = proba >= thr
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    missed = float(amount_test[(y_test == 1) & (~pred)].sum())
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp), missed=missed,
                review=float(fp * fp_cost), cost=missed + fp * fp_cost)


# ------------------------------------------------------------------ header
st.markdown(f"""
<div class="masthead">
  <div class="eyebrow">Machine Learning · course project</div>
  <h1>Fraud Sentinel</h1>
  <p>Upload a file of card transactions and the model marks the ones that look like fraud.
     The cut-off is chosen by expected money, not by accuracy.</p>
  <div class="chips">
    <span class="chip acc">{meta['model_name'].upper()} model</span>
    <span class="chip">PR-AUC {T['pr_auc']:.3f}</span>
    <span class="chip">threshold {THR:.2f}</span>
    <span class="chip">{D['rows']:,} transactions</span>
    <span class="chip">{D['frauds']} frauds</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ row 1: upload + numbers
left, right = st.columns([1.15, 1], gap="medium")
with left:
    with st.container(border=True):
        st.markdown('<h3 class="cardhead">Upload &amp; detect</h3>', unsafe_allow_html=True)
        st.markdown('<p style="color:#6F665B;font-size:.86rem;margin:0 0 10px">CSV with '
                    '<b>Time</b>, <b>V1…V28</b> and <b>Amount</b>. Every row is scored; the flagged ones go to review.</p>',
                    unsafe_allow_html=True)
        up = st.file_uploader("Transactions CSV", type=["csv"], label_visibility="collapsed")
        st.download_button("Download a sample file", sample.to_csv(index=False).encode("utf-8"),
                           "sample_transactions.csv", "text/csv")
        df_up, p_up, source = None, None, "held-out test set"
        if up is not None:
            try:
                cand = pd.read_csv(up)
                missing = [c for c in FEATS if c not in cand.columns]
                if missing:
                    st.error(f"The file is missing these columns: {', '.join(missing)}")
                else:
                    df_up, p_up, source = cand, score_frame(cand), up.name
            except Exception as exc:
                st.error(f"Could not read the CSV: {exc}")
        if df_up is None:
            st.markdown('<p class="hint">No file yet. The queue on the right shows 12 example rows '
                        'from the test set.</p>', unsafe_allow_html=True)
        else:
            st.markdown(f'<p class="hint">Scored <b>{len(df_up):,} rows</b> from <b>{source}</b> &mdash; '
                        f'<b>{int((p_up >= THR).sum())}</b> flagged for review.</p>', unsafe_allow_html=True)

if df_up is not None:
    flagged = int((p_up >= THR).sum())
    caught = int(((p_up >= THR) & (df_up["Class"] == 1)).sum()) if "Class" in df_up else None
    numbers = [("Rows scored", f"{len(df_up):,}"), ("Flagged for review", f"{flagged:,}"),
               ("Frauds caught", f"{caught}/{int((df_up['Class'] == 1).sum())}" if caught is not None else "—"),
               ("Review cost", f"${flagged*FP_COST:,.0f}")]
else:
    numbers = [("Rows scored", f"{T['n_test']:,}"), ("Flagged for review", f"{T['fp'] + T['tp']:,}"),
               ("Frauds caught", f"{T['fraud_caught']}/{T['n_fraud_test']}"),
               ("Review cost", f"${T['review_cost']:,.0f}")]
with right:
    kpis(numbers, accent_index=1)
    st.caption(f"Numbers from the {source}." if df_up is None else "Numbers from the file you uploaded.")

# ------------------------------------------------------------------ row 2: chart + queue
st.markdown('<div style="height:14px"></div>', unsafe_allow_html=True)
c1, c2 = st.columns([1.05, 1], gap="medium")
with c1:
    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig = go.Figure()
    fig.add_scatter(x=rec, y=prec, mode="lines", line=dict(color=ACCENT, width=3), name="Model")
    fig.add_scatter(x=[0, 1], y=[y_test.mean(), y_test.mean()], mode="lines",
                    line=dict(color="#A8A093", dash="dash"), name=f"Random ({y_test.mean():.4f})")
    e0 = econ(THR)
    fig.add_scatter(x=[e0["tp"] / max(e0["tp"] + e0["fn"], 1)], y=[e0["tp"] / max(e0["tp"] + e0["fp"], 1)],
                    mode="markers", marker=dict(size=13, color=ACCENT, symbol="diamond",
                                                line=dict(color="#FFFFFF", width=2)),
                    name=f"Shipped threshold ({THR:.2f})")
    fig.update_layout(xaxis_title="Recall — share of frauds caught",
                      yaxis_title="Precision — share of flags that are fraud")
    st.plotly_chart(chart(fig, 360, "Frauds caught as the threshold moves"), width="stretch",
                    config={"displayModeBar": False})

with c2:
    with st.container(border=True):
        st.markdown('<h3 class="cardhead">Review queue</h3>', unsafe_allow_html=True)
        st.markdown('<p style="color:#6F665B;font-size:.86rem;margin:0 0 6px">Highest risk first, '
                    'with the amount at stake.</p>', unsafe_allow_html=True)
        if df_up is not None:
            q = df_up.copy()
            q["fraud_probability"] = np.round(p_up, 4)
            q["decision"] = np.where(p_up >= THR, "review", "approve")
            q["amount_usd"] = q["Amount"]
            q["true_class"] = q["Class"] if "Class" in q else np.nan
            queue_table(q.sort_values("fraud_probability", ascending=False).head(12))
            st.download_button("Download all results as CSV", q.to_csv(index=False).encode("utf-8"),
                               "fraud_detection_results.csv", "text/csv")
        else:
            q = sample.copy()
            q["fraud_probability"] = np.round(score_frame(q), 4)
            q["decision"] = np.where(q["fraud_probability"] >= THR, "review", "approve")
            q["amount_usd"] = q["Amount"]
            q["true_class"] = q["Class"] if "Class" in q else np.nan
            queue_table(q.sort_values("fraud_probability", ascending=False).head(12))
            st.caption("Example rows from the test set. Upload a file to replace them.")

# ------------------------------------------------------------------ the money
st.markdown('<div class="sec">Why this threshold: the money</div>', unsafe_allow_html=True)
st.caption("A missed fraud costs its amount; a false alarm costs one manual review. Move the two costs and "
           "the optimum moves with them. The curve is computed on the held-out test probabilities.")
m1, m2 = st.columns(2)
fn_cost = m1.number_input("Cost of a missed fraud ($)", 1.0, 5000.0, float(round(FN_COST, 2)), 10.0)
fp_cost = m2.number_input("Cost of a manual review ($)", 0.1, 500.0, FP_COST, 0.5)

grid = np.linspace(0.01, 0.99, 197)
costs = np.array([econ(t, fn_cost, fp_cost)["cost"] for t in grid])
best_thr = float(grid[int(np.argmin(costs))])
eb = econ(best_thr, fn_cost, fp_cost)
do_nothing = float(amount_test[y_test == 1].sum())

fig = go.Figure()
fig.add_scatter(x=grid, y=costs, mode="lines", line=dict(color=INK, width=2.5), name="Total cost")
fig.add_scatter(x=[best_thr], y=[costs.min()], mode="markers",
                marker=dict(size=15, color=ACCENT, symbol="star", line=dict(color="#FFFFFF", width=1)),
                name=f"Optimal ({best_thr:.2f})")
fig.add_hline(y=do_nothing, line=dict(color="#9A3412", dash="dash"),
              annotation_text=f"Do nothing: ${do_nothing:,.0f}", annotation_font_color="#9A3412")
fig.update_layout(xaxis_title="Decision threshold", yaxis_title="Total cost on the test set ($)")
st.plotly_chart(chart(fig, 340), width="stretch", config={"displayModeBar": False})

kpis([("Optimal threshold", f"{best_thr:.3f}"), ("Frauds caught", f"{eb['tp']}/{T['n_fraud_test']}"),
      ("False alarms", f"{eb['fp']:,}"), ("Total cost", f"${eb['cost']:,.0f}")])
st.markdown('<div class="band"><span class="band-label">Saved per 100,000 transactions</span>'
            f'<span class="band-value">${(do_nothing-eb["cost"])/T["n_test"]*100000:,.0f}</span></div>',
            unsafe_allow_html=True)

st.markdown(f"""
<div class="card" style="margin-top:14px">
<h3>What this means for the three parties</h3>
<p><b>Bank</b> — carries the fraud loss and pays for the reviews. At the shipped threshold {THR:.2f} the total
cost on the test window is ${T['cost']:,.0f} instead of ${T['cost_do_nothing']:,.0f} lost by doing nothing:
<b>${T['savings']:,.0f} saved</b>, or ${T['per_100k_savings']:,.0f} per 100,000 transactions.</p>
<p><b>Cardholder</b> — every false alarm is a declined payment, which is why a review is priced at ${FP_COST:,.2f}
rather than treated as free.</p>
<p><b>Regulator</b> — the decision is documented: this threshold, on this data, with these measured error rates
(PR-AUC {T['pr_auc']:.3f}, recall {T['recall']:.3f}, precision {T['precision']:.3f}).</p>
</div>""", unsafe_allow_html=True)

st.caption("Fraud Sentinel · Machine Learning course project · Kaggle Credit Card Fraud Detection (mlg-ulb) · "
           "model artifact in `artifacts/` · the same app runs locally and hosted.")
