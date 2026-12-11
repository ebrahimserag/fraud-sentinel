"""Fraud Sentinel - credit-card fraud detection with an economics-driven threshold.

Local:   double-click run_local.bat (Windows) or ./run_local.sh
Hosted:  https://<app>.streamlit.app
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_curve, roc_curve)

ART = Path(__file__).parent / "artifacts"
CYAN, VIOLET, ROSE, AMBER, MINT = "#22d3ee", "#a78bfa", "#fb7185", "#fbbf24", "#34d399"

st.set_page_config(page_title="Fraud Sentinel | ML Course Project",
                   page_icon="🛡️", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------- styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif; }
.stApp { background: radial-gradient(1100px 620px at 12% -8%, #16224a 0%, #0a1020 48%, #06080f 100%); }
section[data-testid="stSidebar"] { background: #080d19; border-right: 1px solid rgba(148,163,184,.14); }
section[data-testid="stSidebar"] * { color: #c7d2e4; }
h1, h2, h3, h4 { color: #eef4ff !important; letter-spacing: -0.02em; }
p, li, span, label, div { color: #c3cee0; }
div[data-testid="stMetric"] {
  background: linear-gradient(160deg, rgba(24,33,58,.92), rgba(13,19,34,.92));
  border: 1px solid rgba(148,163,184,.16); border-radius: 16px;
  padding: 16px 18px; box-shadow: 0 10px 30px rgba(2,6,23,.45);
}
div[data-testid="stMetric"] label { color: #8fa2bd !important; font-size: .78rem; letter-spacing: .09em; text-transform: uppercase; }
div[data-testid="stMetricValue"] { color: #f2f7ff !important; font-weight: 700; font-size: 1.45rem !important; white-space: nowrap; }
div[data-testid="stMetricValue"] > div { font-size: 1.45rem !important; }
.hero {
  background: linear-gradient(120deg, rgba(34,211,238,.12), rgba(167,139,250,.12) 55%, rgba(251,113,133,.10));
  border: 1px solid rgba(148,163,184,.18); border-radius: 22px; padding: 26px 30px; margin-bottom: 18px;
}
.hero h1 { margin: 0; font-size: 2.15rem; font-weight: 800; background: linear-gradient(90deg,#e6f7ff,#22d3ee 45%,#a78bfa);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { margin: 8px 0 0; color: #9fb0c9; font-size: .98rem; }
.pill { display:inline-block; padding: 4px 12px; margin: 10px 8px 0 0; border-radius: 999px;
  font-size: .74rem; letter-spacing: .07em; text-transform: uppercase; font-weight: 600;
  border: 1px solid rgba(34,211,238,.35); color: #67e8f9; background: rgba(34,211,238,.08); }
.pill.v { border-color: rgba(167,139,250,.35); color: #c4b5fd; background: rgba(167,139,250,.08); }
.pill.r { border-color: rgba(251,113,133,.35); color: #fda4af; background: rgba(251,113,133,.08); }
.card { background: rgba(15,23,43,.78); border: 1px solid rgba(148,163,184,.15); border-radius: 16px;
  padding: 18px 20px; margin-bottom: 14px; }
.card h4 { margin: 0 0 8px; font-size: .95rem; color: #dbeafe !important; }
.card p, .card li { color: #9fb0c9; font-size: .88rem; line-height: 1.55; margin: 4px 0; }
.decision { border-radius: 16px; padding: 20px 22px; font-weight: 700; font-size: 1.15rem; }
.decision.block { background: rgba(251,113,133,.12); border: 1px solid rgba(251,113,133,.45); color: #fecdd3; }
.decision.ok { background: rgba(52,211,153,.10); border: 1px solid rgba(52,211,153,.4); color: #a7f3d0; }
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid rgba(148,163,184,.15); }
.stTabs [data-baseweb="tab"] { background: transparent; border-radius: 10px 10px 0 0; padding: 10px 16px;
  color: #8fa2bd; font-weight: 600; }
.stTabs [aria-selected="true"] { background: rgba(34,211,238,.10); color: #67e8f9 !important; }
.stButton > button { border-radius: 10px; border: 1px solid rgba(34,211,238,.45);
  background: linear-gradient(120deg, rgba(34,211,238,.18), rgba(167,139,250,.18)); color: #e6f7ff; font-weight: 600; }
.stButton > button:hover { border-color: #22d3ee; color: #ffffff; }
div[data-testid="stDataFrame"] { border: 1px solid rgba(148,163,184,.16); border-radius: 12px; }
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 14px; margin: 6px 0 10px; }
.kpi { background: linear-gradient(160deg, rgba(24,33,58,.92), rgba(13,19,34,.92));
  border: 1px solid rgba(148,163,184,.16); border-radius: 16px; padding: 14px 16px;
  box-shadow: 0 10px 30px rgba(2,6,23,.45); min-width: 0; }
.kpi-label { color: #8fa2bd; font-size: .72rem; letter-spacing: .09em; text-transform: uppercase;
  font-weight: 600; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.kpi-value { color: #f2f7ff; font-weight: 700; font-size: 1.6rem; line-height: 1.3; white-space: nowrap; }
@media (max-width: 1100px) { .kpi-grid { grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); } .kpi-value { font-size: 1.4rem; } }
@media (max-width: 640px) {
  .hero { padding: 18px 18px; border-radius: 18px; }
  .hero h1 { font-size: 1.6rem; }
  .hero p { font-size: .9rem; }
  .pill { font-size: .66rem; padding: 3px 9px; margin: 8px 6px 0 0; }
  .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
  .kpi { padding: 12px 12px; }
  .kpi-label { font-size: .64rem; letter-spacing: .05em; }
  .kpi-value { font-size: 1.25rem; }
  .card { padding: 14px 15px; }
}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------- data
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

meta = load_json("model_meta.json")
metrics = load_json("metrics.json")
model = load_model()
proba, y_test, amount_test = load_scores()
sample = load_sample()

FEATS = meta["features"]
SCALED = meta["scaled_cols"]
CENTER = np.array(meta["scaler_center"], dtype=np.float64)
SCALE = np.array(meta["scaler_scale"], dtype=np.float64)
THR0 = float(meta["threshold"])
FN0, FP0 = float(meta["fn_cost"]), float(meta["fp_cost"])
T = metrics["test"]

def score_frame(df: pd.DataFrame) -> np.ndarray:
    X = df[FEATS].astype(np.float64).copy()
    for j, c in enumerate(SCALED):
        X[c] = (X[c] - CENTER[j]) / SCALE[j]
    return model.predict_proba(X.values.astype(np.float32))[:, 1]

def economics(y, proba_, amount, thr, fn_cost, fp_cost):
    pred = proba_ >= thr
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    missed = float(amount[(y == 1) & (~pred)].sum())
    review = float(fp * fp_cost)
    caught = float(amount[(y == 1) & pred].sum())
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                missed_amount=missed, review_cost=review,
                cost=missed + review, caught_amount=caught,
                recall=float(tp / max(tp + fn, 1)),
                precision=float(tp / max(tp + fp, 1)),
                flagged=int(pred.sum()))

def kpi_row(items):
    """Responsive KPI cards: a grid that reflows to 2 columns on a phone, so values never truncate."""
    cards = "".join(f'<div class="kpi"><div class="kpi-label">{lab}</div>'
                    f'<div class="kpi-value">{val}</div></div>' for lab, val in items)
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)

def dark_fig(fig, height=340, title=""):
    fig.update_layout(template="plotly_dark", height=height, title=title,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#a9b8cf", family="Inter"),
                      margin=dict(l=10, r=10, t=42, b=10),
                      legend=dict(bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="#111a2e", font_color="#e6edf7"))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.12)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.12)", zerolinecolor="rgba(148,163,184,.12)")
    return fig

# ----------------------------------------------------------------- header
st.markdown(f"""
<div class="hero">
  <h1>🛡️ Fraud Sentinel</h1>
  <p>Credit-card fraud detection where the decision threshold is chosen by <b>expected money</b>, not by accuracy.</p>
  <span class="pill">Machine Learning course project</span>
  <span class="pill v">{meta['model_name'].upper()} model</span>
  <span class="pill v">PR-AUC {T['pr_auc']:.3f}</span>
  <span class="pill r">threshold {THR0:.2f}</span>
</div>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio("Go to", ["Overview", "Data analysis", "Score a transaction",
                              "Model performance", "Threshold economics"], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("#### Decision policy")
    st.caption(f"Chosen on the validation split: **{THR0:.3f}**")
    st.caption(f"Cost of a missed fraud (average fraud amount): **${FN0:,.2f}**")
    st.caption(f"Cost of a manual review (false alarm): **${FP0:,.2f}**")
    st.markdown("---")
    st.markdown("#### Dataset")
    st.caption("Kaggle · Credit Card Fraud Detection (mlg-ulb)")
    st.caption(f"{metrics['dataset']['rows']:,} transactions · {metrics['dataset']['frauds']} frauds "
               f"({metrics['dataset']['fraud_rate_pct']}%)")
    st.markdown("---")
    st.caption("Stakeholders: bank · cardholder · regulator")

# ----------------------------------------------------------------- overview
if page == "Overview":
    kpi_row([("PR-AUC (test)", f"{T['pr_auc']:.3f}"),
             ("Fraud caught", f"{T['recall']*100:.1f}%"),
             ("False alarms", f"{T['fp']:,}"),
             ("Saved / 100k", f"${T['per_100k_savings']:,.0f}")])
    st.caption(f"{metrics['dataset']['rows']:,} transactions · {metrics['dataset']['frauds']} frauds "
               f"({metrics['dataset']['fraud_rate_pct']}% of traffic) · test split {T['n_test']:,} transactions")

    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("#### The business problem")
        st.markdown("""
<div class="card">
<p>A fraud model is not judged by accuracy. With 0.17% frauds, a model that approves everything is
99.83% accurate and loses every stolen dollar. The bank actually faces two costs:</p>
<ul>
<li><b>False negative</b> - a fraud that goes through. Cost = the transaction amount, charged back plus investigation.</li>
<li><b>False positive</b> - a genuine transaction sent to manual review. Cost = analyst time plus customer friction.</li>
</ul>
<p>So the model outputs a probability, and a <b>threshold</b> turns that probability into a decision.
The threshold here is the one that minimises expected cost on held-out validation data.</p>
</div>""", unsafe_allow_html=True)

        st.markdown("#### Stakeholders")
        st.markdown("""
<div class="card">
<h4>🏦 The bank</h4>
<p>Carries the fraud loss and the review team's salary. Wants recall high and the review queue short.</p>
<h4>💳 The cardholder</h4>
<p>Wants their stolen money back and wants to stop being blocked at the till. False alarms hit them as declined payments.</p>
<h4>⚖️ The regulator</h4>
<p>Requires the decision to be explainable, documented and auditable - why this threshold, on what data,
with what measured error rates. The cost model below is that documentation.</p>
</div>""", unsafe_allow_html=True)

    with right:
        st.markdown("#### Pipeline")
        st.markdown("""
<div class="card">
<p><b>1. Data</b> - 284,807 transactions, 30 features: 28 PCA components (V1-V28, anonymised by the bank),
seconds elapsed and the amount.</p>
<p><b>2. Analysis</b> - class balance, amount distribution per class, fraud rate by hour of day,
correlation of each component with the target.</p>
<p><b>3. Preprocessing</b> - stratified 60/20/20 split; robust scaling of <i>Time</i> and <i>Amount</i>
(the PCA components are already centred); class imbalance handled by class weighting rather than by
synthetic oversampling, so nothing artificial enters the training set.</p>
<p><b>4. Models</b> - logistic regression baseline vs gradient-boosted trees, compared on validation PR-AUC.
The winner is the one shipped here.</p>
<p><b>5. Decision</b> - the threshold is the argmin of expected cost on validation, then everything is
measured once on the untouched test split.</p>
</div>""", unsafe_allow_html=True)

        st.markdown("#### What the numbers mean")
        st.markdown(f"""
<div class="card">
<p>On the held-out test split ({T['n_test']:,} transactions, {T['n_fraud_test']} of them fraud):</p>
<ul>
<li>{T['fraud_caught']} of {T['n_fraud_test']} frauds blocked, {T['fn']} missed</li>
<li>{T['fp']} genuine transactions sent to review ({T['fp']/T['n_test']*100:.2f}% of traffic)</li>
<li>Fraud loss avoided: <b>${T['cost_do_nothing']-T['cost']:,.0f}</b> against a do-nothing baseline of ${T['cost_do_nothing']:,.0f}</li>
<li>Total operating cost: <b>${T['cost']:,.0f}</b> = ${T['missed_amount']:,.0f} missed + ${T['review_cost']:,.0f} reviews</li>
</ul>
</div>""", unsafe_allow_html=True)

    st.markdown("#### Fraud rate by hour of day")
    h = pd.DataFrame(metrics["hour"])
    fig = go.Figure()
    fig.add_bar(x=h["Hour"], y=h["count"], name="Transactions", marker_color="rgba(34,211,238,.28)")
    fig.add_scatter(x=h["Hour"], y=h["fraud_rate"] * 10000, name="Fraud rate (per 10k)", yaxis="y2",
                    line=dict(color=ROSE, width=3), mode="lines+markers")
    fig.update_layout(yaxis=dict(title="Transactions"), yaxis2=dict(title="Fraud per 10k", overlaying="y",
                      side="right", showgrid=False), xaxis=dict(title="Hour of day", dtick=2))
    st.plotly_chart(dark_fig(fig, 330), width="stretch")

# ----------------------------------------------------------------- scoring
elif page == "Score a transaction":
    st.markdown("#### Score a real held-out transaction")
    st.caption("Every row below is a real transaction from the test split, never seen in training. "
               "The true label is revealed only after the model decides.")

    left, right = st.columns([1, 1.4])
    with left:
        mode = st.radio("Pick a transaction", ["Random fraud", "Random legitimate", "Choose by index"])
        if mode == "Choose by index":
            idx = st.selectbox("Row", list(sample.index[:80]),
                               format_func=lambda i: f"row {i} · amount ${sample.loc[i,'Amount']:,.2f}")
        else:
            pool = sample[sample["Class"] == (1 if mode == "Random fraud" else 0)].index
            idx = int(np.random.choice(pool))
        row = sample.loc[[idx]]
        amount = float(row["Amount"].iloc[0])
        st.markdown(f"""
<div class="card">
<h4>Transaction #{idx}</h4>
<p>Amount <b>${amount:,.2f}</b> · second {int(row['Time'].iloc[0])} of the two-day window</p>
<p>28 anonymised PCA components · the model never sees the true label</p>
</div>""", unsafe_allow_html=True)
        go_btn = st.button("Score this transaction", width="stretch")

    with right:
        if go_btn:
            p = float(score_frame(row)[0])
            flagged = p >= THR0
            true_label = int(row["Class"].iloc[0])
            st.session_state["last_score"] = dict(p=p, flagged=flagged, amount=amount, true=true_label, idx=idx)
        s = st.session_state.get("last_score")
        if s:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=s["p"] * 100,
                number=dict(suffix="%", font=dict(size=40, color="#e6f7ff")),
                title=dict(text="Fraud probability", font=dict(size=15, color="#9fb0c9")),
                gauge=dict(axis=dict(range=[0, 100], tickcolor="#64748b"),
                           bar=dict(color=ROSE if s["flagged"] else MINT),
                           bgcolor="rgba(148,163,184,.08)",
                           threshold=dict(line=dict(color=AMBER, width=4), thickness=0.85, value=THR0 * 100))))
            st.plotly_chart(dark_fig(fig, 260), width="stretch")
            if s["flagged"]:
                st.markdown(f'<div class="decision block">🚫 FLAGGED - held for manual review '
                            f'(probability {s["p"]:.1%} ≥ threshold {THR0:.1%})</div>', unsafe_allow_html=True)
                st.caption(f"Review cost ${FP0:,.2f}. If it really was fraud, ${s['amount']:,.2f} of loss was prevented.")
            else:
                st.markdown(f'<div class="decision ok">✅ APPROVED - released to the customer '
                            f'(probability {s["p"]:.1%} &lt; threshold {THR0:.1%})</div>', unsafe_allow_html=True)
                st.caption(f"If it was fraud, the bank absorbs ${s['amount']:,.2f}.")
            truth = "fraud" if s["true"] == 1 else "legitimate"
            hit = (s["true"] == 1) == s["flagged"]
            st.markdown(f"**Ground truth: this transaction was {truth}.** "
                        f"{'✅ Correct decision.' if hit else '❌ Wrong decision - this is what the cost model prices.'}")

    st.markdown("---")
    st.markdown("#### Batch view - the review queue")
    st.caption("Score 600 random held-out transactions the way the bank would run them overnight.")
    if st.button("Run the batch"):
        rng = np.random.default_rng()
        pick = rng.choice(len(sample), size=min(600, len(sample)), replace=False)
        batch = sample.iloc[pick]
        pb = score_frame(batch)
        amt = batch["Amount"].values
        yb = batch["Class"].values.astype(int)
        thr = THR0
        e = economics(yb, pb, amt, thr, FN0, FP0)
        kpi_row([("Flagged for review", f"{e['flagged']}"),
                 ("Frauds caught", f"{e['tp']}"),
                 ("Frauds missed", f"{e['fn']}"),
                 ("Loss prevented", f"${e['caught_amount']:,.0f}"),
                 ("Review cost", f"${e['review_cost']:,.0f}")])
        q = batch.copy()
        q["fraud_probability"] = pb
        q["decision"] = np.where(pb >= thr, "review", "approve")
        q["true_label"] = np.where(yb == 1, "fraud", "legit")
        st.dataframe(q[q["decision"] == "review"].sort_values("fraud_probability", ascending=False)
                     [["fraud_probability", "Amount", "true_label"]]
                     .rename(columns={"Amount": "amount_usd"}).head(25),
                     width="stretch", height=320)

# ----------------------------------------------------------------- data analysis
elif page == "Data analysis":
    st.markdown("#### What the data looks like, and what preprocessing did to it")
    D = metrics["dataset"]

    c1, c2 = st.columns([1.15, 1])
    with c1:
        fig = go.Figure()
        fig.add_bar(x=["Legitimate", "Fraud"], y=[D["legit"], D["frauds"]],
                    marker_color=[CYAN, ROSE], text=[f"{D['legit']:,}", f"{D['frauds']:,}"],
                    textposition="outside")
        fig.update_layout(yaxis=dict(type="log", title="transactions (log scale)"),
                          title="Class imbalance — the whole problem in one chart")
        st.plotly_chart(dark_fig(fig, 320), width="stretch")
        st.caption(f"{D['legit']:,} legitimate vs {D['frauds']} fraud = **{D['fraud_rate_pct']}% fraud**. "
                   "A model that approves everything is 99.83% accurate and worthless.")
    with c2:
        fig = go.Figure(go.Pie(labels=["Legitimate", "Fraud"], values=[D["legit"], D["frauds"]],
                               hole=.62, marker=dict(colors=[CYAN, ROSE]),
                               textinfo="label+percent", textfont=dict(color="#e6f7ff")))
        fig.update_layout(title="Share of the dataset", showlegend=False)
        st.plotly_chart(dark_fig(fig, 320), width="stretch")
        st.caption("The imbalance ratio is about 1 fraud per 578 transactions.")

    st.markdown("#### Amount: fraud versus normal")
    H = metrics.get("hist_amount")
    if H:
        fig = go.Figure()
        fig.add_bar(x=H["legit"]["centers"], y=H["legit"]["counts"], name="Legitimate", marker_color=CYAN, opacity=.75)
        fig.add_bar(x=H["fraud"]["centers"], y=H["fraud"]["counts"], name="Fraud", marker_color=ROSE, opacity=.9)
        fig.update_layout(barmode="overlay", xaxis_title="log(1 + amount in USD)", yaxis_title="transactions",
                          title="Amount distribution by class (log scale on the amount)")
        st.plotly_chart(dark_fig(fig, 340), width="stretch")
        A = metrics["amounts"]
        st.caption(f"Mean amount: legitimate ${A['legit_mean']:,.2f} vs fraud ${A['fraud_mean']:,.2f}. "
                   f"Fraud is smaller on average but reaches ${A['fraud_max']:,.2f}, so the loss per missed case varies a lot.")

    st.markdown("#### Correlation heatmap")
    C = metrics.get("corr")
    if C:
        fig = go.Figure(go.Heatmap(z=C["values"], x=C["features"], y=C["features"],
                                   colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
                                   colorbar=dict(title="corr")))
        fig.update_layout(title="The 12 features most correlated with fraud, plus Amount and the target",
                          xaxis=dict(tickangle=-45))
        st.plotly_chart(dark_fig(fig, 480), width="stretch")
        top = C.get("target_corr", {})
        if top:
            items = sorted(top.items(), key=lambda kv: -abs(kv[1]))[:5]
            st.caption("Strongest single signals: " + " · ".join(f"**{k}** {v:+.3f}" for k, v in items) +
                       ". No single feature separates fraud on its own, which is why a model is needed.")

    st.markdown("#### Preprocessing: before and after scaling")
    S = metrics.get("scaling")
    if S:
        fig = go.Figure()
        fig.add_bar(x=S["amount_raw"]["centers"], y=S["amount_raw"]["counts"], name="before (raw USD)",
                    marker_color=ROSE, opacity=.8)
        fig.add_bar(x=S["amount_scaled"]["centers"], y=S["amount_scaled"]["counts"], name="after (robust scaled)",
                    marker_color=MINT, opacity=.8)
        fig.update_layout(barmode="overlay", xaxis_title="amount (raw USD clipped at 500, and scaled units)",
                          yaxis_title="transactions", title="Amount before and after robust scaling")
        st.plotly_chart(dark_fig(fig, 340), width="stretch")
        st.caption(f"RobustScaler removes the median and divides by the inter-quartile range "
                   f"(median {S['center'].get('Amount')}, IQR {S['scale'].get('Amount')}), so a handful of "
                   "huge amounts cannot dominate the model. V1–V28 arrive already centred by the bank.")

    st.markdown("#### Resampling: what each strategy does to the training set")
    R = metrics.get("resample")
    if R:
        strat = pd.DataFrame(R["strategies"])
        fig = go.Figure()
        fig.add_bar(x=strat["strategy"], y=strat["train_legit"], name="legitimate", marker_color=CYAN)
        fig.add_bar(x=strat["strategy"], y=strat["train_fraud"], name="fraud", marker_color=ROSE)
        fig.update_layout(barmode="group", yaxis=dict(type="log", title="training rows (log scale)"),
                          title="Rows in the training set after each strategy")
        st.plotly_chart(dark_fig(fig, 340), width="stretch")
        fig2 = go.Figure(go.Bar(x=strat["strategy"], y=strat["val_pr_auc"], marker_color=VIOLET,
                                text=[f"{v:.3f}" for v in strat["val_pr_auc"]], textposition="outside"))
        fig2.update_layout(yaxis_title="validation PR-AUC", title="What each strategy is worth on validation")
        st.plotly_chart(dark_fig(fig2, 320), width="stretch")
        st.dataframe(strat.rename(columns={"strategy": "Strategy", "train_legit": "Legit rows",
                                           "train_fraud": "Fraud rows", "val_pr_auc": "Validation PR-AUC"}),
                     hide_index=True, width="stretch")
        st.caption("Undersampling throws away real data, SMOTE invents rows that no customer ever made. "
                   f"Shipped: **{R['shipped']}** — the imbalance is priced into the loss instead of being faked in the data.")

# ----------------------------------------------------------------- performance
elif page == "Model performance":
    st.markdown("#### Precision-recall, the honest curve on imbalanced data")
    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig = go.Figure()
    fig.add_scatter(x=rec, y=prec, mode="lines", line=dict(color=CYAN, width=3), name="Model")
    fig.add_scatter(x=[0, 1], y=[y_test.mean(), y_test.mean()], mode="lines",
                    line=dict(color="#64748b", dash="dash"), name=f"Random ({y_test.mean():.4f})")
    e0 = economics(y_test, proba, amount_test, THR0, FN0, FP0)
    fig.add_scatter(x=[e0["recall"]], y=[e0["precision"]], mode="markers",
                    marker=dict(size=15, color=ROSE, symbol="diamond",
                                line=dict(color="#fff", width=1)),
                    name=f"Operating point (thr {THR0:.2f})")
    fig.update_layout(xaxis_title="Recall (frauds caught)", yaxis_title="Precision (share of flags that are fraud)")
    st.plotly_chart(dark_fig(fig, 400), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Confusion matrix at the money-chosen threshold")
        cm = [[e0["tn"], e0["fp"]], [e0["fn"], e0["tp"]]]
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted legit", "Predicted fraud"], y=["Actually legit", "Actually fraud"],
            colorscale=[[0, "#0f172b"], [1, "#22d3ee"]], showscale=False,
            text=[[f"{v:,}" for v in r] for r in cm], texttemplate="%{text}",
            textfont=dict(size=22, color="#e6f7ff")))
        st.plotly_chart(dark_fig(fig, 320), width="stretch")
        st.caption(f"Threshold {THR0:.3f} · {e0['fp']} false alarms on {T['n_test']:,} transactions "
                   f"({e0['fp']/T['n_test']*100:.2f}%) · {e0['fn']} frauds missed.")
    with c2:
        st.markdown("#### Scores")
        tbl = pd.DataFrame({
            "Metric": ["PR-AUC (average precision)", "ROC-AUC", "Recall (fraud caught)",
                       "Precision", "F1", "Accuracy", "Frauds caught / total"],
            "Value": [f"{T['pr_auc']:.3f}", f"{T['roc_auc']:.3f}", f"{T['recall']:.3f}",
                      f"{T['precision']:.3f}", f"{T['f1']:.3f}",
                      f"{(T['tn']+T['tp'])/T['n_test']:.4f}", f"{T['fraud_caught']}/{T['n_fraud_test']}"],
        })
        st.dataframe(tbl, hide_index=True, width="stretch")
        st.caption("Accuracy is shown only to make the point: at this base rate it is nearly 1.0 even for a "
                   "model that catches nothing. PR-AUC and the confusion matrix are the numbers that matter.")

        st.markdown("#### Baseline comparison")
        m = pd.DataFrame(metrics["models"]).T.reset_index().rename(columns={"index": "model"})
        m.columns = ["Model", "Validation PR-AUC", "Validation ROC-AUC"]
        st.dataframe(m, hide_index=True, width="stretch")
        st.caption(f"Shipped: **{metrics['best_model']}** (highest validation PR-AUC).")

    st.markdown("#### Where the model earns its keep")
    st.markdown(f"""
<div class="card">
<p>Do nothing and the bank absorbs <b>${T['cost_do_nothing']:,.0f}</b> of fraud on the test window.
Run the model at threshold {THR0:.2f} and the total cost falls to <b>${T['cost']:,.0f}</b>
(${T['missed_amount']:,.0f} missed fraud + ${T['review_cost']:,.0f} of reviews for {T['fp']} false alarms).</p>
<p>That is <b>${T['savings']:,.0f} saved</b>, or <b>${T['per_100k_savings']:,.0f} per 100,000 transactions</b>.</p>
</div>""", unsafe_allow_html=True)

# ----------------------------------------------------------------- economics
else:
    st.markdown("#### Pick the threshold on money, not on accuracy")
    st.caption("Move the two costs and watch the optimal threshold and the operating cost move with them. "
               "The curve is computed on the held-out test probabilities.")
    c1, c2, c3 = st.columns([1, 1, 1.2])
    fn_cost = c1.number_input("Cost of a missed fraud ($)", min_value=1.0, max_value=5000.0,
                              value=float(round(FN0, 2)), step=10.0)
    fp_cost = c2.number_input("Cost of a manual review ($)", min_value=0.1, max_value=500.0,
                              value=FP0, step=0.5)
    st.caption("Default: the average fraud amount in the training data is the loss a missed fraud costs; "
               "a review is priced at an analyst's time plus customer friction.")

    grid = np.linspace(0.01, 0.99, 197)
    costs = np.array([economics(y_test, proba, amount_test, t, fn_cost, fp_cost)["cost"] for t in grid])
    best_i = int(np.argmin(costs))
    best_thr = float(grid[best_i])
    eb = economics(y_test, proba, amount_test, best_thr, fn_cost, fp_cost)
    do_nothing = float(amount_test[y_test == 1].sum())

    fig = go.Figure()
    fig.add_scatter(x=grid, y=costs, mode="lines", line=dict(color=VIOLET, width=3), name="Total cost")
    fig.add_scatter(x=[best_thr], y=[costs[best_i]], mode="markers",
                    marker=dict(size=16, color=MINT, symbol="star", line=dict(color="#fff", width=1)),
                    name=f"Optimal ({best_thr:.2f})")
    fig.add_hline(y=do_nothing, line=dict(color=ROSE, dash="dash"),
                  annotation_text=f"Do nothing: ${do_nothing:,.0f}", annotation_font_color=ROSE)
    fig.update_layout(xaxis_title="Decision threshold", yaxis_title="Total cost on test set ($)")
    st.plotly_chart(dark_fig(fig, 380), width="stretch")

    kpi_row([("Optimal threshold", f"{best_thr:.3f}"),
             ("Frauds caught", f"{eb['tp']}/{T['n_fraud_test']}"),
             ("False alarms", f"{eb['fp']:,}"),
             ("Total cost", f"${eb['cost']:,.0f}"),
             ("Saved / 100k", f"${(do_nothing-eb['cost'])/T['n_test']*100000:,.0f}")])

    st.markdown("#### What each threshold buys")
    rows = []
    for t in [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
        e = economics(y_test, proba, amount_test, t, fn_cost, fp_cost)
        rows.append({"Threshold": t, "Frauds caught": e["tp"], "Frauds missed": e["fn"],
                     "False alarms": e["fp"], "Recall": round(e["recall"], 3),
                     "Precision": round(e["precision"], 3),
                     "Missed $": round(e["missed_amount"]), "Review $": round(e["review_cost"]),
                     "Total cost $": round(e["cost"])})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption("Lowering the threshold catches more fraud and pays for it in reviews. The optimum is where the "
               "next review costs more than the fraud it might catch.")

st.markdown("---")
st.caption("Fraud Sentinel · Machine Learning course project · dataset: Kaggle Credit Card Fraud Detection "
           "(mlg-ulb) · model artifact shipped in `artifacts/` · runs identically local and hosted.")
