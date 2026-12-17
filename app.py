import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import plotly.graph_objects as go

import aqua_features  # noqa: F401  (needed so joblib can unpickle the custom transformers)

warnings.filterwarnings("ignore")

# ====================== EDIT THESE THREE LINES ======================
GROUP = "Group members: Name 1 (2023-CH-222) · Name 2 (2023-CH-230)"
COURSE = "Machine Learning in Chemical Engineering · UET Lahore"
REPO_URL = "" "https://github.com/HARIS/aquaguard"
# =====================================================================

st.set_page_config(page_title="AquaGuard Lahore", page_icon="💧", layout="wide")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "stage2_outputs")
if not os.path.exists(os.path.join(OUT, "arsenic_model.joblib")):
    OUT = HERE

st.markdown("""
<style>
.hero{background:linear-gradient(120deg,#0b5ed7 0%,#0aa2c0 100%);padding:1.5rem 2rem;border-radius:16px;
      color:#fff;margin-bottom:1rem}
.hero h1{margin:0;font-size:2.3rem;color:#fff;padding:0}
.hero p{margin:.35rem 0 0 0;font-size:1.05rem;opacity:.95}
.hero small{opacity:.85}
.card{background:var(--secondary-background-color);border-radius:14px;padding:1rem 1.2rem;height:100%}
.card h4{margin:0 0 .3rem 0}
.badge{display:inline-block;padding:.4rem 1rem;border-radius:999px;font-weight:600;color:#fff;font-size:1rem}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(fname="arsenic_model.joblib"):
    return joblib.load(os.path.join(OUT, fname))


@st.cache_data
def load_meta():
    with open(os.path.join(OUT, "model_meta.json")) as f:
        return json.load(f)


@st.cache_data
def load_table(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def img(name, caption):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        st.image(p, caption=caption)
    else:
        st.info(f"Figure {name} not found.")


# ------------------------------------------------------------------ model + metadata
meta = load_meta()
cmp_tab = load_table("model_comparison_nested_cv.csv")
FEATS, UNITS, RNG = meta["features"], meta["units"], meta["feature_ranges"]
WHO = meta["who_limit_ug_per_L"]
LABEL = {"pH": "pH", "Turb": "Turbidity", "EC": "Electrical conductivity", "Ca": "Calcium (Ca²⁺)",
         "Mg": "Magnesium (Mg²⁺)", "Na": "Sodium (Na⁺)", "K": "Potassium (K⁺)", "SO4": "Sulphate (SO₄²⁻)",
         "Cl": "Chloride (Cl⁻)", "HCO3": "Bicarbonate (HCO₃⁻)", "NO3": "Nitrate (NO₃⁻)"}
GROUPS = {"🧴 Physical": ["pH", "Turb", "EC"], "⚛️ Major cations": ["Ca", "Mg", "Na", "K"],
          "🧂 Major anions": ["HCO3", "SO4", "Cl", "NO3"]}


def lab(f):
    return f"{LABEL[f]} [{UNITS[f]}]"


AVAILABLE = {meta["best_model"].replace(" (Default)", "") + " - deployed best": ("arsenic_model.joblib", None)}
for _lbl, _file, _nm in [("Multiple linear (all inputs)", "model_multiple_linear.joblib", "Multiple linear"),
                         ("Random Forest (all inputs)", "model_random_forest.joblib", "Random Forest"),
                         ("SVR (all inputs)", "model_svr.joblib", "SVR")]:
    if os.path.exists(os.path.join(OUT, _file)):
        AVAILABLE[_lbl] = (_file, _nm)


def stats_for(name):
    """Cross-validated numbers of one model (None = the deployed best, taken from the metadata)."""
    nc = dict(meta["nested_cv"])
    if name is not None and cmp_tab is not None:
        r = cmp_tab[(cmp_tab.Model == name) & (cmp_tab.Version == "Default")].iloc[0]
        nc = {"rmse_model": float(r["RMSE mean"]), "rmse_mean_predictor": nc["rmse_mean_predictor"],
              "skill_pct": float(r["Skill vs mean %"]), "p_value": float(r["p (skill real?)"]),
              "shuffle_test_p": nc["shuffle_test_p"]}
    return nc


# ------------------------------------------------------------------ sidebar
st.sidebar.markdown("## 💧 AquaGuard Lahore")
st.sidebar.markdown("### 1 · Choose a model")
choice = st.sidebar.radio("Model used for predictions", list(AVAILABLE), label_visibility="collapsed")
file_sel, name_sel = AVAILABLE[choice]
mname = choice.split(" - ")[0]
model = load_model(file_sel)
nc, rk = stats_for(name_sel), meta["ranking"]
verdict = ("NO USEFUL SKILL" if (nc["skill_pct"] < 5 or nc["p_value"] > 0.05)
           else "WEAK BUT REAL SKILL" if nc["skill_pct"] < 20 else "REAL SKILL")


def preset(kind):
    out = {f: RNG[f]["median"] for f in FEATS}
    for f in ["EC", "Na", "Cl", "SO4", "Ca", "Mg"]:
        if f in RNG:
            lo, md, hi = RNG[f]["min"], RNG[f]["median"], RNG[f]["max"]
            if kind == "high":
                out[f] = md + 0.5 * (hi - md)
            elif kind == "low":
                out[f] = lo + 0.5 * (md - lo)
    return out


def set_preset(kind):
    for f, v in preset(kind).items():
        st.session_state[f"in_{f}"] = float(v)


st.sidebar.markdown("### 2 · Set the water chemistry")
c1, c2, c3 = st.sidebar.columns(3)
c1.button("Typical", on_click=set_preset, args=("typ",), help="Dataset medians")
c2.button("Salty", on_click=set_preset, args=("high",), help="High-salinity well")
c3.button("Fresh", on_click=set_preset, args=("low",), help="Low-mineral well")

vals = {}
for gname, gfeats in GROUPS.items():
    with st.sidebar.expander(gname, expanded=True):
        for f in [g for g in gfeats if g in FEATS]:
            lo, hi, md = float(RNG[f]["min"]), float(RNG[f]["max"]), float(RNG[f]["median"])
            step = 0.01 if f == "pH" else float(max((hi - lo) / 200, 0.01))
            st.session_state.setdefault(f"in_{f}", md)
            vals[f] = st.slider(lab(f), lo, hi, step=step, key=f"in_{f}")
x_user = pd.DataFrame([vals])[FEATS]

pred = max(0.0, float(model.predict(x_user)[0]))
rmse = nc["rmse_model"]
lower, upper = max(0.0, pred - rmse), pred + rmse


def used_features():
    try:
        sel = model.regressor_.named_steps["sel"]
        return [f for f, k in zip(FEATS, sel.get_support()) if k]
    except Exception:
        return None


USED = used_features()

# ------------------------------------------------------------------ header
repo_link = f" · <a style='color:#fff' href='{REPO_URL}'>Source code</a>" if REPO_URL else ""
st.markdown(f"""
<div class="hero">
<h1>💧 AquaGuard Lahore</h1>
<p>Machine-learning screening of <b>arsenic in Lahore tubewell groundwater</b> from routine water-quality measurements</p>
<small>{COURSE} · {GROUP}{repo_link}</small>
</div>
""", unsafe_allow_html=True)

f1, f2, f3 = st.columns(3)
f1.markdown("<div class='card'><h4>🎛️ Interactive inputs</h4>Set pH, conductivity and major ions with unit-labelled "
            "sliders in the sidebar, or use the Typical / Salty / Fresh presets.</div>", unsafe_allow_html=True)
f2.markdown("<div class='card'><h4>⚡ Live prediction</h4>Arsenic (µg/L) from the trained model, a gauge against the "
            "WHO limit, an uncertainty range, and a side-by-side model comparison.</div>", unsafe_allow_html=True)
f3.markdown("<div class='card'><h4>📈 Engineering analysis</h4>Trend and response-surface explorers, validation "
            "diagnostics, and an interpretation based on arsenic geochemistry.</div>", unsafe_allow_html=True)
st.write("")

with st.expander("📘 The engineering problem and system boundary (read first)", expanded=False):
    st.markdown(f"""
**Problem.** Arsenic in drinking water is dangerous at levels you cannot taste or see. The WHO guideline is
**{WHO:g} µg/L**. Laboratory arsenic analysis is slow and costly, whereas pH, conductivity and major ions are cheap
and routine. *Can routine measurements predict arsenic?*

**System boundary.** One tubewell sample. **Inputs:** pH, turbidity, electrical conductivity and the major ions
(Ca, Mg, Na, K, HCO₃, SO₄, Cl, NO₃). **Output:** dissolved arsenic (µg/L). Redox state, dissolved iron, organic
carbon and well depth are *outside* the boundary because they were not measured.

**ML task and justification.** Regression. A mechanistic geochemical model would need redox, mineral and sorption
parameters for every well, which are unavailable, so a data-driven model is the practical option.
""")

if verdict == "NO USEFUL SKILL":
    st.warning(f"**Read this first:** after rigorous validation, **{mname}** predicts arsenic no better than simply "
               f"quoting the average of the training wells (skill {nc['skill_pct']:+.2f} %, p = {nc['p_value']:.2f}). "
               "Use the app to explore the workflow, not to decide whether water is safe. Always test water in a laboratory.")
elif verdict == "WEAK BUT REAL SKILL":
    st.info("This model has weak but statistically real skill. Treat predictions as indicative only.")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Selected model", mname)
k2.metric("Skill vs predicting the average", f"{nc['skill_pct']:+.2f} %", help="0 % = no better than the average")
k3.metric("Cross-validated RMSE", f"{rmse:.1f} µg/L", help=f"Average predictor: {nc['rmse_mean_predictor']:.1f} µg/L")
k4.metric("WHO limit", f"{WHO:g} µg/L")

tab1, tab2, tab3, tab4 = st.tabs(["🔮 Prediction & exploration", "📊 Model performance",
                                  "🧪 Engineering interpretation", "ℹ️ About & data"])

# ================================================================== TAB 1
with tab1:
    left, right = st.columns([1, 1])
    with left:
        top = max(30.0, WHO * 3, pred * 1.3)
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=pred, number={"suffix": " µg/L", "valueformat": ".1f"},
            title={"text": "Predicted arsenic"},
            gauge={"axis": {"range": [0, top]}, "bar": {"color": "#0b5ed7"},
                   "steps": [{"range": [0, WHO], "color": "#c8f0d4"}, {"range": [WHO, top], "color": "#fbd5d0"}],
                   "threshold": {"line": {"color": "#c0392b", "width": 4}, "thickness": 0.8, "value": WHO}}))
        fig.update_layout(height=270, margin=dict(l=25, r=25, t=50, b=5))
        st.plotly_chart(fig)
        if lower <= WHO <= upper:
            col, txt = "#e67e22", "⚠️ Uncertain: the WHO limit is inside the error range"
        elif pred > WHO:
            col, txt = "#c0392b", "🔴 Predicted above the WHO limit"
        else:
            col, txt = "#27ae60", "🟢 Predicted below the WHO limit"
        st.markdown(f"<span class='badge' style='background:{col}'>{txt}</span>", unsafe_allow_html=True)
        st.caption(f"Indicative range (±1 cross-validated RMSE): **{lower:.1f} – {upper:.1f} µg/L**. "
                   "This is a model estimate, not a safety certification.")
    with right:
        st.markdown("**Your current inputs**")
        tbl = pd.DataFrame({"Input": [LABEL[f] for f in FEATS], "Value": [round(vals[f], 3) for f in FEATS],
                            "Unit": [UNITS[f] for f in FEATS]})
        st.dataframe(tbl, hide_index=True, height=300)
        res = tbl.copy()
        res.loc[len(res)] = ["Predicted arsenic", round(pred, 2), "µg/L"]
        st.download_button("⬇️ Download this prediction (CSV)", res.to_csv(index=False), "aquaguard_prediction.csv")
        out_of_range = [LABEL[f] for f in FEATS if not (RNG[f]["min"] <= vals[f] <= RNG[f]["max"])]
        if out_of_range:
            st.warning("Outside the training range (extrapolation): " + ", ".join(out_of_range))

    if USED:
        st.info("**This model uses only: " + ", ".join(lab(f) for f in USED) + ".** Its feature-selection step kept a "
                "single input, so the other sliders do not change its prediction. Select Multiple linear, Random Forest "
                "or SVR in the sidebar to see all inputs at work.")
    else:
        st.info(f"This model uses **all** inputs, so the prediction moves with every slider. Movement is not accuracy: its "
                f"cross-validated skill is {nc['skill_pct']:+.2f} % (p = {nc['p_value']:.2f}), so the changes mostly reflect "
                "noise in this dataset.")

    st.markdown("### Compare all models on your inputs")
    preds = {}
    for lbl, (fn, _) in AVAILABLE.items():
        preds[lbl.split(" - ")[0]] = max(0.0, float(load_model(fn).predict(x_user)[0]))
    figc = go.Figure(go.Bar(x=list(preds), y=list(preds.values()), marker_color="#0b5ed7",
                            text=[f"{v:.1f}" for v in preds.values()], textposition="outside"))
    figc.add_hline(y=WHO, line_dash="dash", line_color="#c0392b", annotation_text=f"WHO {WHO:g} µg/L")
    figc.update_layout(height=320, yaxis_title="Predicted arsenic (µg/L)", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(figc)
    st.caption("If the models disagree strongly on the same inputs, that is a sign that none of them is reliable here.")

    st.markdown("### Explore how arsenic responds")
    mode = st.radio("Explorer", ["One input (trend)", "Two inputs (response surface)"], horizontal=True,
                    label_visibility="collapsed")
    default_i = FEATS.index(USED[0]) if USED else 0
    if mode.startswith("One"):
        sel = st.selectbox("Input to vary (the others stay at the sidebar values)", FEATS, index=default_i, format_func=lab)
        grid = np.linspace(RNG[sel]["min"], RNG[sel]["max"], 60)
        sw = pd.DataFrame([vals] * len(grid))[FEATS]
        sw[sel] = grid
        yh = np.clip(model.predict(sw), 0, None)
        fs = go.Figure()
        fs.add_trace(go.Scatter(x=np.r_[grid, grid[::-1]], y=np.r_[yh + rmse, (np.clip(yh - rmse, 0, None))[::-1]],
                                fill="toself", fillcolor="rgba(11,94,215,0.12)", line=dict(width=0),
                                hoverinfo="skip", name="± RMSE band"))
        fs.add_trace(go.Scatter(x=grid, y=yh, mode="lines", line=dict(width=3, color="#0b5ed7"), name="Prediction"))
        fs.add_hline(y=WHO, line_dash="dash", line_color="#c0392b", annotation_text="WHO limit")
        fs.add_vline(x=vals[sel], line_dash="dot", line_color="grey")
        fs.update_layout(height=380, xaxis_title=lab(sel), yaxis_title="Predicted arsenic (µg/L)",
                         margin=dict(l=10, r=10, t=20, b=10))
        st.plotly_chart(fs)
        st.caption(f"Across the full range of {LABEL[sel]}, the prediction changes by {float(yh.max() - yh.min()):.1f} µg/L; "
                   f"the typical model error is {rmse:.1f} µg/L. Changes smaller than the error band are not distinguishable "
                   "from noise.")
    else:
        a, b = st.columns(2)
        fx = a.selectbox("X axis", FEATS, index=min(2, len(FEATS) - 1), format_func=lab)
        fy = b.selectbox("Y axis", FEATS, index=0 if fx != FEATS[0] else 1, format_func=lab)
        if fx == fy:
            st.warning("Choose two different inputs.")
        else:
            gx, gy = np.linspace(RNG[fx]["min"], RNG[fx]["max"], 25), np.linspace(RNG[fy]["min"], RNG[fy]["max"], 25)
            GX, GY = np.meshgrid(gx, gy)
            gd = pd.DataFrame({f: np.full(GX.size, vals[f]) for f in FEATS})
            gd[fx], gd[fy] = GX.ravel(), GY.ravel()
            Z = np.clip(model.predict(gd[FEATS]), 0, None).reshape(GX.shape)
            fh = go.Figure(go.Heatmap(x=gx, y=gy, z=Z, colorscale="YlOrRd", colorbar=dict(title="µg/L")))
            fh.add_trace(go.Scatter(x=[vals[fx]], y=[vals[fy]], mode="markers", name="current inputs",
                                    marker=dict(size=13, color="black", symbol="x")))
            fh.update_layout(height=430, xaxis_title=lab(fx), yaxis_title=lab(fy), margin=dict(l=10, r=10, t=20, b=10))
            st.plotly_chart(fh)
            st.caption("Colour = predicted arsenic (µg/L). The black cross is your current setting. "
                       "Flat colour means the model sees no dependence on these two inputs.")

# ================================================================== TAB 2
with tab2:
    st.markdown("### Baseline vs optimised models (nested cross-validation)")
    st.markdown("Hyperparameters were tuned **inside** each training fold, so every score below is measured on wells "
                "the tuning never saw. *Skill* is the RMSE improvement over always predicting the average (0 % = none).")
    if cmp_tab is not None:
        show = cmp_tab.copy()
        for c in show.columns:
            if show[c].dtype.kind == "f":
                show[c] = show[c].round(3)
        st.dataframe(show, hide_index=True)
    img("04_nested_cv_comparison.png", "RMSE on unseen folds: default (blue) vs tuned (green).")
    st.info(f"**Key takeaway.** The deployed best model ({meta['best_model']}) has RMSE {meta['nested_cv']['rmse_model']:.2f} µg/L "
            f"against {meta['nested_cv']['rmse_mean_predictor']:.2f} µg/L for the average predictor: "
            f"skill {meta['nested_cv']['skill_pct']:+.2f} %, corrected p = {meta['nested_cv']['p_value']:.2f}. Tuning did not "
            "create skill that the data do not contain.")
    st.markdown("### Prediction quality")
    img("08_parity_and_ranking.png", "Left: out-of-fold predictions vs measurements (1:1 line dashed). "
        "Right: mean measured arsenic per predicted quintile.")
    st.markdown(f"Ranking ability: Spearman ρ = **{rk['spearman']:+.2f}**, AUC for exceeding the WHO limit = "
                f"**{rk['auc_who']:.2f}** (0.50 = coin flip).")
    st.markdown("### Is there any learnable signal?")
    a, b = st.columns(2)
    with a:
        img("06_shuffle_test.png", f"Shuffle test (p = {meta['nested_cv']['shuffle_test_p']:.2f})")
    with b:
        img("07_learning_curve.png", "Would more data help?")
    st.markdown("### Residuals and feature importance")
    a, b = st.columns(2)
    with a:
        img("09_residuals.png", "Residuals (measured − predicted).")
    with b:
        img("10_feature_importance.png", "Permutation importance on the hold-out set.")

# ================================================================== TAB 3
with tab3:
    st.markdown("### What the results mean for a chemical engineer")
    m1, m2, m3 = st.columns(3)
    m1.markdown("<div class='card'><h4>1 · Reductive dissolution</h4>Under oxygen-poor conditions Fe(III) oxyhydroxide "
                "grains dissolve and release the arsenic adsorbed on them. This is widely reported as the main source of "
                "arsenic in alluvial aquifers. It depends on <b>redox state and iron</b>, which are not in our inputs.</div>",
                unsafe_allow_html=True)
    m2.markdown("<div class='card'><h4>2 · pH-driven desorption</h4>At higher pH, arsenate (As(V)) desorbs from oxide "
                "surfaces. Lahore groundwater is mildly alkaline (pH about 7–8.3), and a narrow pH range gives the model "
                "little contrast to learn from.</div>", unsafe_allow_html=True)
    m3.markdown("<div class='card'><h4>3 · Competing ions</h4>Bicarbonate, phosphate and silicate compete with arsenic for "
                "sorption sites. Bicarbonate is measured here, but phosphate and silicate are not, so only part of the "
                "competition is visible.</div>", unsafe_allow_html=True)
    st.caption("These mechanisms are from the arsenic-geochemistry literature. The data here neither prove nor disprove them.")

    with st.expander("Why does the prediction barely change with the inputs?", expanded=True):
        st.markdown("Major ions such as Ca, Mg, Na, Cl and SO₄ mainly describe **salinity and mineral dissolution**, which "
                    "are only indirectly linked to arsenic. A model fed only these signals has little to learn, so it falls "
                    "back to the average. The permutation importances, mutual-information test and shuffle test in the "
                    "Model performance tab all agree.")
    with st.expander("Is the weak result caused by my preprocessing choices?"):
        img("03_robustness.png", "Skill vs the average predictor under eight alternative data treatments.")
        rob = load_table("robustness_table.csv")
        if rob is not None:
            st.dataframe(rob.round(1), hide_index=True)
        st.markdown("Log-transforming the target, removing zeros or outliers, winsorising, keeping TDS and adding "
                    "hydrochemical ratios were all tested. If skill stays near zero in every row, the limit is the "
                    "information in the inputs, not the preprocessing.")
    with st.expander("Mutual information and raw relationships"):
        img("05_mutual_information.png", "Mutual information of each input with arsenic vs shuffled-target noise.")
        img("02_arsenic_vs_inputs.png", "Arsenic vs each input (red = binned medians; dotted = WHO limit).")
    with st.expander("Sensitivity of the most important inputs"):
        img("11_sensitivity.png", "Predicted arsenic vs the top inputs (others at the median).")

    st.markdown("### Conclusion and recommendations")
    st.success(f"**Verdict for {mname}: {verdict.title()}.** Routine pH, conductivity and major-ion measurements are not "
               "enough to predict arsenic in Lahore tubewells with useful accuracy. Use this tool as a transparent baseline "
               "and demonstration of a validated ML workflow. For safety decisions, measure arsenic directly. For future "
               "models, add redox indicators (Eh or dissolved oxygen), dissolved iron, and well depth.")

# ================================================================== TAB 4
with tab4:
    st.markdown("### Inputs, units and training ranges")
    ft = pd.DataFrame({"Input": [LABEL[f] for f in FEATS], "Unit": [UNITS[f] for f in FEATS],
                       "Min": [RNG[f]["min"] for f in FEATS], "Median": [RNG[f]["median"] for f in FEATS],
                       "Max": [RNG[f]["max"] for f in FEATS]})
    st.dataframe(ft, hide_index=True)
    st.markdown(f"""
### How the model was built
1. **Data:** {meta['citation']}.
2. **Cleaning:** EC typo repair using the TDS/EC ratio, charge-balance quality check, TDS dropped because it duplicates EC.
3. **Pipeline (fitted on training folds only):** median imputation → optional scaling → model, with the target transformed inside.
4. **Models:** simple linear, multiple linear, polynomial, random forest and SVR, compared with nested repeated cross-validation.
5. **Validation:** 80/20 hold-out, shuffle test, mutual information, learning curve, leave-station-group-out.

### How to use this app
1. Pick a model in the sidebar. 2. Move the sliders or press a preset. 3. Read the gauge, then explore trends and the model comparison. 4. Open the other tabs for the validation and chemistry.

### Limitations
Single city and sampling campaign · no redox, iron or depth · predictions are not a safety guarantee.
""")
    st.caption(f"{GROUP} · scikit-learn {meta['sklearn_version']}")
