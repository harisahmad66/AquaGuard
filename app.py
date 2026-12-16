import os, json, warnings
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import streamlit as st

import aqua_features  # noqa: F401  (needed so joblib can unpickle the custom transformers)

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "stage2_outputs")
if not os.path.exists(os.path.join(OUT, "arsenic_model.joblib")):
    OUT = HERE  # fall back to files uploaded at the top level

st.set_page_config(page_title="AquaGuard Lahore", page_icon="💧", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(os.path.join(OUT, "arsenic_model.joblib"))


@st.cache_data
def load_meta():
    with open(os.path.join(OUT, "model_meta.json")) as f:
        return json.load(f)


@st.cache_data
def load_table(name):
    p = os.path.join(OUT, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def show_img(name, caption):
    p = os.path.join(OUT, name)
    if os.path.exists(p):
        st.image(p, caption=caption)
    else:
        st.info(f"Figure {name} not found in stage2_outputs/.")


model, meta = load_model(), load_meta()
FEATS, UNITS, RNG = meta["features"], meta["units"], meta["feature_ranges"]
WHO = meta["who_limit_ug_per_L"]
nc, rk, verdict = meta["nested_cv"], meta["ranking"], meta["verdict"]
LABEL = {"pH": "pH", "Turb": "Turbidity", "EC": "Electrical conductivity", "Ca": "Calcium (Ca²⁺)",
         "Mg": "Magnesium (Mg²⁺)", "Na": "Sodium (Na⁺)", "K": "Potassium (K⁺)", "SO4": "Sulphate (SO₄²⁻)",
         "Cl": "Chloride (Cl⁻)", "HCO3": "Bicarbonate (HCO₃⁻)", "NO3": "Nitrate (NO₃⁻)"}

def used_features():
    """Inputs that survive the feature-selection step of the saved pipeline (None if it has no such step)."""
    try:
        sel = model.regressor_.named_steps["sel"]
        return [f for f, k in zip(FEATS, sel.get_support()) if k]
    except Exception:
        return None


USED = used_features()

# ------------------------------------------------------------------ 1. INTRODUCTION
st.title("💧 AquaGuard Lahore")
st.subheader("Predicting arsenic in Lahore tubewell groundwater from routine water-quality measurements")

c1, c2 = st.columns([3, 2])
with c1:
    st.markdown(f"""
**Engineering problem.** Arsenic in drinking water is a health hazard well below levels that can be tasted or seen.
The WHO guideline is **{WHO:g} µg/L**. Laboratory arsenic analysis is slow and costly, whereas pH, conductivity and
major ions are routine. This tool asks: *can cheap routine measurements predict arsenic?*

**System boundary.** One tubewell sample: its dissolved chemistry (pH, turbidity, electrical conductivity and the major
ions) is the input; dissolved total arsenic (µg/L) is the output. Aquifer flow, well depth, redox potential and iron are
**outside** the boundary because they are not in the dataset.

**ML task.** Regression of arsenic concentration. Machine learning was chosen over a mechanistic geochemical
model because arsenic release depends on coupled redox, adsorption and mineral-dissolution processes whose parameters
are not available per well.

**Key capabilities.** (1) live prediction from user inputs, (2) comparison with the WHO limit,
(3) sensitivity trends, (4) validation diagnostics and an honest engineering interpretation.

**Data.** {meta['citation']}.
""")
with c2:
    st.metric("Best model (nested CV)", meta["best_model"])
    st.metric("Skill vs predicting the average", f"{nc['skill_pct']:+.2f} %")
    st.metric("Cross-validated RMSE", f"{nc['rmse_model']:.1f} µg/L",
              help=f"A model that always predicts the average has RMSE {nc['rmse_mean_predictor']:.1f} µg/L")

if verdict == "NO USEFUL SKILL":
    st.error("**Honest result:** under rigorous validation this model is no better than simply predicting the average "
             "arsenic. Predictions below are for demonstration of the workflow and must not be used to judge whether "
             "water is safe. Always test water in a laboratory.")
elif verdict == "WEAK BUT REAL SKILL":
    st.warning("The model has weak but statistically real skill. Treat predictions as indicative only, never as a "
               "replacement for laboratory testing.")
else:
    st.info("The model shows real skill, but it does not replace laboratory testing.")

# ------------------------------------------------------------------ 2. INPUTS
st.sidebar.header("Process / water-quality inputs")
st.sidebar.caption("Defaults are the dataset medians; sliders span the training range.")
vals = {}
for f in FEATS:
    lo, hi, med = RNG[f]["min"], RNG[f]["max"], RNG[f]["median"]
    step = 0.01 if f == "pH" else float(max((hi - lo) / 200, 0.01))
    vals[f] = st.sidebar.slider(f"{LABEL[f]} [{UNITS[f]}]", float(lo), float(hi), float(med), step=step)
x_user = pd.DataFrame([vals])[FEATS]

# ------------------------------------------------------------------ 3. PREDICTION
st.header("Live prediction")
pred = max(0.0, float(model.predict(x_user)[0]))
p1, p2, p3 = st.columns(3)
p1.metric("Predicted arsenic", f"{pred:.1f} µg/L")
p2.metric("WHO guideline", f"{WHO:g} µg/L")
p3.metric("Typical error (CV RMSE)", f"± {nc['rmse_model']:.1f} µg/L")
st.write(f"Indicative range: **{max(0.0, pred - nc['rmse_model']):.1f} to {pred + nc['rmse_model']:.1f} µg/L**. ")
if pred + nc["rmse_model"] > WHO >= max(0.0, pred - nc["rmse_model"]):
    st.warning("The WHO limit lies inside the uncertainty range, so this prediction cannot say which side of the limit "
               "the water is on.")
elif pred > WHO:
    st.warning("Predicted above the WHO limit (model-based, uncertain).")
else:
    st.success("Predicted below the WHO limit (model-based, uncertain). This is NOT a safety certification.")

for f in FEATS:
    if not (RNG[f]["min"] <= vals[f] <= RNG[f]["max"]):
        st.warning(f"{LABEL[f]} is outside the training range: extrapolation.")

if USED:
    st.info("**This model uses only: " + ", ".join(f"{LABEL[f]} [{UNITS[f]}]" for f in USED) + ".** The feature-selection "
            "step of the baseline model kept a single input, so moving the other sliders does not change the prediction. "
            "Since the model's skill is statistically zero, the prediction is essentially the average arsenic of the "
            "training wells.")

st.subheader("Live sensitivity: how does the prediction respond to one input?")
sel = st.selectbox("Input to vary (others held at the sidebar values)", FEATS,
                   index=FEATS.index(USED[0]) if USED else 0,
                   format_func=lambda f: f"{LABEL[f]} [{UNITS[f]}]")
grid = np.linspace(RNG[sel]["min"], RNG[sel]["max"], 60)
sweep = pd.DataFrame([vals] * len(grid))[FEATS]
sweep[sel] = grid
yhat = np.clip(model.predict(sweep), 0, None)
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(grid, yhat, lw=2)
ax.axhline(WHO, color="r", ls="--", lw=1, label=f"WHO limit {WHO:g} µg/L")
ax.axvline(vals[sel], color="grey", ls=":", label="current setting")
ax.set_xlabel(f"{LABEL[sel]} [{UNITS[sel]}]")
ax.set_ylabel("Predicted arsenic [µg/L]")
ax.legend()
st.pyplot(fig)
plt.close(fig)
span = float(yhat.max() - yhat.min())
st.caption(f"Across the full range of {LABEL[sel]}, the predicted arsenic changes by {span:.1f} µg/L, compared with a "
           f"typical model error of {nc['rmse_model']:.1f} µg/L. Changes much smaller than the error are not "
           f"distinguishable from noise.")

# ------------------------------------------------------------------ 4. ENGINEERING ANALYSIS
st.header("Engineering analysis and interpretation")

st.subheader("A. Baseline vs optimised models (nested cross-validation)")
tab = load_table("model_comparison_nested_cv.csv")
if tab is not None:
    st.dataframe(tab.round(3))
show_img("04_nested_cv_comparison.png", "RMSE on unseen folds: default (blue) vs hyperparameter-tuned (green).")
st.markdown(f"""
Tuning was done *inside* each training fold, so the tuned-vs-default comparison is made on wells the tuning never saw.
RMSE is in µg/L, so it can be compared directly with the WHO limit of {WHO:g} µg/L. R² measures the fraction of arsenic
variance explained; **R² ≤ 0 means the model is no better than quoting the average arsenic of the training wells.**
Best model: **{meta['best_model']}**, RMSE {nc['rmse_model']:.2f} µg/L against {nc['rmse_mean_predictor']:.2f} µg/L for the
average predictor (skill {nc['skill_pct']:+.2f} %, corrected p = {nc['p_value']:.3f}).
""")

st.subheader("B. Parity and ranking")
show_img("08_parity_and_ranking.png", "Left: out-of-fold predictions vs measurements. Right: mean measured arsenic per predicted quintile.")
st.markdown(f"""
Points on the dashed 1:1 line would be perfect predictions. Arsenic is strongly right-skewed: most wells are low and a few are
very high, so a model that stays near the mean misses exactly the wells that matter for health. Ranking skill is
Spearman ρ = {rk['spearman']:+.2f} and AUC for exceeding the WHO limit is {rk['auc_who']:.2f} (0.50 = coin flip).
""")

st.subheader("C. Residuals")
show_img("09_residuals.png", "Residuals (measured − predicted) vs prediction and their distribution.")
st.markdown("Residuals that fan out with the prediction and are strongly skewed show that the error is not random noise: "
            "some wells carry an arsenic source or release mechanism that the inputs do not describe.")

st.subheader("D. Which inputs matter?")
show_img("10_feature_importance.png", "Permutation importance on the hold-out set.")
show_img("11_sensitivity.png", "Partial-dependence style trends for the most important inputs.")
show_img("05_mutual_information.png", "Mutual information of each input with arsenic vs shuffled-target noise.")
st.markdown("""
Importance values that are small or whose error bars cross zero mean the input carries no reliable information in this dataset.
**Chemical interpretation.** Dissolved arsenic in alluvial aquifers is generally controlled by (i) reductive dissolution of
Fe(III) oxyhydroxides under anoxic conditions, which releases adsorbed arsenic, (ii) desorption of As(V) at higher pH,
and (iii) competition for sorption sites by bicarbonate, phosphate and silicate. Bicarbonate and pH are in our inputs, so
they could show a weak signal. The **redox state (Eh/DO), dissolved iron, organic carbon and well depth are not in
the inputs**, and they are the main drivers. Major ions such as Ca, Mg, Na, Cl and SO₄ mainly describe salinity and
mineral dissolution, which is only indirectly linked to arsenic. This is a hypothesis from the literature that
the data here neither prove nor disprove.
""")

st.subheader("E. Is the weak result caused by my preprocessing choices?")
show_img("03_robustness.png", "Skill vs the average predictor under eight alternative data treatments.")
rob = load_table("robustness_table.csv")
if rob is not None:
    st.dataframe(rob.round(1))
st.markdown("Log-transforming the target, removing zeros or outliers, winsorising, keeping TDS and adding hydrochemical ratios "
            "were all tested. If skill stays near zero in every row, the limitation is the information in the inputs, not the "
            "preprocessing.")

st.subheader("F. Is there any learnable signal? More data?")
a, b = st.columns(2)
with a:
    show_img("06_shuffle_test.png", f"Shuffle test (p = {nc['shuffle_test_p']:.3f}).")
with b:
    show_img("07_learning_curve.png", "Validation error as training size grows.")
st.markdown("If the real-data error sits inside the distribution of errors from shuffled arsenic, the model has no demonstrable "
            "skill. A flat learning curve near the average-predictor line means that more wells of the *same measurements* are "
            "unlikely to help. Better predictors (redox, Fe, depth) are needed.")

st.subheader("G. Engineering conclusion")
st.markdown(f"""
**Verdict: {verdict.title()}.** Routine pH, conductivity and major-ion measurements are not sufficient to predict arsenic in
Lahore tubewells with useful accuracy. The recommended use of this tool is as a transparent baseline and a demonstration of a
validated ML workflow. For decisions on water safety, measure arsenic directly (laboratory or field kit) and, for future models,
add redox indicators, dissolved iron and well depth.
""")
st.caption(f"scikit-learn {meta['sklearn_version']} · {meta['citation']}")
