import io
import time

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn import metrics as M
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from utils import ui

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except Exception:
    HAS_XGB = False
try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMB = True
except Exception:
    HAS_IMB = False
try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False

ui.setup("ML supervisado", "🤖", "Regresión y clasificación con selector de modelo, validación cruzada, importancia de variables y AutoML")
df = ui.require_data()

REG = ["Regresión lineal", "Ridge", "Lasso", "Árbol de decisión", "Random Forest", "Gradient Boosting", "KNN"] + (["XGBoost"] if HAS_XGB else [])
CLF = ["Regresión logística", "Árbol de decisión", "Random Forest", "Gradient Boosting", "KNN"] + (["XGBoost"] if HAS_XGB else [])
GB = {"n_estimators": (50, 500, 150), "learning_rate": (0.01, 0.5, 0.1), "max_depth": (1, 8, 3)}
PARAMS = {
    "Ridge": {"alpha": (0.01, 100.0, 1.0)}, "Lasso": {"alpha": (0.001, 10.0, 0.1)},
    "Regresión logística": {"C": (0.01, 100.0, 1.0)}, "Árbol de decisión": {"max_depth": (1, 20, 5)},
    "Random Forest": {"n_estimators": (50, 500, 200), "max_depth": (2, 30, 10)},
    "Gradient Boosting": GB, "XGBoost": GB, "KNN": {"n_neighbors": (1, 50, 5)},
}


def params_ui(name):
    p = {}
    for k, (lo, hi, d) in PARAMS.get(name, {}).items():
        p[k] = st.slider(k, lo, hi, d, key=f"p_{name}_{k}")
    return p


def default_params(name):
    return {k: d for k, (_, _, d) in PARAMS.get(name, {}).items()}


def make_model(task, name, p, rs=42, cw=None):
    reg = task == "Regresión"
    if name == "Regresión lineal": return LinearRegression()
    if name == "Ridge": return Ridge(**p)
    if name == "Lasso": return Lasso(max_iter=5000, **p)
    if name == "Regresión logística": return LogisticRegression(max_iter=2000, class_weight=cw, **p)
    if name == "Árbol de decisión":
        return (DecisionTreeRegressor if reg else DecisionTreeClassifier)(random_state=rs, **({} if reg else {"class_weight": cw}), **p)
    if name == "Random Forest":
        return (RandomForestRegressor if reg else RandomForestClassifier)(random_state=rs, n_jobs=-1, **({} if reg else {"class_weight": cw}), **p)
    if name == "Gradient Boosting":
        return (GradientBoostingRegressor if reg else GradientBoostingClassifier)(random_state=rs, **p)
    if name == "KNN": return (KNeighborsRegressor if reg else KNeighborsClassifier)(**p)
    if name == "XGBoost": return (XGBRegressor if reg else XGBClassifier)(random_state=rs, n_jobs=-1, verbosity=0, **p)
    raise ValueError(name)


def build_pipeline(model, X, balance="Ninguno"):
    num = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat = [c for c in X.columns if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat),
    ])
    if balance == "SMOTE" and HAS_IMB:
        return ImbPipeline([("prep", pre), ("smote", SMOTE(random_state=42)), ("model", model)])
    return Pipeline([("prep", pre), ("model", model)])


# ---------------- selección de problema ----------------
c1, c2, c3 = st.columns(3)
task = c1.radio("Tipo de problema", ["Regresión", "Clasificación"], horizontal=True)
cands = ui.num_cols(df) if task == "Regresión" else list(df.columns)
target = c2.selectbox("Variable objetivo", cands)
feat_pool = [c for c in df.columns if c != target and not pd.api.types.is_datetime64_any_dtype(df[c])]
default_feats = [c for c in feat_pool if not any(k in c.lower() for k in ("id", "monto", "siniestro")) or c == "num_siniestros" and False][:8]
feats = st.multiselect("Variables predictoras", feat_pool, default=default_feats or feat_pool[:6])
if not feats:
    st.stop()

d = df[feats + [target]].dropna(subset=[target]).copy()
if len(d) > 30000:
    d = d.sample(30000, random_state=0)
    st.caption("Se usa una muestra de 30,000 filas para mantener la app ágil.")
X = d[feats].copy()
for c in X.columns:
    if X[c].dtype == bool:
        X[c] = X[c].astype(str)
if task == "Clasificación":
    if d[target].nunique() > 20:
        st.error("La variable objetivo tiene demasiadas clases; elige una binaria/categórica (o usa regresión).")
        st.stop()
    le = LabelEncoder()
    y = pd.Series(le.fit_transform(d[target].astype(str)), index=d.index)
    classes = le.classes_
    st.caption("Distribución de clases: " + ", ".join(f"{k}: {v}" for k, v in d[target].astype(str).value_counts().items()))
else:
    y, classes = d[target].astype(float), None

tab_train, tab_auto = st.tabs(["Entrenar y evaluar", "Comparar modelos (AutoML)"])

# ---------------- entrenar ----------------
with tab_train:
    a, b = st.columns([1, 2])
    with a:
        name = st.selectbox("Modelo", REG if task == "Regresión" else CLF)
        params = params_ui(name)
        test = st.slider("% de prueba", 10, 50, 25) / 100
        cv = st.slider("Folds de validación cruzada", 3, 10, 5)
        balance = "Ninguno"
        if task == "Clasificación":
            opts = ["Ninguno", "class_weight='balanced'"] + (["SMOTE"] if HAS_IMB else [])
            balance = st.selectbox("Balanceo de clases", opts)
        go_btn = st.button("🚀 Entrenar", type="primary")
    if go_btn:
        with st.spinner("Entrenando…"):
            cw = "balanced" if balance.startswith("class_weight") else None
            pipe = build_pipeline(make_model(task, name, params, cw=cw), X, balance)
            try:
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test, random_state=42,
                                                       stratify=y if task == "Clasificación" else None)
            except ValueError:
                Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test, random_state=42)
            t0 = time.time()
            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xte)
            scoring = "r2" if task == "Regresión" else "accuracy"
            kf = KFold(cv, shuffle=True, random_state=42) if task == "Regresión" else StratifiedKFold(cv, shuffle=True, random_state=42)
            try:
                cvs = cross_val_score(pipe, Xtr, ytr, cv=kf, scoring=scoring)
            except Exception:
                cvs = np.array([np.nan])
            st.session_state.ml = dict(pipe=pipe, Xte=Xte, yte=yte, pred=pred, task=task, name=name, classes=classes,
                                       cvs=cvs, secs=time.time() - t0, feats=feats, target=target, scoring=scoring)
    R = st.session_state.get("ml")
    with b:
        if R is None or R["task"] != task or R["target"] != target:
            st.info("Configura el modelo y pulsa **Entrenar**.")
        else:
            pipe, Xte, yte, pred = R["pipe"], R["Xte"], R["yte"], R["pred"]
            st.markdown(f"**{R['name']}** · entrenado en {R['secs']:.1f}s · CV ({R['scoring']}): "
                        f"{np.nanmean(R['cvs']):.4f} ± {np.nanstd(R['cvs']):.4f}")
            if task == "Regresión":
                m = st.columns(4)
                m[0].metric("R² (prueba)", f"{M.r2_score(yte, pred):.4f}")
                m[1].metric("RMSE", f"{np.sqrt(M.mean_squared_error(yte, pred)):,.4g}")
                m[2].metric("MAE", f"{M.mean_absolute_error(yte, pred):,.4g}")
                m[3].metric("n prueba", f"{len(yte):,}")
                fig = px.scatter(x=yte, y=pred, labels={"x": "Real", "y": "Predicho"}, opacity=.5, title="Predicho vs real")
                lim = [min(yte.min(), pred.min()), max(yte.max(), pred.max())]
                fig.add_trace(go.Scatter(x=lim, y=lim, mode="lines", name="y = x"))
                ui.show_fig(fig, f"Predicho vs real ({R['name']})", "ml_pr")
            else:
                m = st.columns(5)
                m[0].metric("Exactitud", f"{M.accuracy_score(yte, pred):.4f}")
                m[1].metric("F1 macro", f"{M.f1_score(yte, pred, average='macro'):.4f}")
                m[2].metric("Precisión", f"{M.precision_score(yte, pred, average='macro', zero_division=0):.4f}")
                m[3].metric("Recall", f"{M.recall_score(yte, pred, average='macro', zero_division=0):.4f}")
                try:
                    pr = pipe.predict_proba(Xte)
                    auc = M.roc_auc_score(yte, pr[:, 1]) if pr.shape[1] == 2 else M.roc_auc_score(yte, pr, multi_class="ovr")
                    m[4].metric("AUC", f"{auc:.4f}")
                except Exception:
                    pr = None
                cm = M.confusion_matrix(yte, pred)
                lab = [str(c) for c in R["classes"]]
                u1, u2 = st.columns(2)
                with u1:
                    ui.show_fig(px.imshow(cm, x=lab, y=lab, text_auto=True, color_continuous_scale="Blues",
                                          labels=dict(x="Predicho", y="Real"), title="Matriz de confusión"), "Matriz de confusión", "ml_cm")
                with u2:
                    if pr is not None and pr.shape[1] == 2:
                        fpr, tpr, _ = M.roc_curve(yte, pr[:, 1])
                        f2 = go.Figure([go.Scatter(x=fpr, y=tpr, name="ROC"), go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash"), name="azar")])
                        f2.update_layout(title="Curva ROC", xaxis_title="FPR", yaxis_title="TPR")
                        ui.show_fig(f2, "Curva ROC", "ml_roc")

            st.markdown("#### Importancia de variables (permutación)")
            sub = Xte.sample(min(len(Xte), 1000), random_state=0)
            sc = "r2" if task == "Regresión" else "accuracy"
            pi = permutation_importance(pipe, sub, yte.loc[sub.index], n_repeats=5, random_state=0, scoring=sc, n_jobs=1)
            imp = pd.DataFrame({"variable": R["feats"], "importancia": pi.importances_mean, "std": pi.importances_std}).sort_values("importancia")
            ui.show_fig(px.bar(imp, x="importancia", y="variable", error_x="std", orientation="h"), "Importancia por permutación", "ml_imp")

            if HAS_SHAP and R["name"] in ("Random Forest", "Gradient Boosting", "XGBoost", "Árbol de decisión"):
                if st.checkbox("Calcular valores SHAP (puede tardar)"):
                    try:
                        prep, mod = pipe.named_steps["prep"], pipe.named_steps["model"]
                        Xt = prep.transform(sub.head(300))
                        sv = shap.TreeExplainer(mod).shap_values(Xt)
                        arr = np.abs(np.array(sv))
                        if isinstance(sv, list):
                            arr = np.abs(np.array(sv)).mean(axis=0)
                        elif arr.ndim == 3:
                            arr = arr.mean(axis=2)
                        sh = pd.DataFrame({"variable": prep.get_feature_names_out(), "|SHAP| medio": arr.mean(axis=0)})
                        sh = sh.sort_values("|SHAP| medio").tail(20)
                        ui.show_fig(px.bar(sh, x="|SHAP| medio", y="variable", orientation="h"), "SHAP (top 20)", "ml_shap")
                    except Exception as e:
                        st.warning(f"No se pudo calcular SHAP para este modelo: {e}")

            buf = io.BytesIO()
            joblib.dump({"pipeline": pipe, "features": R["feats"], "target": R["target"], "classes": R["classes"]}, buf)
            st.download_button("⬇️ Descargar modelo (.joblib)", buf.getvalue(), "modelo.joblib")
            with st.expander("Predecir con un CSV nuevo"):
                up = st.file_uploader("CSV con las mismas columnas predictoras", type=["csv"], key="newpred")
                if up is not None:
                    new = pd.read_csv(up)
                    missing = [c for c in R["feats"] if c not in new.columns]
                    if missing:
                        st.error(f"Faltan columnas: {missing}")
                    else:
                        p = pipe.predict(new[R["feats"]])
                        new["prediccion"] = p if R["classes"] is None else R["classes"][p]
                        st.dataframe(new.head(100))
                        st.download_button("⬇️ Descargar predicciones", new.to_csv(index=False).encode(), "predicciones.csv")

# ---------------- AutoML ----------------
with tab_auto:
    st.caption("Evalúa varios modelos con parámetros por defecto usando validación cruzada y los ordena.")
    models = st.multiselect("Modelos", REG if task == "Regresión" else CLF, default=(REG if task == "Regresión" else CLF)[:6])
    opts = ["r2", "neg_root_mean_squared_error", "neg_mean_absolute_error"] if task == "Regresión" else \
        ["accuracy", "f1_macro", "roc_auc" if y.nunique() == 2 else "roc_auc_ovr"]
    scoring = st.selectbox("Métrica", opts)
    folds = st.slider("Folds", 3, 10, 5, key="auto_cv")
    if st.button("🏁 Comparar modelos") and models:
        Xs = X.sample(min(len(X), 8000), random_state=0)
        ys = y.loc[Xs.index]
        kf = KFold(folds, shuffle=True, random_state=1) if task == "Regresión" else StratifiedKFold(folds, shuffle=True, random_state=1)
        rows, bar = [], st.progress(0.0)
        for i, nm in enumerate(models):
            t0 = time.time()
            try:
                s = cross_val_score(build_pipeline(make_model(task, nm, default_params(nm)), Xs), Xs, ys, cv=kf, scoring=scoring)
                rows.append({"modelo": nm, "media": s.mean(), "desv. est.": s.std(), "segundos": time.time() - t0})
            except Exception as e:
                rows.append({"modelo": nm, "media": np.nan, "desv. est.": np.nan, "segundos": time.time() - t0})
            bar.progress((i + 1) / len(models))
        res = pd.DataFrame(rows).sort_values("media", ascending=False).reset_index(drop=True)
        st.session_state.auto = (res, scoring)
    if "auto" in st.session_state:
        res, sc = st.session_state.auto
        ui.show_df(res, f"Ranking de modelos ({sc})", "auto_tab", index=False)
        ui.show_fig(px.bar(res, x="modelo", y="media", error_y="desv. est.", title=f"Ranking ({sc})"), "Ranking de modelos", "auto_bar")
