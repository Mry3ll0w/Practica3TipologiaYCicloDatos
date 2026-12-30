"""PR3 - Limpieza y análisis de torneos de Warhammer 40,000 (ListEngine).

Uso: python pr3_limpieza_analisis.py participantes.csv [unidades.csv]
Genera: participantes_limpio.csv y figuras PNG.
"""
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SEMILLA = 42


def limpiar_destacamentos(texto):
    """Elimina destacamentos repetidos (ignora apóstrofos y mayúsculas) y los ordena."""
    unicos = {}
    for d in str(texto).split(","):
        clave = re.sub(r"[^\w]", "", d.lower())
        if clave:
            unicos.setdefault(clave, d.strip())
    return ", ".join(sorted(unicos.values()))


def limpiar(ruta):
    df = pd.read_csv(ruta)
    df = df.drop_duplicates(["evento_url", "jugador_id"])
    df = df[pd.to_datetime(df["evento_fecha"]).dt.year == 2026].copy()  # solo torneos de 2026

    # 3.1 Valores perdidos (incluidos ceros que ocultan una lectura fallida)
    for c in ["n_unidades", "puntos_suma_unidades"]:
        df[c] = df[c].mask(df[c] == 0)
    df.loc[df["puntos_total"].isna(), "coherente"] = pd.NA  # sin total no se puede comprobar
    df["puntos_total"] = df["puntos_total"].fillna(df["puntos_suma_unidades"])
    df["faccion"] = df["faccion"].replace({"—": "Desconocida", "Genestealer Cults": "Genestealers Cult"})
    df["destacamento"] = df["destacamento"].fillna("Desconocido")
    df["disposicion_fuerzas"] = df["disposicion_fuerzas"].fillna("Desconocida")
    df.loc[df["disposicion_fuerzas"].str.contains(","), "disposicion_fuerzas"] = "Múltiple"
    vacias = [c for c in df.columns if df[c].isna().all()]
    print("Columnas 100 % vacías (se eliminan):", vacias)
    df = df.drop(columns=vacias)

    # 3.2 Tipos
    df["evento_fecha"] = pd.to_datetime(df["evento_fecha"])
    for c in ["faccion", "disposicion_fuerzas"]:
        df[c] = df[c].str.strip().astype("category")

    # 3.4 Otros: destacamentos y variables derivadas
    df["destacamento"] = df["destacamento"].apply(limpiar_destacamentos)
    df["n_destacamentos"] = df["destacamento"].str.split(",").str.len()
    df["partidas"] = df[["victorias", "derrotas", "empates"]].sum(axis=1)
    df = df[df["partidas"] > 0].copy()
    df["win_rate"] = (df["victorias"] + 0.5 * df["empates"]) / df["partidas"]
    df["percentil"] = df["posicion"] / df["evento_n_jugadores"]
    df["buen_resultado"] = (df["win_rate"] > 0.5).astype(int)

    # 3.3 Extremos: se marcan, no se borran (son resultados reales)
    for c in ["evento_n_jugadores", "partidas"]:
        q1, q3 = df[c].quantile([0.25, 0.75])
        fuera = (df[c] < q1 - 1.5 * (q3 - q1)) | (df[c] > q3 + 1.5 * (q3 - q1))
        print(f"Extremos en {c}: {fuera.sum()}")
    return df


def supervisado(df):
    """Predice buen_resultado SIN usar posición ni victorias (evita fuga de información)."""
    cat = ["faccion", "disposicion_fuerzas"]
    num = ["n_destacamentos", "evento_n_jugadores"]
    X, y = df[cat + num], df["buen_resultado"]
    grupos = df["evento_url"]
    if grupos.nunique() >= 5:
        cv = GroupKFold(5)  # ningún torneo en train y test a la vez
    else:
        cv, grupos = StratifiedKFold(5, shuffle=True, random_state=SEMILLA), None
    print("Proporción de buen_resultado:", round(y.mean(), 3))
    for nombre, modelo in [
        ("Regresión logística", LogisticRegression(max_iter=1000)),
        ("Random forest", RandomForestClassifier(300, min_samples_leaf=5, random_state=SEMILLA)),
    ]:
        pre = make_column_transformer(
            (OneHotEncoder(handle_unknown="ignore"), cat), (StandardScaler(), num))
        r = cross_validate(make_pipeline(pre, modelo), X, y, cv=cv, groups=grupos,
                           scoring=["roc_auc", "balanced_accuracy"])
        print(f"{nombre}: AUC={r['test_roc_auc'].mean():.3f}  "
              f"BalAcc={r['test_balanced_accuracy'].mean():.3f}")


def no_supervisado(df):
    """K-means de facciones según popularidad y rendimiento."""
    f = df.groupby("faccion", observed=True).agg(
        jugadores=("win_rate", "size"), win_rate=("win_rate", "mean"),
        top=("percentil", lambda p: (p <= 0.25).mean()))
    f = f[f["jugadores"] >= (10 if len(df) > 300 else 3)]
    X = StandardScaler().fit_transform(f)
    notas = {k: silhouette_score(X, KMeans(k, n_init=20, random_state=SEMILLA).fit_predict(X))
             for k in range(2, min(7, len(f)))}
    k = max(notas, key=notas.get)
    f["cluster"] = KMeans(k, n_init=20, random_state=SEMILLA).fit_predict(X)
    print(f"Silhouette por k: { {a: round(b, 3) for a, b in notas.items()} } -> k={k}")
    print(f.sort_values(["cluster", "win_rate"]).round(3).to_string())
    plt.figure(figsize=(9, 6))
    plt.scatter(f["jugadores"], f["win_rate"], c=f["cluster"])
    for n, r in f.iterrows():
        plt.annotate(n, (r["jugadores"], r["win_rate"]), fontsize=7)
    plt.xlabel("Jugadores")
    plt.ylabel("Win rate medio")
    plt.tight_layout()
    plt.savefig("fig_clusters.png", dpi=150)
    plt.close()


def contraste(df):
    """H0: el win rate se distribuye igual en todas las disposiciones de fuerzas."""
    g = {n: x["win_rate"].values for n, x in df.groupby("disposicion_fuerzas", observed=True)
         if len(x) >= 5}
    normal = all(stats.shapiro(v).pvalue > 0.05 for v in g.values())
    p_lev = stats.levene(*g.values()).pvalue
    print(f"Normalidad en todos los grupos: {normal}; Levene p={p_lev:.4f}")
    prueba = stats.f_oneway if normal and p_lev > 0.05 else stats.kruskal
    r = prueba(*g.values())
    print(f"{prueba.__name__}: estadístico={r.statistic:.3f}, p={r.pvalue:.4f}")


def figuras(df):
    for col, fich in [("faccion", "fig_facciones.png"),
                      ("disposicion_fuerzas", "fig_disposiciones.png")]:
        df[col].value_counts().sort_values().plot.barh(figsize=(8, 7))
        plt.tight_layout()
        plt.savefig(fich, dpi=150)
        plt.close()
    df["win_rate"].plot.hist(bins=11)
    plt.xlabel("Win rate")
    plt.tight_layout()
    plt.savefig("fig_winrate.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    datos = limpiar(sys.argv[1] if len(sys.argv) > 1 else "participantes.csv")
    print(datos.describe().T.round(3).to_string())
    supervisado(datos)
    no_supervisado(datos)
    contraste(datos)
    figuras(datos)
    datos.to_csv("participantes_limpio.csv", index=False)
    if len(sys.argv) > 2:
        u = pd.read_csv(sys.argv[2])
        print(u["puntos"].describe())
        print(u["seccion"].value_counts())
        print(u.groupby("seccion")["puntos"].sum() / u["puntos"].sum())
