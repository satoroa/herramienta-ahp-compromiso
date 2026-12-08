"""
reportes.py - Exportación de resultados: Excel, CSV, gráficos PNG y reporte HTML.

Los gráficos PNG se dibujan con matplotlib (no dependen de un navegador), así que
funcionan igual en Streamlit Community Cloud, en Colab o en un computador local.
"""
from __future__ import annotations

import base64
import html
import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

AZUL, ROJO, GRIS = "#3b6ea5", "#d1495b", "#8a8f98"


def _png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return buf.getvalue()


def _estilo(ax):
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def grafico_ranking(r: dict) -> bytes:
    rk = r["ahp"]["ranking"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.42 * len(rk) + 1)))
    colores = [ROJO if p == 1 else AZUL for p in rk["posicion"]]
    ax.barh(rk.index, rk["puntaje"], color=colores)
    for y, v in enumerate(rk["puntaje"]):
        ax.text(v, y, f" {v:.4f}", va="center", fontsize=9)
    ax.set_xlabel("Puntaje AHP")
    ax.set_title("Ranking AHP")
    _estilo(ax)
    return _png(fig)


def grafico_contribucion(r: dict) -> bytes:
    c = r["ahp"]["contribucion"].loc[r["ahp"]["ranking"].index[::-1]]
    fig, ax = plt.subplots(figsize=(9, max(3.2, 0.45 * len(c) + 1.5)))
    cmap = plt.get_cmap("tab20")
    izq = np.zeros(len(c))
    for k, crit in enumerate(c.columns):
        ax.barh(c.index, c[crit], left=izq, label=crit, color=cmap(k % 20))
        izq += c[crit].to_numpy()
    ax.set_xlabel("Puntaje AHP (suma de contribuciones)")
    ax.set_title("Contribución de cada criterio al puntaje")
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8, frameon=False)
    _estilo(ax)
    return _png(fig)


def grafico_pesos(r: dict) -> bytes:
    p = r["pesos_globales"]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(p.index, p.values, color=AZUL)
    for x, v in enumerate(p.values):
        ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("Peso global")
    ax.set_title("Pesos globales de los criterios")
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    for lado in ("top", "right"):
        ax.spines[lado].set_visible(False)
    return _png(fig)


def grafico_montecarlo(r: dict) -> bytes:
    mc = r["montecarlo"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.42 * len(mc) + 1)))
    ax.barh(mc.index, mc["prob_primero"] * 100, color=AZUL)
    for y, v in enumerate(mc["prob_primero"] * 100):
        ax.text(v, y, f" {v:.1f} %", va="center", fontsize=9)
    ax.set_xlabel("% de simulaciones en que queda de primera")
    ax.set_title("Sensibilidad por Montecarlo de pesos")
    _estilo(ax)
    return _png(fig)


def grafico_comparacion(r: dict) -> bytes:
    t = r["comparacion"]
    fig, ax = plt.subplots(figsize=(1.2 * len(t.columns) + 2.5, 0.42 * len(t) + 1.6))
    im = ax.imshow(t.values, cmap="Blues_r", aspect="auto", vmin=1, vmax=max(2, t.values.max()))
    ax.set_xticks(range(len(t.columns)), t.columns)
    ax.set_yticks(range(len(t)), t.index)
    ax.xaxis.tick_top()
    for i in range(t.shape[0]):
        for j in range(t.shape[1]):
            v = t.iat[i, j]
            ax.text(j, i, str(v), ha="center", va="center", fontsize=9,
                    color="white" if v <= max(2, t.values.max()) / 2 else "black")
    ax.set_title("Posición de cada alternativa: AHP vs. programación de compromiso (1 = mejor)", y=1.12, fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="posición")
    return _png(fig)


def todos_los_graficos(r: dict) -> dict:
    return {"ranking_ahp.png": grafico_ranking(r), "contribucion_criterios.png": grafico_contribucion(r),
            "pesos_globales.png": grafico_pesos(r), "sensibilidad_montecarlo.png": grafico_montecarlo(r),
            "comparacion_rankings.png": grafico_comparacion(r)}


# --------------------------------------------------------------------------------------
# Tablas
# --------------------------------------------------------------------------------------
def tabla_resultados(r: dict) -> pd.DataFrame:
    """Una fila por alternativa con puntaje AHP, posiciones y distancias de compromiso."""
    t = pd.DataFrame({"puntaje_AHP": r["ahp"]["puntaje"]})
    t = t.join(r["comparacion"].add_prefix("pos_"))
    t = t.join(r["distancias"].add_prefix("dist_"))
    t["dominada"] = [a in r["dominancia"]["dominadas"] for a in t.index]
    t.index.name = "alternativa"
    return t.sort_values("pos_AHP")


def tabla_ideal(r: dict) -> pd.DataFrame:
    return pd.DataFrame({"ideal": r["ideal"], "anti_ideal": r["anti_ideal"],
                         "peso_compromiso": r["pesos_compromiso"]})


def a_csv(r: dict) -> bytes:
    return tabla_resultados(r).round(6).to_csv(encoding="utf-8-sig").encode("utf-8-sig")


def a_excel(modelo: dict, r: dict) -> bytes:
    """Libro de Excel con datos, pesos, consistencia, rankings, compromiso y sensibilidad."""
    hojas = {
        "Resultados": tabla_resultados(r).round(6),
        "Datos": r["datos"],
        "Pesos": r["tabla_nodos"].round(6).set_index("nodo"),
        "Consistencia": r["consistencias"].round(6).set_index("nodo"),
        "AHP normalizada": r["ahp"]["M"].round(6),
        "AHP contribucion": r["ahp"]["contribucion"].round(6),
        "Ideal y pesos": tabla_ideal(r),
        "Distancias norm": r["dist_normalizadas"].round(6),
        "Distancias": r["distancias"].round(6),
        "Comparacion": r["comparacion"],
        "Montecarlo": r["montecarlo"].round(6),
    }
    dom = r["dominancia"]
    hojas["Dominancia"] = pd.DataFrame({"alternativa": list(dom["dominada_por"]) or ["(ninguna)"],
                                        "dominada_por": [", ".join(v) for v in dom["dominada_por"].values()]
                                        or ["—"]}).set_index("alternativa")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xl:
        for nombre, df in hojas.items():
            df.to_excel(xl, sheet_name=nombre[:31])
            ws = xl.sheets[nombre[:31]]
            for col in ws.columns:
                ancho = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(10, ancho + 2), 40)
    return buf.getvalue()


# --------------------------------------------------------------------------------------
# Reporte HTML
# --------------------------------------------------------------------------------------
def _tabla_html(df: pd.DataFrame, dec: int = 4) -> str:
    return df.round(dec).to_html(classes="t", border=0, na_rep="—")


def a_html(modelo: dict, r: dict) -> str:
    """Reporte autocontenido (tablas + gráficos incrustados). Se puede imprimir como PDF desde el navegador."""
    def img(nombre, png):
        return (f'<figure><img alt="{html.escape(nombre)}" '
                f'src="data:image/png;base64,{base64.b64encode(png).decode()}"></figure>')

    graf = todos_los_graficos(r)
    ganador = r["ahp"]["ranking"].index[0]
    cc = r["conjunto_compromiso"]
    mejores = "; ".join(f"{m}: {', '.join(a)}" for m, a in cc["mejor_por_metrica"].items())
    dom = r["dominancia"]
    dom_txt = ("Ninguna alternativa es dominada." if not dom["dominadas"] else
               "; ".join(f"{a} es dominada por {', '.join(q)}" for a, q in dom["dominada_por"].items()))
    avisos = "".join(f"<li>{html.escape(a)}</li>" for a in r["avisos"]) or "<li>Sin avisos.</li>"
    meta = html.escape(modelo["nombre"])
    return f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><title>Reporte - {meta}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body{{font-family:system-ui,Segoe UI,Arial,sans-serif;max-width:960px;margin:2rem auto;padding:0 1rem;color:#1f2430;line-height:1.5}}
 h1{{margin-bottom:.2rem}} h2{{margin-top:2rem;border-bottom:1px solid #d9dde3;padding-bottom:.2rem}}
 .t{{border-collapse:collapse;font-size:.88rem;margin:.6rem 0;display:block;overflow-x:auto}}
 .t th,.t td{{padding:.3rem .6rem;border-bottom:1px solid #e6e8ec;text-align:right}}
 .t th:first-child,.t td:first-child{{text-align:left}} .t thead th{{background:#f1f3f6}}
 figure{{margin:1rem 0}} img{{max-width:100%;height:auto}} .nota{{color:#5b6270;font-size:.9rem}}
 @media print{{body{{margin:0}} h2{{break-after:avoid}} figure{{break-inside:avoid}}}}
</style></head><body>
<h1>{meta}</h1>
<p class="nota">Generado el {datetime.now():%Y-%m-%d %H:%M} · {len(r['datos'])} alternativas × {r['datos'].shape[1]} criterios</p>
<p>{html.escape(modelo.get('descripcion', ''))}</p>
<h2>Resumen</h2>
<ul><li><b>Mejor alternativa según AHP:</b> {html.escape(str(ganador))} (puntaje {r['ahp']['ranking'].iloc[0, 0]:.4f}).</li>
<li><b>Mejor por métrica de compromiso:</b> {html.escape(mejores)}.</li>
<li><b>Conjunto compromiso:</b> {html.escape(', '.join(cc['conjunto']))}.</li>
<li><b>Dominancia:</b> {html.escape(dom_txt)}</li></ul>
<h3>Avisos</h3><ul>{avisos}</ul>
<h2>Datos del problema</h2>{_tabla_html(r['datos'], 6)}
<p class="nota">Sentidos: {', '.join(f'{c} ({s})' for c, s in zip(r['datos'].columns, r['sentidos']))}</p>
<h2>AHP</h2>
<h3>Pesos y consistencia</h3>{_tabla_html(r['tabla_nodos'].set_index('nodo'))}{_tabla_html(r['consistencias'].set_index('nodo'))}
{img('pesos', graf['pesos_globales.png'])}
<h3>Ranking</h3>{_tabla_html(r['ahp']['ranking'])}{img('ranking', graf['ranking_ahp.png'])}{img('contribución', graf['contribucion_criterios.png'])}
<h2>Programación de compromiso</h2>
<h3>Ideal, anti-ideal y pesos</h3>{_tabla_html(tabla_ideal(r))}
<h3>Distancias al ideal</h3>{_tabla_html(r['distancias'])}
<h3>AHP vs. compromiso</h3>{_tabla_html(r['comparacion'], 0)}{img('comparación', graf['comparacion_rankings.png'])}
<h2>Sensibilidad (Montecarlo de pesos)</h2>{_tabla_html(r['montecarlo'])}{img('montecarlo', graf['sensibilidad_montecarlo.png'])}
</body></html>"""
