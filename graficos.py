"""graficos.py - Figuras interactivas (Plotly) para la interfaz web."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import motor

AZUL, ROJO, GRIS = "#3b6ea5", "#d1495b", "#8a8f98"
PALETA = px.colors.qualitative.Safe + px.colors.qualitative.Set2     # hasta ~19 criterios


def _base(fig, alto=None, titulo=None):
    fig.update_layout(title=titulo, margin=dict(l=10, r=10, t=50 if titulo else 20, b=10),
                      legend=dict(orientation="h", y=-0.15), height=alto)
    return fig


def _alto(n, por_fila=34, minimo=260):
    return max(minimo, por_fila * n + 120)


def fig_pesos(r: dict) -> go.Figure:
    p = r["pesos_globales"]
    fig = go.Figure(go.Bar(x=p.index, y=p.values, marker_color=AZUL, text=[f"{v:.3f}" for v in p.values],
                           textposition="outside", hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
    fig.update_yaxes(title="Peso global", range=[0, max(p.values) * 1.2])
    return _base(fig, 330, "Pesos globales de los criterios")


def fig_ranking(r: dict) -> go.Figure:
    rk = r["ahp"]["ranking"].iloc[::-1]
    colores = [ROJO if pos == 1 else AZUL for pos in rk["posicion"]]
    fig = go.Figure(go.Bar(y=rk.index, x=rk["puntaje"], orientation="h", marker_color=colores,
                           text=[f"{v:.4f}" for v in rk["puntaje"]], textposition="outside",
                           hovertemplate="%{y}: %{x:.4f}<extra></extra>"))
    fig.update_xaxes(title="Puntaje AHP", range=[0, rk["puntaje"].max() * 1.18])
    return _base(fig, _alto(len(rk)), "Ranking AHP (en rojo, la mejor)")


def fig_contribucion(r: dict) -> go.Figure:
    c = r["ahp"]["contribucion"].loc[r["ahp"]["ranking"].index[::-1]]
    fig = go.Figure()
    for k, crit in enumerate(c.columns):
        fig.add_trace(go.Bar(y=c.index, x=c[crit], name=crit, orientation="h", marker_color=PALETA[k % len(PALETA)],
                             hovertemplate="%{y} · " + crit + ": %{x:.4f}<extra></extra>"))
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Puntaje AHP = suma de contribuciones (peso × valor normalizado)")
    return _base(fig, _alto(len(c), 38, 300), "Contribución de cada criterio al puntaje")


def fig_camino_valor(r: dict) -> go.Figure:
    """Valor de cada alternativa en cada criterio, de 0 (peor) a 1 (mejor): el «camino de valor» del curso."""
    valor = 1.0 - motor.distancias_normalizadas(r["datos"], r["sentidos"], "lineal")
    fig = go.Figure()
    for k, alt in enumerate(valor.index):
        fig.add_trace(go.Scatter(x=list(valor.columns), y=valor.loc[alt], mode="lines+markers", name=str(alt),
                                 line=dict(color=PALETA[k % len(PALETA)], width=2)))
    fig.update_yaxes(title="Valor (0 = peor, 1 = mejor)", range=[-0.05, 1.05])
    return _base(fig, 380, "Camino de valor de las alternativas")


def fig_distancias(r: dict) -> go.Figure:
    d = r["distancias"]
    cols = list(d.columns)
    fig = make_subplots(rows=1, cols=len(cols), shared_yaxes=True, subplot_titles=cols, horizontal_spacing=0.03)
    orden = d[cols[0]].sort_values(ascending=False).index          # mejor L1 arriba
    for k, m in enumerate(cols, start=1):
        v = d.loc[orden, m]
        colores = [ROJO if x <= d[m].min() + 1e-12 else AZUL for x in v]
        fig.add_trace(go.Bar(y=v.index, x=v.values, orientation="h", marker_color=colores, showlegend=False,
                             hovertemplate="%{y}: %{x:.4f}<extra>" + m + "</extra>"), row=1, col=k)
    fig.update_xaxes(rangemode="tozero")
    return _base(fig, _alto(len(d)), "Distancia al ideal por métrica (en rojo, la menor)")


def fig_sensibilidad_peso(M: pd.DataFrame, pesos, k: int, t_actual: float, cruces: pd.DataFrame) -> go.Figure:
    """Puntaje de cada alternativa en función del peso del criterio k (los demás se reajustan)."""
    Mv = M.values
    ts = np.linspace(0, 1, 101)
    S = np.array([Mv @ motor.reajustar_pesos(pesos, k, t) for t in ts])
    fig = go.Figure()
    for j, alt in enumerate(M.index):
        fig.add_trace(go.Scatter(x=ts, y=S[:, j], mode="lines", name=str(alt),
                                 line=dict(color=PALETA[j % len(PALETA)], width=2)))
    for t in cruces.loc[cruces["cambia_primero"], "peso_critico"]:
        fig.add_vline(x=t, line_dash="dot", line_color=GRIS)
    fig.add_vline(x=t_actual, line_color=ROJO, line_width=2)
    fig.update_xaxes(title=f"Peso del criterio «{M.columns[k]}»", range=[0, 1])
    fig.update_yaxes(title="Puntaje AHP")
    fig.add_annotation(text="línea roja: peso actual · punteadas: cambia el primer lugar", xref="paper", yref="paper",
                       x=0, y=1.0, yanchor="bottom", showarrow=False, font=dict(size=11, color=GRIS))
    return _base(fig, 400, "Puntaje de cada alternativa según el peso del criterio")


def fig_puntajes(punt: pd.Series) -> go.Figure:
    p = punt.sort_values()
    colores = [ROJO if v == p.max() else AZUL for v in p.values]
    fig = go.Figure(go.Bar(y=p.index, x=p.values, orientation="h", marker_color=colores,
                           text=[f"{v:.4f}" for v in p.values], textposition="outside"))
    fig.update_xaxes(range=[0, max(p.max() * 1.18, 1e-9)], title="Puntaje AHP")
    return _base(fig, _alto(len(p)), "Ranking con el peso ajustado")


def fig_montecarlo(resumen: pd.DataFrame) -> go.Figure:
    p = resumen["prob_primero"].iloc[::-1] * 100
    fig = go.Figure(go.Bar(y=p.index, x=p.values, orientation="h", marker_color=AZUL,
                           text=[f"{v:.1f} %" for v in p.values], textposition="outside"))
    fig.update_xaxes(title="% de simulaciones en que queda de primera", range=[0, max(100, p.max() * 1.1)])
    return _base(fig, _alto(len(p)), "Probabilidad de quedar de primera")


def fig_posiciones(dist: pd.DataFrame) -> go.Figure:
    z = dist.values * 100
    fig = go.Figure(go.Heatmap(z=z, x=list(dist.columns), y=list(dist.index), colorscale="Blues",
                               text=np.round(z, 1), texttemplate="%{text}", colorbar=dict(title="%"),
                               hovertemplate="%{y} en posición %{x}: %{z:.1f} %<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    return _base(fig, _alto(len(dist)), "Distribución de posiciones (% de simulaciones)")


def fig_arbol_dot(raiz: dict, alternativas=None) -> str:
    """Árbol de la jerarquía en lenguaje DOT (lo dibuja st.graphviz_chart en el navegador).

    Si se pasan las alternativas, se dibuja el último nivel: un nodo con las alternativas al que llegan
    todos los criterios de último nivel (cada criterio valora a todas las alternativas).
    """
    lineas = ["digraph G {", "rankdir=TB;", 'node [shape=box, style="rounded,filled", fontname="Helvetica", '
              'fontsize=11, fillcolor="#eef2f7", color="#8a8f98"];', 'edge [color="#8a8f98"];']

    def esc(s):
        return str(s).replace('"', "'")

    def rec(nodo, nivel):
        if nivel == 0:
            lineas.append(f'"{esc(nodo["nombre"])}" [fillcolor="#3b6ea5", fontcolor="white"];')
        elif not nodo["hijos"]:
            lineas.append(f'"{esc(nodo["nombre"])}" [fillcolor="#ffffff"];')
        for h in nodo["hijos"]:
            lineas.append(f'"{esc(nodo["nombre"])}" -> "{esc(h["nombre"])}";')
            rec(h, nivel + 1)

    rec(raiz, 0)
    if alternativas:
        nombres = [esc(a) for a in alternativas]
        etiqueta = "\\n".join(nombres[:12]) + (f"\\n… (+{len(nombres) - 12} más)" if len(nombres) > 12 else "")
        lineas.append(f'"__alternativas__" [label="Alternativas\\n{etiqueta}", shape=box, style="filled", '
                      'fillcolor="#fdf1e3", color="#d9a066"];')
        for hoja in motor.hojas(raiz):
            lineas.append(f'"{esc(hoja)}" -> "__alternativas__" [style=dashed];')
    lineas.append("}")
    return "\n".join(lineas)
