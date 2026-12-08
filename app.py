"""
app.py - Interfaz web (Streamlit) de la herramienta de decisión multicriterio.

Flujo: 1 Datos -> 2 Jerarquía AHP -> 3 Configurar -> 4 Resolver y resultados
       -> 5 Sensibilidad -> 6 Exportar.   (Toda la matemática vive en motor.py)

Ejecutar en local:  streamlit run app.py
"""
import hashlib
import io
import re
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

import graficos as gr
import modelo as mod
import motor
import reportes

st.set_page_config(page_title="Decisión multicriterio: AHP y compromiso", page_icon="⚖️", layout="wide")

PALABRAS = {2: "leve", 3: "moderada", 4: "mod.-fuerte", 5: "fuerte", 6: "fuerte-muy f.",
            7: "muy fuerte", 8: "muy f.-extrema", 9: "extrema"}
NOMBRE_SENTIDO = {"max": "Maximizar", "min": "Minimizar"}
SENTIDO_DE = {v: k for k, v in NOMBRE_SENTIDO.items()}
MODOS_MC = {"dirichlet_uniforme": "Uniforme sobre todos los pesos posibles (Dirichlet)",
            "u01": "Cada peso ~ U(0,1) y luego se normaliza (como en el taller)",
            "dirichlet_base": "Cerca de los pesos actuales (perturbación)"}


# --------------------------------------------------------------------------------------
# Estado y utilidades
# --------------------------------------------------------------------------------------
def iniciar_estado():
    if "modelo" not in st.session_state:
        ejemplos = mod.listar_ejemplos()
        nombre = next((n for n in ejemplos if "Carro" in n), next(iter(ejemplos)))
        st.session_state.modelo = mod.cargar_ejemplo(ejemplos[nombre])
        st.session_state.ver = 0
        st.session_state.up_n = 0
        st.session_state.flash = None


def reemplazar_modelo(m: dict, mensaje: str):
    """Instala un modelo nuevo y reinicia los editores (las claves cambian con `ver`)."""
    st.session_state.modelo = m
    st.session_state.ver += 1
    for k in [k for k in st.session_state if str(k).startswith("base_")]:
        del st.session_state[k]
    st.session_state.pop("export", None)
    st.session_state.flash = mensaje


def editor_estable(clave: str, construir_base, **kw):
    """data_editor cuya tabla base no cambia mientras la clave sea la misma.

    Streamlit guarda las ediciones como diferencias respecto a la tabla de entrada; si esa
    tabla cambiara en cada ejecución, las diferencias se aplicarían dos veces. Por eso la
    base se congela en session_state y solo se reconstruye cuando cambia la clave.
    """
    kb = f"base_{clave}"
    if kb not in st.session_state:
        st.session_state[kb] = construir_base()
    return st.data_editor(st.session_state[kb], key=clave, **kw)


def firma(*partes) -> str:
    return hashlib.md5(repr(partes).encode()).hexdigest()[:8]


def nombre_archivo(m: dict) -> str:
    base = re.sub(r"[^\w\- ]+", "", m["nombre"], flags=re.UNICODE).strip().replace(" ", "_")
    return base or "modelo"


def sliders_comparacion(prefijo: str, nombres: list, A0=None):
    """Una fila por par (i<j) con un deslizador de la escala de Saaty. Devuelve (matriz, hubo_cambios)."""
    juicios, hay_cambio = {}, A0 is not None
    st.caption("Mueva el deslizador hacia el elemento que considere **más importante** (izquierda o derecha). "
               "El centro significa igual importancia. La matriz recíproca se completa sola.")
    for i in range(len(nombres)):
        for j in range(i + 1, len(nombres)):
            c1, c2, c3 = st.columns([2, 5, 2], vertical_alignment="center")
            c1.markdown(f"<div style='text-align:right'><b>{nombres[i]}</b></div>", unsafe_allow_html=True)
            nivel0 = motor.nivel_desde_valor(A0[i, j]) if A0 is not None else 0

            def fmt(n):
                if n == 0:
                    return "1 · igual"
                return f"◀ {n + 1} · {PALABRAS[n + 1]}" if n > 0 else f"{-n + 1} · {PALABRAS[-n + 1]} ▶"

            n = c2.select_slider(f"{nombres[i]} vs {nombres[j]}", options=list(range(8, -9, -1)), value=nivel0,
                                 format_func=fmt, key=f"{prefijo}_{i}_{j}", label_visibility="collapsed",
                                 help="Escala de Saaty: 1 igual, 3 moderada, 5 fuerte, 7 muy fuerte, 9 extrema "
                                      "(2, 4, 6, 8 son valores intermedios).")
            c3.markdown(f"**{nombres[j]}**")
            juicios[(i, j)] = motor.valor_desde_nivel(n)
            hay_cambio = hay_cambio or n != 0
    return motor.matriz_desde_juicios(len(nombres), juicios), hay_cambio


def mostrar_consistencia(A, nombres, metodo):
    """Pesos, λmax, IC, RC y los juicios a revisar de una matriz de comparaciones."""
    c = motor.consistencia(A, metodo)
    filas = {"Prioridad (método elegido)": c["pesos"],
             "Vector propio": motor.prioridades_vector_propio(A)[0],
             "Media geométrica": motor.prioridades_media_geometrica(A)[0]}
    st.dataframe(pd.DataFrame(filas, index=nombres).round(4), width="stretch")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("λ máx", f"{c['lambda_max']:.4f}", help="Valor propio máximo de la matriz. Es igual a n si es perfectamente consistente.")
    m2.metric("IC", f"{c['IC']:.4f}", help="Índice de consistencia = (λmáx − n) / (n − 1).")
    m3.metric("RI", f"{c['RI']:.2f}", help="Índice aleatorio de Saaty para este tamaño de matriz.")
    m4.metric("RC", f"{c['RC']:.4f}", help="Razón de consistencia = IC / RI. Se acepta si es ≤ 0,10.")
    if c["n"] <= 2:
        st.info("Con 2 elementos la comparación siempre es consistente (RC = 0).")
    elif c["consistente"]:
        st.success(f"RC = {c['RC']:.3f} ≤ 0,10: los juicios son aceptablemente consistentes.")
    else:
        st.warning(f"RC = {c['RC']:.3f} > 0,10: hay inconsistencia. Revise primero estos juicios:")
        malos = motor.juicios_inconsistentes(A, nombres, top=3, metodo=metodo)
        malos = malos[["elemento_i", "elemento_j", "juicio_actual", "juicio_consistente"]]
        malos.columns = ["Elemento A", "Elemento B", "Juicio actual (A vs B)", "Valor consistente con el resto"]
        st.dataframe(malos.round(3), hide_index=True, width="stretch")


# --------------------------------------------------------------------------------------
# Barra lateral
# --------------------------------------------------------------------------------------
def barra_lateral(m: dict, errores: list):
    ver = st.session_state.ver
    with st.sidebar:
        st.title("⚖️ Decisión multicriterio")
        st.caption("AHP y programación de compromiso para problemas discretos")
        st.markdown(f"**Modelo actual:** {m['nombre']}")
        if errores:
            for e in errores:
                st.error(e, icon="⚠️")
        else:
            st.success("Modelo válido", icon="✅")
        st.divider()
        st.subheader("Archivo del modelo")
        ejemplos = mod.listar_ejemplos()
        nombres_ej = list(ejemplos)
        elegido = st.selectbox("Cargar un ejemplo", nombres_ej, key=f"ej_{ver}",
                               index=nombres_ej.index(m["nombre"]) if m["nombre"] in nombres_ej else 0,
                               help="Modelos listos: incluyen los casos de los talleres del curso.")
        if st.button("Cargar ejemplo", key=f"btn_ej_{ver}"):
            reemplazar_modelo(mod.cargar_ejemplo(ejemplos[elegido]), f"Ejemplo «{elegido}» cargado.")
            st.rerun()
        archivo = st.file_uploader("Abrir un modelo guardado (.json)", type=["json"], key=f"abrir_{st.session_state.up_n}",
                                   help="Archivo creado con «Guardar modelo».")
        if archivo is not None:
            try:
                nuevo = mod.desde_json(archivo.getvalue())
            except ValueError as e:
                st.error(str(e))
            else:
                st.session_state.up_n += 1
                reemplazar_modelo(nuevo, f"Modelo «{nuevo['nombre']}» abierto.")
                st.rerun()
        if st.button("Nuevo modelo vacío", key=f"btn_nuevo_{ver}"):
            reemplazar_modelo(mod.modelo_nuevo(), "Modelo nuevo creado. Edite los datos en la pestaña 1.")
            st.rerun()
        st.download_button("💾 Guardar modelo (.json)", mod.a_json(m), file_name=f"{nombre_archivo(m)}.json",
                           mime="application/json", help="Guarda datos, jerarquía, juicios y configuración.")
        st.divider()
        st.caption("Licencia MIT · Software libre. Ver pestaña «Ayuda» para créditos y glosario.")


# --------------------------------------------------------------------------------------
# 1. Datos
# --------------------------------------------------------------------------------------
def tab_datos(m: dict):
    ver = st.session_state.ver
    st.subheader("Definir el problema")
    c1, c2 = st.columns([1, 2])
    m["nombre"] = c1.text_input("Nombre del modelo", m["nombre"], key=f"nombre_{ver}")
    m["descripcion"] = c2.text_input("Descripción (opcional)", m["descripcion"], key=f"desc_{ver}")

    with st.expander("Importar la matriz de decisión desde CSV o Excel"):
        st.markdown("Formato: **fila 1** = nombres de criterios; **columna A** = nombres de alternativas. "
                    "Opcional: una fila con «Sentido» (max/min) y otra con «Unidad» en la columna A. "
                    "Se aceptan decimales con coma o punto.")
        f = st.file_uploader("Archivo .csv o .xlsx", type=["csv", "xlsx", "xls", "txt"], key=f"imp_{ver}")
        if f is not None:
            try:
                alts, crits, datos, avisos = mod.importar_tabla(mod.leer_archivo_tabla(f.name, f.getvalue()))
            except ValueError as e:
                st.error(str(e))
            else:
                st.dataframe(datos, width="stretch")
                for a in avisos:
                    st.warning(a)
                if st.button("Usar estos datos (reinicia jerarquía y juicios)", key=f"usar_imp_{ver}"):
                    nuevo = mod.desde_json(mod.a_json(m))
                    nuevo["meta"] = "Meta" if "Meta" not in [c["nombre"] for c in crits] else "Meta del problema"   
                    mod.aplicar_importacion(nuevo, alts, crits, datos)
                    nuevo["nombre"], nuevo["descripcion"] = Path(f.name).stem, ""   
                    reemplazar_modelo(nuevo, f"Se importaron {len(alts)} alternativas y {len(crits)} criterios.")
                    st.rerun()

    st.markdown("##### Criterios")
    st.caption("Agregue o elimine filas con los controles de la tabla. «Sentido» indica si el criterio se "
               "maximiza (más es mejor) o se minimiza (menos es mejor, p. ej. el precio).")
    base_crit = lambda: pd.DataFrame({"Criterio": [c["nombre"] for c in m["criterios"]],
                                      "Unidad": [c["unidad"] for c in m["criterios"]],
                                      "Sentido": [NOMBRE_SENTIDO[c["sentido"]] for c in m["criterios"]]})
    ed = editor_estable(f"crit_{ver}", base_crit, num_rows="dynamic", hide_index=True, width="stretch",
                        column_config={"Criterio": st.column_config.TextColumn(required=True),
                                       "Unidad": st.column_config.TextColumn(help="Opcional, solo informativa."),
                                       "Sentido": st.column_config.SelectboxColumn(options=list(SENTIDO_DE), required=True)})
    completos = ed.dropna(subset=["Criterio", "Sentido"])
    if len(completos) != len(ed):
        st.info("Complete el nombre y el sentido de la nueva fila para que se aplique.")
    nuevos = [{"nombre": str(r.Criterio).strip(), "unidad": "" if pd.isna(r.Unidad) else str(r.Unidad),
               "sentido": SENTIDO_DE[r.Sentido]} for r in completos.itertuples()]
    if nuevos != m["criterios"] and len(completos) == len(ed):
        try:
            mod.actualizar_criterios(m, nuevos)
        except ValueError as e:
            st.error(str(e))

    st.markdown("##### Matriz de decisión (alternativas × criterios)")
    st.caption("Escriba los valores en las unidades naturales (el precio en positivo; el sentido «Minimizar» "
               "se encarga del resto). Se pueden agregar o quitar alternativas.")
    nombres = [c["nombre"] for c in m["criterios"]]
    if len(set(nombres)) != len(nombres) or any(not n.strip() for n in nombres):
        st.error("Corrija los nombres de los criterios (vacíos o repetidos) para editar la matriz.")
        return
    base_datos = lambda: pd.DataFrame(m["datos"], columns=nombres).assign(Alternativa=m["alternativas"])[["Alternativa"] + nombres]
    cfg_cols = {"Alternativa": st.column_config.TextColumn(required=True)}
    for c in m["criterios"]:
        etiqueta = f"{c['nombre']} {'↑' if c['sentido'] == 'max' else '↓'}" + (f" [{c['unidad']}]" if c["unidad"] else "")
        cfg_cols[c["nombre"]] = st.column_config.NumberColumn(etiqueta, format="%g", required=False,
                                                              help="↑ maximizar · ↓ minimizar")
    ed2 = editor_estable(f"datos_{ver}_{firma(nombres)}", base_datos, num_rows="dynamic", hide_index=True,
                         width="stretch", column_config=cfg_cols)
    m["alternativas"] = ["" if pd.isna(a) else str(a).strip() for a in ed2["Alternativa"]]
    m["datos"] = [[None if pd.isna(v) else float(v) for v in fila] for fila in ed2[nombres].to_numpy()]
    mod.sincronizar_jerarquia(m)
    st.caption(f"{len(m['alternativas'])} alternativas × {len(m['criterios'])} criterios "
               "(sin límite práctico: probado con 10 × 8 y más).")


# --------------------------------------------------------------------------------------
# 2. Jerarquía y juicios
# --------------------------------------------------------------------------------------
def tab_jerarquia(m: dict):
    ver = st.session_state.ver
    st.subheader("Construir la jerarquía AHP")
    st.caption("Meta → grupos (subcriterios, opcionales y de varios niveles) → criterios de la matriz. "
               "Los criterios de un mismo nivel deben ser independientes entre sí.")
    nueva_meta = st.text_input("Meta del problema", m["meta"], key=f"meta_{ver}",
                               help="Objetivo global de la decisión; es la raíz del árbol.")
    if nueva_meta != m["meta"]:
        try:
            mod.renombrar_meta(m, nueva_meta)
        except ValueError as e:
            st.error(str(e))

    nombres_crit = [c["nombre"] for c in m["criterios"]]
    nombres_grupos = [g["nombre"] for g in m["grupos"]]
    opciones = [m["meta"]] + nombres_grupos
    izq, der = st.columns(2)
    with izq:
        st.markdown("**Grupos (subcriterios)**")
        base_g = lambda: pd.DataFrame({"Grupo": pd.Series(nombres_grupos, dtype="object"),
                                       "Padre": pd.Series([g["padre"] for g in m["grupos"]], dtype="object")})
        eg = editor_estable(f"grupos_{ver}_{firma(m['meta'], nombres_grupos, nombres_crit)}", base_g,
                            num_rows="dynamic", hide_index=True, width="stretch",
                            column_config={"Grupo": st.column_config.TextColumn(required=True),
                                           "Padre": st.column_config.SelectboxColumn(options=opciones, required=True)})
        completos = eg.dropna(subset=["Grupo", "Padre"])
        if len(completos) != len(eg):
            st.info("Complete nombre y padre de la nueva fila.")
        else:
            nuevos = [{"nombre": str(r.Grupo).strip(), "padre": r.Padre} for r in completos.itertuples()]
            if nuevos != m["grupos"]:
                try:
                    mod.actualizar_grupos(m, nuevos)
                except ValueError as e:
                    st.error(str(e))
    with der:
        st.markdown("**¿De quién cuelga cada criterio?**")
        base_p = lambda: pd.DataFrame({"Criterio": nombres_crit,
                                       "Padre": [m["padres_criterios"][c] for c in nombres_crit]})
        ep = editor_estable(f"padres_{ver}_{firma(m['meta'], nombres_grupos, nombres_crit)}", base_p, hide_index=True,
                            width="stretch",
                            column_config={"Criterio": st.column_config.TextColumn(disabled=True),
                                           "Padre": st.column_config.SelectboxColumn(options=opciones, required=True)})
        nuevos_padres = dict(zip(ep["Criterio"], ep["Padre"]))
        if all(isinstance(p, str) for p in nuevos_padres.values()) and nuevos_padres != m["padres_criterios"]:
            mod.actualizar_padres_criterios(m, nuevos_padres)

    try:
        raiz = mod.construir_raiz(m)
    except ValueError as e:
        st.error(str(e))
        return
    st.graphviz_chart(gr.fig_arbol_dot(raiz, m["alternativas"]), width="stretch")
    if len(motor.nodos_internos(raiz)) < 2:
        st.info("Ahora la jerarquía tiene un solo nivel de criterios. Para dos niveles o más, cree grupos en la "
                "tabla de la izquierda y cuelgue los criterios de ellos.")

    st.divider()
    st.subheader("Comparaciones pareadas")
    with st.expander("Decisores (AHP grupal)"):
        st.caption("Con varios decisores, las matrices se agregan por **media geométrica** (ponderada por el peso "
                   "de cada decisor), que conserva la reciprocidad.")
        for d in list(m["decisores"]):
            c1, c2, c3 = st.columns([3, 2, 1], vertical_alignment="bottom")
            c1.markdown(f"**{d}**")
            m["pesos_decisores"][d] = c2.number_input(f"Peso de {d}", 0.0, 100.0, float(m["pesos_decisores"].get(d, 1.0)),
                                                      0.5, key=f"pd_{ver}_{d}", label_visibility="collapsed")
            if len(m["decisores"]) > 1 and c3.button("Quitar", key=f"qd_{ver}_{d}"):
                mod.quitar_decisor(m, d)
                st.rerun()
        c1, c2 = st.columns([3, 1], vertical_alignment="bottom")
        nuevo = c1.text_input("Nombre del nuevo decisor", key=f"nd_{ver}")
        if c2.button("Agregar decisor", key=f"ad_{ver}"):
            try:
                mod.agregar_decisor(m, nuevo)
                st.rerun()
            except ValueError as e:
                st.error(str(e))

    internos = motor.nodos_internos(raiz)
    nodo_nombre = st.selectbox("Nodo cuyos hijos se van a comparar", [n["nombre"] for n in internos],
                               key=f"nodo_{ver}", help="Cada nodo con hijos tiene su propia matriz de comparaciones.")
    nodo = next(n for n in internos if n["nombre"] == nodo_nombre)
    hijos = [h["nombre"] for h in nodo["hijos"]]
    decisor = st.selectbox("Decisor", m["decisores"], key=f"dec_{ver}") if len(m["decisores"]) > 1 else m["decisores"][0]
    metodo = m["config"]["metodo_pesos"]
    if len(hijos) == 1:
        st.info(f"«{nodo_nombre}» tiene un solo hijo: su peso local es 1 y no requiere comparaciones.")
    else:
        reg = m["juicios"].get(nodo_nombre)
        A0 = np.array(reg["matrices"][decisor]) if reg and reg["hijos"] == hijos and decisor in reg["matrices"] else None
        A, toco = sliders_comparacion(f"j_{ver}_{nodo_nombre}_{decisor}_{firma(hijos)}", hijos, A0)
        if toco:
            m["juicios"].setdefault(nodo_nombre, {"hijos": hijos, "matrices": {}})
            m["juicios"][nodo_nombre]["hijos"] = hijos
            m["juicios"][nodo_nombre]["matrices"][decisor] = A.tolist()
        st.markdown(f"**Matriz de comparaciones de «{nodo_nombre}»**" + (f" — {decisor}" if len(m["decisores"]) > 1 else ""))
        st.dataframe(pd.DataFrame(A, index=hijos, columns=hijos).round(3), width="stretch")
        mostrar_consistencia(A, hijos, metodo)
        if len(m["decisores"]) > 1:
            try:
                agregada = motor.matriz_de_nodo(nodo, m["juicios"], m["decisores"], m["pesos_decisores"])
                st.markdown("**Matriz agregada de todos los decisores (media geométrica)**")
                st.dataframe(pd.DataFrame(agregada, index=hijos, columns=hijos).round(3), width="stretch")
                mostrar_consistencia(agregada, hijos, metodo)
            except ValueError as e:
                st.error(str(e))

    st.divider()
    st.subheader("Pesos de toda la jerarquía")
    try:
        pesos_g, tabla = motor.pesos_jerarquia(raiz, m["juicios"], metodo, m["decisores"], m["pesos_decisores"])
        cons = motor.consistencias_jerarquia(raiz, m["juicios"], metodo, m["decisores"], m["pesos_decisores"])
    except ValueError as e:
        st.error(str(e))
        return
    t1, t2 = st.columns(2)
    t1.markdown("**Pesos local y global por nodo**")
    t1.dataframe(tabla[["nodo", "padre", "peso_local", "peso_global"]].round(4), hide_index=True, width="stretch")
    t2.markdown("**Consistencia de cada matriz**")
    t2.dataframe(cons.round(4), hide_index=True, width="stretch")
    mal = cons[~cons["consistente"]]
    if len(mal):
        st.warning("RC > 0,10 en: " + ", ".join(mal["nodo"]) + ". Revise los juicios de esos nodos.")


# --------------------------------------------------------------------------------------
# 3. Configurar
# --------------------------------------------------------------------------------------
def tab_configurar(m: dict):
    ver = st.session_state.ver
    cfg = m["config"]
    st.subheader("Configurar los métodos")
    a, b = st.columns(2)
    with a:
        st.markdown("##### AHP")
        op = {"vector_propio": "Vector propio principal (Saaty)", "media_geometrica": "Media geométrica de filas"}
        cfg["metodo_pesos"] = st.selectbox("Cálculo de prioridades", list(op), format_func=op.get, key=f"cfg_mp_{ver}",
                                           index=list(op).index(cfg["metodo_pesos"]),
                                           help="Ambos dan resultados casi iguales cuando los juicios son consistentes.")
        op = {"minmax_suma": "Curso: min-max y luego suma (cada criterio reparte 1)",
              "razon": "Razón: x / Σx (para mínimos, 1/x). Requiere valores > 0"}
        cfg["normalizacion_ahp"] = st.selectbox("Normalización de la matriz de datos", list(op), format_func=op.get,
                                                key=f"cfg_na_{ver}", index=list(op).index(cfg["normalizacion_ahp"]),
                                                help="Convierte cada criterio en prioridades de las alternativas que suman 1.")
    with b:
        st.markdown("##### Programación de compromiso")
        op = {"ahp": "Tomar los pesos globales de AHP", "directo": "Ingresarlos directamente",
              "iguales": "Todos iguales"}
        cfg["fuente_pesos_compromiso"] = st.selectbox("Pesos de los criterios", list(op), format_func=op.get,
                                                      key=f"cfg_fp_{ver}", index=list(op).index(cfg["fuente_pesos_compromiso"]))
        op = {"lineal": "Lineal: (ideal − x) / (ideal − anti-ideal)", "vectorial": "Vectorial: x / ‖x‖",
              "suma": "Por suma: x / Σx"}
        cfg["normalizacion_compromiso"] = st.selectbox("Normalización", list(op), format_func=op.get, key=f"cfg_nc_{ver}",
                                                       index=list(op).index(cfg["normalizacion_compromiso"]),
                                                       help="La lineal lleva cada criterio a [0, 1]. Las otras comparan valores relativos.")
        cfg["p"] = st.number_input("Exponente p de la métrica Lp", 1.0, 50.0, float(cfg["p"]), 0.5, key=f"cfg_p_{ver}",
                                   help="Además de L1, L2 y L∞ se calcula Lp con este valor (p ≥ 1).")

    if cfg["fuente_pesos_compromiso"] == "directo":
        nombres = [c["nombre"] for c in m["criterios"]]
        if not cfg.get("pesos_compromiso") or len(cfg["pesos_compromiso"]) != len(nombres):
            cfg["pesos_compromiso"] = [1.0 / len(nombres)] * len(nombres)
        wv = st.session_state.get("wver", 0)
        base = lambda: pd.DataFrame({"Criterio": nombres, "Peso": cfg["pesos_compromiso"]})
        ed = editor_estable(f"pesosc_{ver}_{wv}_{firma(nombres)}", base, hide_index=True, width="stretch",
                            column_config={"Criterio": st.column_config.TextColumn(disabled=True),
                                           "Peso": st.column_config.NumberColumn(min_value=0.0, max_value=1.0, format="%.4f")})
        pesos = [0.0 if pd.isna(v) else float(v) for v in ed["Peso"]]
        cfg["pesos_compromiso"] = pesos
        s = sum(pesos)
        c1, c2 = st.columns([3, 1], vertical_alignment="center")
        if abs(s - 1) <= 1e-6:
            c1.success(f"Los pesos suman {s:.4f}.")
        else:
            c1.error(f"Los pesos deben sumar 1 (ahora suman {s:.4f}).")
            if s > 0 and c2.button("Normalizar", key=f"norm_{ver}"):
                cfg["pesos_compromiso"] = list(motor.normalizar_pesos(pesos))
                st.session_state.wver = wv + 1
                st.rerun()

    with st.expander("Evaluar alternativas por comparaciones pareadas (opcional)"):
        st.caption("Por defecto las alternativas se valoran con la matriz de datos. Si para algún criterio no hay "
                   "datos numéricos, puede compararlas de dos en dos. **Atención:** con n alternativas hay "
                   "n(n−1)/2 comparaciones. Solo afecta al AHP; el compromiso siempre usa los datos.")
        crit = st.selectbox("Criterio", [c["nombre"] for c in m["criterios"]], key=f"pa_c_{ver}")
        actual = m["evaluacion_alternativas"].get(crit, "datos")
        modo = st.radio("Origen de la valoración", ["datos", "pareadas"], index=["datos", "pareadas"].index(actual),
                        format_func={"datos": "Datos de la matriz", "pareadas": "Comparaciones pareadas"}.get,
                        horizontal=True, key=f"pa_m_{ver}_{crit}")
        m["evaluacion_alternativas"][crit] = modo
        if modo == "pareadas":
            A0 = m["pareadas_alternativas"].get(crit)
            A0 = np.array(A0) if A0 is not None and len(A0) == len(m["alternativas"]) else None
            A, toco = sliders_comparacion(f"pa_{ver}_{crit}_{firma(m['alternativas'])}", m["alternativas"], A0)
            if toco:
                m["pareadas_alternativas"][crit] = A.tolist()
            mostrar_consistencia(A, m["alternativas"], cfg["metodo_pesos"])


# --------------------------------------------------------------------------------------
# 4. Resultados
# --------------------------------------------------------------------------------------
def tab_resultados(m: dict, r):
    st.subheader("Resolver y ver resultados")
    if r is None:
        st.warning("Corrija los errores del modelo (barra lateral) para ver resultados.")
        return
    for a in r["avisos"]:
        st.warning(a)
    ranking = r["ahp"]["ranking"]
    cc = r["conjunto_compromiso"]
    tarjetas = [("Mejor según AHP", ranking.index[0], f"puntaje {ranking.iloc[0, 0]:.4f}")]
    for metrica, mejores in list(cc["mejor_por_metrica"].items())[:3]:
        tarjetas.append((f"Mejor por {metrica.replace('Linf', 'L∞')}", ", ".join(mejores), "menor distancia al ideal"))
    tarjetas.append(("Alternativas dominadas", str(len(r["dominancia"]["dominadas"])), "no deberían elegirse"))
    for col, (titulo, valor, nota) in zip(st.columns(len(tarjetas)), tarjetas):
        with col, st.container(border=True):
            st.caption(titulo)
            st.markdown(f"#### {valor}")
            st.caption(nota)

    t_dom, t_ahp, t_comp, t_cmp = st.tabs(["Dominancia", "AHP", "Programación de compromiso", "AHP vs. compromiso"])
    with t_dom:
        dom = r["dominancia"]
        st.markdown("Una alternativa A **domina** a B si es al menos igual de buena en todos los criterios y "
                    "estrictamente mejor en alguno. Las dominadas nunca deberían elegirse.")
        if dom["dominadas"]:
            st.error("Dominadas: " + ", ".join(dom["dominadas"]))
            filas = [{"Alternativa dominada": a, "Dominada por": ", ".join(q)} for a, q in dom["dominada_por"].items()]
            st.dataframe(pd.DataFrame(filas), hide_index=True, width="stretch")
        else:
            st.success("Ninguna alternativa es dominada.")
        st.success("No dominadas: " + ", ".join(dom["no_dominadas"]))
        st.plotly_chart(gr.fig_camino_valor(r), width="stretch")
    with t_ahp:
        st.plotly_chart(gr.fig_pesos(r), width="stretch")
        c1, c2 = st.columns(2)
        c1.plotly_chart(gr.fig_ranking(r), width="stretch")
        c2.plotly_chart(gr.fig_contribucion(r), width="stretch")
        st.markdown("**Tabla de ranking**")
        st.dataframe(ranking.round(4).rename(columns={"puntaje": "Puntaje AHP", "posicion": "Posición"}), width="stretch")
        with st.expander("Matriz de datos normalizada (cada criterio suma 1) y contribuciones"):
            st.dataframe(r["ahp"]["M"].round(4), width="stretch")
            st.dataframe(r["ahp"]["contribucion"].round(4), width="stretch")
    with t_comp:
        st.markdown("Se mide qué tan lejos queda cada alternativa del **punto ideal** (el mejor valor de cada "
                    "criterio). L1 suma las distancias ponderadas; L2 es euclidiana; L∞ mira solo la peor; "
                    "Lp generaliza.")
        c1, c2 = st.columns([2, 3])
        c1.markdown("**Ideal, anti-ideal y pesos**")
        c1.dataframe(reportes.tabla_ideal(r).round(4), width="stretch")
        c2.markdown("**Distancia normalizada de cada alternativa a cada criterio** (0 = ideal)")
        c2.dataframe(r["dist_normalizadas"].round(4), width="stretch")
        st.plotly_chart(gr.fig_distancias(r), width="stretch")
        st.dataframe(r["distancias"].round(4), width="stretch")
        st.markdown("**Mejor por métrica:** " + "; ".join(f"{k}: {', '.join(v)}" for k, v in cc["mejor_por_metrica"].items()))
        st.info("**Conjunto compromiso** (mejores en L1, L2 o L∞, los tres puntos prácticos): " + ", ".join(cc["conjunto"])
                + (f". Consenso en todas las métricas: {', '.join(cc['consenso'])}." if cc["consenso"]
                   else ". Ninguna alternativa es la mejor en todas las métricas."))
    with t_cmp:
        st.markdown("Posición de cada alternativa (1 = mejor) según AHP y según cada métrica de compromiso.")
        n = len(r["comparacion"])
        st.dataframe(r["comparacion"].style.background_gradient(cmap="Blues_r", vmin=1, vmax=max(n, 2)),
                     width="stretch")


# --------------------------------------------------------------------------------------
# 5. Sensibilidad
# --------------------------------------------------------------------------------------
def tab_sensibilidad(m: dict, r):
    ver = st.session_state.ver
    st.subheader("Análisis de sensibilidad")
    if r is None:
        st.warning("Corrija los errores del modelo para usar esta pestaña.")
        return
    M = r["ahp"]["M"]
    pesos = r["pesos_globales"].to_numpy()
    st.markdown("##### Variar el peso de un criterio")
    st.caption("Al mover el peso de un criterio, los demás se reajustan en proporción para que la suma siga siendo 1.")
    crit = st.selectbox("Criterio", list(M.columns), key=f"sens_c_{ver}")
    k = list(M.columns).index(crit)
    inicial = float(round(pesos[k], 3))
    t = st.slider("Peso del criterio", 0.0, 1.0, inicial, 0.005, key=f"sens_t_{ver}_{k}_{firma(np.round(pesos, 3).tolist())}",
                  help=f"Peso original: {pesos[k]:.4f}. Los demás pesos se reajustan proporcionalmente.")
    if abs(t - inicial) < 1e-9:          # sin mover el deslizador se usan los pesos originales exactos
        t, w = float(pesos[k]), pesos.copy()
    else:
        w = motor.reajustar_pesos(pesos, k, t)
    punt = pd.Series(M.values @ w, index=M.index)
    c1, c2 = st.columns([2, 3])
    with c1:
        st.plotly_chart(gr.fig_puntajes(punt), width="stretch")
        st.dataframe(pd.DataFrame({"Peso original": pesos, "Peso ajustado": w}, index=M.columns).round(4), width="stretch")
    cruces = motor.puntos_de_cambio(M, pesos, k)
    with c2:
        st.plotly_chart(gr.fig_sensibilidad_peso(M, pesos, k, t, cruces["cruces"]), width="stretch")
    gan = punt.idxmax()
    st.success(f"Con este peso gana **{gan}**.")
    st.markdown("**Pesos en los que cambia el primer lugar:**")
    ints = cruces["intervalos"]
    if len(ints) == 1:
        st.write(f"Para cualquier peso de «{crit}» entre 0 y 1 la mejor alternativa es **{ints[0][2]}**: la decisión es robusta a este criterio.")
    else:
        st.dataframe(pd.DataFrame([{"Desde": a, "Hasta": b, "Mejor alternativa": g} for a, b, g in ints]).round(4),
                     hide_index=True, width="stretch")
    with st.expander("Todos los cruces entre alternativas (cambios de orden en cualquier posición)"):
        if len(cruces["cruces"]):
            st.dataframe(cruces["cruces"].rename(columns={"peso_critico": "Peso crítico", "alt_a": "Alternativa A",
                                                          "alt_b": "Alternativa B", "cambia_primero": "Cambia el primer lugar"}).round(4),
                         hide_index=True, width="stretch")
        else:
            st.write("No hay cruces: el orden no cambia al variar este peso.")

    st.divider()
    st.markdown("##### Simulación de Montecarlo de los pesos")
    st.caption("Se sortean muchos juegos de pesos que suman 1, se recalcula el puntaje y se cuenta cuántas veces "
               "cada alternativa queda de primera. Con la misma semilla el resultado se repite.")
    cfg = m["config"]
    a, b, c = st.columns(3)
    cfg["n_iter"] = a.number_input("Iteraciones", 100, 100000, int(cfg["n_iter"]), 100, key=f"mc_n_{ver}")
    cfg["semilla"] = b.number_input("Semilla aleatoria", 0, 2**31 - 1, int(cfg["semilla"]), key=f"mc_s_{ver}",
                                    help="Fija la secuencia aleatoria para reproducir resultados.")
    cfg["modo_mc"] = c.selectbox("Cómo se sortean los pesos", list(MODOS_MC), format_func=MODOS_MC.get,
                                 index=list(MODOS_MC).index(cfg["modo_mc"]), key=f"mc_m_{ver}")
    if cfg["modo_mc"] == "dirichlet_base":
        cfg["concentracion_mc"] = st.slider("Concentración (más alta = más cerca de los pesos actuales)", 5.0, 500.0,
                                            float(cfg["concentracion_mc"]), 5.0, key=f"mc_k_{ver}")
    try:
        resumen, dist = motor.montecarlo_pesos(M, pesos, int(cfg["n_iter"]), int(cfg["semilla"]), cfg["modo_mc"],
                                               float(cfg["concentracion_mc"]))
    except ValueError as e:
        st.error(str(e))
        return
    d1, d2 = st.columns(2)
    d1.plotly_chart(gr.fig_montecarlo(resumen), width="stretch")
    d2.plotly_chart(gr.fig_posiciones(dist), width="stretch")
    st.dataframe(resumen.rename(columns={"veces_primero": "Veces primera", "prob_primero": "Prob. de ser primera",
                                         "posicion_promedio": "Posición promedio"}).round(4), width="stretch")
    robusta = resumen.index[0]
    st.info(f"La alternativa más robusta es **{robusta}**: queda de primera en {resumen.iloc[0]['prob_primero']:.1%} "
            f"de las {int(cfg['n_iter'])} simulaciones.")


# --------------------------------------------------------------------------------------
# 6. Exportar
# --------------------------------------------------------------------------------------
def tab_exportar(m: dict, r):
    st.subheader("Guardar y exportar")
    st.caption("El modelo se guarda con el botón «Guardar modelo» de la barra lateral. Aquí se exportan los resultados.")
    if r is None:
        st.warning("Corrija los errores del modelo para exportar resultados.")
        return
    h = hashlib.md5(mod.a_json(m).encode()).hexdigest()
    if st.button("Generar archivos de resultados", type="primary"):
        with st.spinner("Generando Excel, CSV, HTML y gráficos…"):
            pngs = reportes.todos_los_graficos(r)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for nombre, datos in pngs.items():
                    z.writestr(nombre, datos)
            st.session_state.export = {"hash": h, "xlsx": reportes.a_excel(m, r), "csv": reportes.a_csv(r),
                                       "html": reportes.a_html(m, r).encode("utf-8"), "zip": buf.getvalue(), "pngs": pngs}
    ex = st.session_state.get("export")
    if not ex:
        st.info("Pulse el botón para preparar las descargas.")
        return
    if ex["hash"] != h:
        st.warning("El modelo cambió después de generar estos archivos. Vuelva a generarlos para actualizarlos.")
    base = nombre_archivo(m)
    a, b, c, d = st.columns(4)
    a.download_button("📊 Excel completo", ex["xlsx"], f"{base}_resultados.xlsx",
                      "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    b.download_button("📄 Tabla CSV", ex["csv"], f"{base}_resultados.csv", "text/csv")
    c.download_button("🌐 Reporte HTML", ex["html"], f"{base}_reporte.html", "text/html",
                      help="Autocontenido. Para PDF: ábralo en el navegador e imprima como PDF.")
    d.download_button("🖼️ Todos los gráficos (ZIP de PNG)", ex["zip"], f"{base}_graficos.zip", "application/zip")
    with st.expander("Vista previa de los gráficos PNG"):
        for nombre, datos in ex["pngs"].items():
            st.image(datos, caption=nombre)


# --------------------------------------------------------------------------------------
# Ayuda
# --------------------------------------------------------------------------------------
def tab_ayuda():
    st.subheader("Ayuda y glosario")
    st.markdown("""
**Flujo de trabajo:** 1) cargue o escriba los datos → 2) arme la jerarquía y haga las comparaciones →
3) configure los métodos → 4) revise resultados → 5) pruebe la sensibilidad → 6) guarde y exporte.
Los resultados se recalculan solos cada vez que cambia algo.
""")
    escala = pd.DataFrame({"Valor": list(motor.ESCALA_SAATY), "Significado": list(motor.ESCALA_SAATY.values())})
    c1, c2 = st.columns([2, 3])
    c1.markdown("**Escala fundamental de Saaty**")
    c1.dataframe(escala, hide_index=True, width="stretch")
    c2.markdown("""
**Glosario**
- **Matriz de decisión:** valores de cada alternativa en cada criterio.
- **Sentido (max/min):** si el criterio mejora al aumentar (beneficio) o al disminuir (costo).
- **AHP (Saaty, 1980):** estructura el problema en una jerarquía, deriva pesos de comparaciones pareadas y
  suma ponderadamente las prioridades de las alternativas.
- **Peso local / global:** local = importancia entre hermanos; global = producto de los pesos locales desde la meta.
- **Vector propio / media geométrica:** dos formas de obtener prioridades de una matriz de comparaciones.
- **λmáx, IC, RC:** λmáx es el valor propio máximo; IC = (λmáx − n)/(n − 1); RC = IC/RI. Se acepta RC ≤ 0,10.
- **Dominancia:** A domina a B si no es peor en ningún criterio y es mejor en alguno.
- **Punto ideal / anti-ideal:** mejor / peor valor de cada criterio entre las alternativas.
- **Programación de compromiso:** elige la alternativa más cercana al ideal según una distancia (L1, L2, L∞, Lp).
- **Conjunto compromiso:** alternativas que son las mejores en al menos una métrica de distancia.
- **Sensibilidad:** qué tanto cambia el ranking si cambian los pesos (deslizador exacto o simulación de Montecarlo).
""")
    st.markdown("""
**Importar datos:** CSV (separador coma o punto y coma) o Excel; fila 1 = criterios, columna A = alternativas;
opcional una fila «Sentido» y otra «Unidad».

**Notas:** los juicios del deslizador usan los valores enteros de Saaty (1–9 y sus recíprocos).
Esta herramienta es software libre (licencia MIT); las bibliotecas usadas (NumPy, pandas, SciPy, Plotly,
Matplotlib, openpyxl y Streamlit) conservan sus propias licencias de código abierto.
""")


# --------------------------------------------------------------------------------------
# Programa principal
# --------------------------------------------------------------------------------------
def main():
    iniciar_estado()
    m = st.session_state.modelo
    if st.session_state.flash:
        st.toast(st.session_state.flash)
        st.session_state.flash = None

    nombres_tabs = ["1 · Datos", "2 · Jerarquía AHP", "3 · Configurar", "4 · Resolver y resultados",
                    "5 · Sensibilidad", "6 · Exportar", "Ayuda"]
    tabs = st.tabs(nombres_tabs)
    with tabs[0]:
        tab_datos(m)
    errores = mod.validar_modelo(m)
    with tabs[1]:
        sin_nombres = any("sin nombre" in e for e in errores)
        if errores:
            st.warning("Primero corrija los datos en la pestaña 1: " + errores[0])
        if not sin_nombres:
            tab_jerarquia(m)
    with tabs[2]:
        tab_configurar(m)
    errores = mod.validar_modelo(m)
    r = None
    if not errores:
        try:
            r = mod.calcular_todo(m)
        except ValueError as e:
            errores = [str(e)]
    barra_lateral(m, errores)
    with tabs[3]:
        if errores and r is None:
            st.error(errores[0])
        tab_resultados(m, r)
    with tabs[4]:
        tab_sensibilidad(m, r)
    with tabs[5]:
        tab_exportar(m, r)
    with tabs[6]:
        tab_ayuda()


main()
