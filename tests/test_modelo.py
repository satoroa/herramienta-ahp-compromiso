"""Pruebas de la capa de modelo: guardar/abrir, importar CSV/Excel, ejemplos y cálculo completo."""
import copy
import io

import numpy as np
import pandas as pd
import pytest

import modelo as mod
import motor
from test_motor import CARROS_NB, compromiso_taller, ahp_taller


def test_ejemplos_incluidos_se_abren_y_calculan():
    ejemplos = mod.listar_ejemplos()
    assert len(ejemplos) >= 2
    for nombre, ruta in ejemplos.items():
        m = mod.cargar_ejemplo(ruta)
        assert mod.validar_modelo(m) == [], nombre
        r = mod.calcular_todo(m)
        assert r["pesos_globales"].sum() == pytest.approx(1.0)
        assert r["ahp"]["puntaje"].sum() == pytest.approx(1.0)
        assert list(r["distancias"].columns)[:3] == ["L1", "L2", "Linf"]


def test_hay_un_ejemplo_del_tamano_minimo_exigido():
    tamanos = [(len(m["alternativas"]), len(m["criterios"]))
               for m in (mod.cargar_ejemplo(r) for r in mod.listar_ejemplos().values())]
    assert any(a >= 10 and c >= 8 for a, c in tamanos)


def ejemplo(nombre_parcial):
    for nombre, ruta in mod.listar_ejemplos().items():
        if nombre_parcial in nombre:
            return mod.cargar_ejemplo(ruta)
    raise AssertionError(nombre_parcial)


def test_ejemplo_carro_coincide_con_notebooks():
    """El modelo de ejemplo reproduce AHP (juicios iguales) y compromiso (pesos iguales) del taller."""
    m = ejemplo("Carro")
    r = mod.calcular_todo(m)
    orden_nb = CARROS_NB.index
    pesos = r["pesos_globales"].reindex(orden_nb).values
    esperado = ahp_taller(CARROS_NB, pesos)
    assert r["ahp"]["puntaje"].values == pytest.approx(esperado.reindex(r["datos"].index).values, abs=1e-12)
    l1, l2, linf = compromiso_taller(CARROS_NB, [1 / 6] * 6)
    assert r["distancias"]["L1"].values == pytest.approx(l1.reindex(r["datos"].index).values, abs=1e-12)
    assert r["distancias"]["Linf"].values == pytest.approx(linf.reindex(r["datos"].index).values, abs=1e-12)


def test_modelo_validacion_ahp_clase_5x5():
    """Modelo de E4: la matriz 5x5 de clase da λmáx ≈ 5,31, IC ≈ 0,08 y RC ≈ 0,07."""
    r = mod.calcular_todo(ejemplo("5x5 de clase"))
    f = r["consistencias"].set_index("nodo").loc["Meta"]
    assert f["lambda_max"] == pytest.approx(5.31, abs=0.01)
    assert f["IC"] == pytest.approx(0.08, abs=0.005) and f["RC"] == pytest.approx(0.07, abs=0.005)
    assert f["consistente"] and r["pesos_globales"].idxmax() == "C2"


def test_modelo_validacion_consistente_rc_cero():
    r = mod.calcular_todo(ejemplo("consistente"))
    f = r["consistencias"].set_index("nodo").loc["Meta"]
    assert f["lambda_max"] == pytest.approx(4.0) and f["IC"] == 0.0 and f["RC"] == 0.0
    assert r["pesos_globales"].values == pytest.approx(np.array([8, 4, 2, 1]) / 15)


def test_modelo_validacion_compromiso_manual():
    """Resultados escritos en la descripción del modelo, calculados a mano."""
    r = mod.calcular_todo(ejemplo("cálculo manual"))
    d = r["distancias"]
    assert d["L1"].tolist() == pytest.approx([0.4, 0.5, 0.6])
    assert d["L2"].tolist() == pytest.approx([0.4, np.sqrt(0.13), 0.6])
    assert d["Linf"].tolist() == pytest.approx([0.4, 0.3, 0.6])
    cc = r["conjunto_compromiso"]
    assert cc["mejor_por_metrica"]["L1"] == ["A"] and cc["mejor_por_metrica"]["L2"] == ["B"]
    assert set(cc["conjunto"]) == {"A", "B"}


def test_modelo_seleccion_personal_reproduce_documento_del_curso():
    """Tablas del documento de la profesora: dominancia, distancias normalizadas y L1/L2/Linf (a 2 decimales)."""
    r = mod.calcular_todo(ejemplo("Selección de personal"))
    assert r["dominancia"]["dominadas"] == ["Felix"]
    d = r["dist_normalizadas"].loc["Alberto"].tolist()
    assert d == pytest.approx([0.25, 0.43, 0.23, 0.83, 1.00], abs=0.01)
    esperado = {"Alberto": (0.53, 0.27, 0.19), "Blanca": (0.51, 0.34, 0.27), "Carlos": (0.25, 0.15, 0.12),
                "Daniel": (0.42, 0.22, 0.15), "Emilia": (0.60, 0.35, 0.31), "Germán": (0.21, 0.11, 0.08),
                "Hilario": (0.46, 0.23, 0.15), "Irene": (0.49, 0.30, 0.27)}
    for alt, (l1, l2, li) in esperado.items():
        fila = r["distancias"].loc[alt]
        assert fila["L1"] == pytest.approx(l1, abs=0.01)
        assert fila["L2"] == pytest.approx(l2, abs=0.01)
        assert fila["Linf"] == pytest.approx(li, abs=0.01)
    assert r["conjunto_compromiso"]["consenso"] == ["Germán"]


def test_ejemplo2_documento_curso_l1_y_l2():
    """Ejemplo 2 del documento (7 alternativas, 7 objetivos): L1 y L2 (= suma de wᵢ²Hᵢ², sin raíz)."""
    H = pd.DataFrame([[.20, .93, .20, .87, .17, .75, 1.0], [.30, .57, .40, .67, .50, 1.0, .60],
                      [.35, .30, .55, .40, .77, .50, .40], [.40, .30, .60, .33, .67, .25, .30],
                      [.55, .17, .50, .53, .33, .0, .50], [.70, .10, .70, .20, .50, .75, .60],
                      [.80, .0, .80, .07, .83, 1.0, .80]], index=range(1, 8))
    w = [100, 60, 20, 40, 30, 30, 80]
    S = sum(w)                                   # la herramienta exige pesos que sumen 1: se reescala
    L = motor.distancias_compromiso(H, [x / S for x in w])
    L["L1"] *= S
    L["L2"] = L["L2"] * S
    assert L["L1"].round(1).tolist() == pytest.approx([222.2, 192.0, 150.1, 134.8, 146.3, 183.5, 217.7], abs=0.3)
    assert (L["L2"] ** 2).tolist() == pytest.approx([11672.94, 6280.88, 3708.61, 3278.50, 5376.49, 8231.25,
                                                      12279.85], rel=0.002)
    assert L["L1"].idxmin() == 4 and L["L2"].idxmin() == 4


def test_arbol_dibuja_las_alternativas():
    import graficos
    m = ejemplo("Carro")
    dot = graficos.fig_arbol_dot(mod.construir_raiz(m), m["alternativas"])
    assert "Alternativas" in dot and "BYD_seal" in dot
    assert dot.count("__alternativas__\" [style=dashed]") == len(m["criterios"])
    assert "Alternativas" not in graficos.fig_arbol_dot(mod.construir_raiz(m))


def test_ejemplo_10x8_ahp_grupal_y_dominancia():
    m = ejemplo("10x8")
    assert len(m["decisores"]) == 2
    r = mod.calcular_todo(m)
    assert r["dominancia"]["dominadas"] == ["Modelo J"]
    # la matriz agregada de la meta es la media geométrica de los dos decisores
    meta = m["juicios"][m["meta"]]["matrices"]
    A1, A2 = (np.array(v) for v in meta.values())
    agregada = motor.agregar_juicios([A1, A2])
    solo1 = copy.deepcopy(m)
    solo1["decisores"] = ["Decisor 1"]
    assert not np.allclose(mod.calcular_todo(solo1)["pesos_globales"], r["pesos_globales"])
    w, _ = motor.prioridades_vector_propio(agregada)
    assert r["tabla_nodos"].query("padre == @m['meta']")["peso_local"].values == pytest.approx(w)


def test_guardar_y_abrir_roundtrip():
    m = ejemplo("10x8")
    m2 = mod.desde_json(mod.a_json(m))
    assert m2["datos"] == m["datos"] and m2["juicios"] == m["juicios"]
    assert mod.calcular_todo(m2)["ahp"]["puntaje"].values == pytest.approx(mod.calcular_todo(m)["ahp"]["puntaje"].values)


def test_abrir_archivos_invalidos():
    with pytest.raises(ValueError, match="dañado"):
        mod.desde_json("{no es json")
    with pytest.raises(ValueError, match="no parece un modelo"):
        mod.desde_json('{"hola": 1}')
    m = mod.modelo_nuevo()
    m["datos"] = [[1, 2]]
    with pytest.raises(ValueError, match="dimensiones"):
        mod.desde_json(mod.a_json(m))


def test_validar_modelo_mensajes():
    m = mod.modelo_nuevo()
    m["datos"][0][0] = None
    assert any("vacías" in e for e in mod.validar_modelo(m))
    m = mod.modelo_nuevo()
    m["config"]["fuente_pesos_compromiso"] = "directo"
    m["config"]["pesos_compromiso"] = [0.5, 0.5, 0.5]
    assert any("sumar 1" in e for e in mod.validar_modelo(m))
    m = mod.modelo_nuevo()
    m["criterios"][1]["nombre"] = m["criterios"][0]["nombre"]
    assert mod.validar_modelo(m)


def test_calcular_todo_rechaza_modelo_invalido():
    m = mod.modelo_nuevo()
    m["config"]["fuente_pesos_compromiso"] = "directo"
    m["config"]["pesos_compromiso"] = [0.9, 0.9, 0.9]
    with pytest.raises(ValueError, match="sumar 1"):
        mod.calcular_todo(m)


def test_sincronizar_descarta_juicios_obsoletos():
    m = ejemplo("Portátiles")
    assert m["meta"] in m["juicios"]
    m["grupos"] = [g for g in m["grupos"] if g["nombre"] != "Economía"]    # desaparece un grupo
    avisos = mod.sincronizar_jerarquia(m)
    assert "Economía" not in m["juicios"]
    assert any("Economía" in a for a in avisos)
    assert mod.validar_modelo(m) == []                                      # y el modelo sigue calculando
    mod.calcular_todo(m)


def test_alerta_rc_alto():
    m = mod.modelo_nuevo(4, 3)
    A = motor.matriz_desde_juicios(3, {(0, 1): 9, (1, 2): 9, (0, 2): 1 / 9})
    hijos = [h["nombre"] for h in motor.construir_jerarquia(m["meta"], [], m["padres_criterios"])["hijos"]]
    m["juicios"][m["meta"]] = {"hijos": hijos, "matrices": {"Decisor 1": A.tolist()}}
    r = mod.calcular_todo(m)
    assert any("RC" in a and "0,10" in a for a in r["avisos"])


# --------------------------------------------------------------------------------------
# Importación CSV / Excel
# --------------------------------------------------------------------------------------
CSV_COMPLETO = (
    "Alternativa;Precio;Autonomía;Seguridad\n"
    "Sentido;min;max;max\n"
    "Unidad;USD;km;puntos\n"
    "Tesla;46500;630;9,5\n"
    "BYD;44000;570;9\n"
    "Kia;48000;540;9,7\n")


def test_importar_csv_con_sentido_unidad_y_coma_decimal():
    tabla = mod.leer_archivo_tabla("datos.csv", CSV_COMPLETO.encode("utf-8"))
    alts, crits, datos, avisos = mod.importar_tabla(tabla)
    assert alts == ["Tesla", "BYD", "Kia"]
    assert [c["sentido"] for c in crits] == ["min", "max", "max"]
    assert [c["unidad"] for c in crits] == ["USD", "km", "puntos"]
    assert datos.loc["Tesla", "Seguridad"] == 9.5
    assert avisos == []


def test_importar_csv_simple_y_latin1():
    texto = "Alt,Costo,Calidad\nA,1,2\nB,3,4\n".replace("Alt", "Alternativa")
    tabla = mod.leer_archivo_tabla("x.csv", texto.encode("latin-1"))
    alts, crits, datos, avisos = mod.importar_tabla(tabla)
    assert datos.shape == (2, 2) and avisos            # avisa que faltó la fila de sentido


def test_importar_excel():
    buf = io.BytesIO()
    pd.DataFrame([["Alt", "P", "Q"], ["Sentido", "min", "max"], ["A", 1, 5], ["B", 2, 6]]).to_excel(
        buf, header=False, index=False)
    tabla = mod.leer_archivo_tabla("datos.xlsx", buf.getvalue())
    alts, crits, datos, _ = mod.importar_tabla(tabla)
    assert alts == ["A", "B"] and crits[0]["sentido"] == "min"


def test_importar_errores_claros():
    with pytest.raises(ValueError, match="no numéricas"):
        mod.importar_tabla(mod.leer_archivo_tabla("x.csv", b"Alt,P,Q\nA,1,hola\nB,2,3\n"))
    with pytest.raises(ValueError, match="Sentido no reconocido"):
        mod.importar_tabla(mod.leer_archivo_tabla("x.csv", b"Alt,P,Q\nSentido,max,raro\nA,1,2\nB,2,3\n"))
    with pytest.raises(ValueError, match="muy pequeña"):
        mod.importar_tabla(mod.leer_archivo_tabla("x.csv", b"Alt,P\nA,1\n"))
    with pytest.raises(ValueError, match="Formato no soportado"):
        mod.leer_archivo_tabla("x.pdf", b"%PDF")


def test_aplicar_importacion_reinicia_jerarquia():
    m = ejemplo("Portátiles")
    tabla = mod.leer_archivo_tabla("d.csv", CSV_COMPLETO.encode("utf-8"))
    alts, crits, datos, _ = mod.importar_tabla(tabla)
    mod.aplicar_importacion(m, alts, crits, datos)
    assert m["grupos"] == [] and m["juicios"] == {}
    assert mod.validar_modelo(m) == []
    assert mod.calcular_todo(m)["ahp"]["ranking"].shape[0] == 3


# --------------------------------------------------------------------------------------
# Edición sin perder juicios
# --------------------------------------------------------------------------------------
def test_renombrar_criterio_y_grupo_conserva_juicios():
    m = ejemplo("Portátiles")
    antes = mod.calcular_todo(copy.deepcopy(m))["ahp"]["puntaje"].values
    nuevos = copy.deepcopy(m["criterios"])
    nuevos[4]["nombre"] = "Disco"                       # Almacenamiento -> Disco
    mod.actualizar_criterios(m, nuevos)
    assert "Disco" in m["padres_criterios"] and "Disco" in m["juicios"]["Desempeño"]["hijos"]
    g = copy.deepcopy(m["grupos"])
    g[2]["nombre"] = "Rendimiento general"
    mod.actualizar_grupos(m, g)
    assert "Rendimiento general" in m["juicios"] and "Desempeño" not in m["juicios"]
    assert m["juicios"][m["meta"]]["hijos"][2] == "Rendimiento general"
    assert mod.validar_modelo(m) == []
    despues = mod.calcular_todo(m)["ahp"]["puntaje"].values
    assert despues == pytest.approx(antes)               # solo cambiaron nombres


def test_renombrar_meta_y_decisores():
    m = ejemplo("Portátiles")
    antes = mod.calcular_todo(copy.deepcopy(m))["pesos_globales"].values
    mod.renombrar_meta(m, "Mi compra")
    assert m["meta"] == "Mi compra" and "Mi compra" in m["juicios"]
    mod.renombrar_decisor(m, "Decisor 1", "Ana")
    mod.agregar_decisor(m, "Luis")
    mod.quitar_decisor(m, "Luis")
    assert m["decisores"] == ["Ana", "Decisor 2"]
    assert mod.calcular_todo(m)["pesos_globales"].values == pytest.approx(antes)
    with pytest.raises(ValueError):
        mod.renombrar_meta(m, "Precio")
    with pytest.raises(ValueError):
        mod.quitar_decisor(mod.modelo_nuevo(), "Decisor 1")


def test_agregar_y_quitar_criterio_por_nombre():
    m = ejemplo("Portátiles")
    assert "Economía" in m["juicios"]
    nuevos = [c for c in m["criterios"] if c["nombre"] != "Garantía"]
    mod.actualizar_criterios(m, nuevos)
    assert len(m["datos"][0]) == 7 and "Garantía" not in m["padres_criterios"]
    assert "Economía" not in m["juicios"]                 # su matriz 2x2 quedó obsoleta y se descartó
    nuevos.append({"nombre": "Peso extra", "unidad": "kg", "sentido": "min"})
    mod.actualizar_criterios(m, nuevos)
    assert m["datos"][0][-1] is None
    assert any("vacías" in e for e in mod.validar_modelo(m))
    with pytest.raises(ValueError, match="distintos"):
        mod.actualizar_criterios(m, nuevos + [nuevos[0]])


def test_alternativa_sin_nombre_se_detecta():
    m = mod.modelo_nuevo()
    m["alternativas"][1] = ""
    assert mod.validar_modelo(m) == ["Hay alternativas sin nombre."]
