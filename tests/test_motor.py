"""
Pruebas automatizadas del motor de cálculo.

Casos de validación pedidos por las bases del concurso (Opción 3):
  V1. Ejemplo de AHP visto en clase (matriz 5x5: lambda_max ≈ 5.31, IC ≈ 0.08, RC ≈ 0.07)
      y el caso del carro eléctrico reproducido contra el código del taller.
  V2. Una matriz perfectamente consistente da RC = 0.
  V3. Programación de compromiso verificada contra el cálculo manual (ejemplo pequeño)
      y contra el código del taller con los datos del carro eléctrico (pesos iguales y otros pesos).

Ejecutar:  python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

import motor as m

# --------------------------------------------------------------------------------------
# Datos de los talleres (orientación del notebook: criterios en filas, mínimos con signo -)
# --------------------------------------------------------------------------------------
CARROS_NB = pd.DataFrame(
    [[-44000, -46500, -49000, -48000, -42000, -43500],
     [570, 630, 520, 540, 480, 510],
     [-32, -27, -18, -18, -26, -30],
     [9, 9.5, 9.6, 9.7, 10, 9.3],
     [7, 7, 8, 8, 9, 10],
     [400, 594, 527, 520, 318, 748]],
    index=["Precio", "Autonomia", "Tiempo de carga", "Seguridad", "Tipo de vehiculo", "Maletero"],
    columns=["BYD_seal", "Tesla", "Hyundai", "Kia", "Volvo", "Chevrolet"])

SENT_CARROS = ["min", "max", "min", "max", "max", "max"]


def a_natural(df_nb, sentidos):
    """Pasa del formato del notebook (criterios en filas, mínimos negativos) al del motor."""
    d = df_nb.T.astype(float)
    for c, s in zip(d.columns, sentidos):
        if s == "min":
            d[c] = -d[c]
    return d


CARROS = a_natural(CARROS_NB, SENT_CARROS)


# --------------------------------------------------------------------------------------
# V1/V2. AHP: matrices de comparación
# --------------------------------------------------------------------------------------
MATRIZ_CLASE_5x5 = np.array([
    [1,   1/3, 5,   6,   5],
    [3,   1,   6,   7,   6],
    [1/5, 1/6, 1,   3,   1],
    [1/6, 1/7, 1/3, 1,   1/4],
    [1/5, 1/6, 1,   4,   1]])


def test_ejemplo_clase_5x5():
    """Material de clase: lambda_max ≈ 5.31, IC ≈ 0.08, RC ≈ 0.07 (< 0.10, se acepta)."""
    c = m.consistencia(MATRIZ_CLASE_5x5)
    assert c["lambda_max"] == pytest.approx(5.31, abs=0.01)
    assert c["IC"] == pytest.approx(0.08, abs=0.005)
    assert c["RC"] == pytest.approx(0.07, abs=0.005)
    assert c["consistente"]
    assert c["pesos"].sum() == pytest.approx(1.0)
    # el criterio 2 (fila 2) es el más importante
    assert int(np.argmax(c["pesos"])) == 1


@pytest.mark.parametrize("n", [3, 4, 6])
def test_matriz_todos_iguales_rc_cero(n):
    c = m.consistencia(np.ones((n, n)))
    assert c["RC"] == 0.0 and c["IC"] == 0.0
    assert c["lambda_max"] == pytest.approx(n)
    assert c["pesos"] == pytest.approx(np.full(n, 1 / n))


def test_matriz_perfectamente_consistente_rc_cero():
    w = np.array([0.5, 0.3, 0.2])
    A = np.outer(w, 1 / w)                         # a_ij = w_i / w_j
    for metodo in ("vector_propio", "media_geometrica"):
        c = m.consistencia(A, metodo)
        assert c["RC"] == pytest.approx(0.0, abs=1e-9)
        assert c["pesos"] == pytest.approx(w, abs=1e-9)


def test_vector_propio_vs_media_geometrica_vs_columnas():
    w_vp, _ = m.prioridades_vector_propio(MATRIZ_CLASE_5x5)
    w_mg, _ = m.prioridades_media_geometrica(MATRIZ_CLASE_5x5)
    w_nc = m.prioridades_normalizacion_columnas(MATRIZ_CLASE_5x5)
    assert np.abs(w_vp - w_mg).max() < 0.02
    assert np.abs(w_vp - w_nc).max() < 0.05
    for w in (w_vp, w_mg, w_nc):
        assert w.sum() == pytest.approx(1.0)


def test_tres_por_tres_con_pesos_conocidos():
    """Cálculo manual: matriz 3x3 consistente [[1,2,4],[1/2,1,2],[1/4,1/2,1]] -> w = (4,2,1)/7."""
    A = [[1, 2, 4], [1/2, 1, 2], [1/4, 1/2, 1]]
    w, lam = m.prioridades_vector_propio(A)
    assert w == pytest.approx(np.array([4, 2, 1]) / 7)
    assert lam == pytest.approx(3.0)


def test_inconsistencia_aumenta_con_juicio_malo():
    A = np.ones((3, 3))
    base = m.consistencia(A)["RC"]
    B = m.matriz_desde_juicios(3, {(0, 1): 3, (1, 2): 3, (0, 2): 1 / 5})   # intransitivo
    c = m.consistencia(B)
    assert c["RC"] > base and not c["consistente"]
    # una matriz consistente (w = 8,4,2,1) con UN juicio alterado: ese debe salir primero
    w = np.array([8, 4, 2, 1.0])
    C = np.outer(w, 1 / w)
    C[1, 2], C[2, 1] = 8.0, 1 / 8.0                          # debería ser 2
    top = m.juicios_inconsistentes(C, list("ABCD"), top=2)
    assert (top.loc[0, "elemento_i"], top.loc[0, "elemento_j"]) == ("B", "C")
    assert top["desviacion"].is_monotonic_decreasing
    assert top.loc[0, "juicio_consistente"] < top.loc[0, "juicio_actual"]


def test_validaciones_matriz():
    with pytest.raises(ValueError, match="recíproca"):
        m.consistencia([[1, 2], [2, 1]])
    with pytest.raises(ValueError, match="cuadrada"):
        m.consistencia([[1, 2, 3], [1, 1, 1]])
    with pytest.raises(ValueError, match="positivos"):
        m.consistencia([[1, -2], [-0.5, 1]])
    with pytest.raises(ValueError, match="diagonal"):
        m.consistencia([[2, 1], [1, 2]])


def test_matriz_desde_juicios_y_escala():
    A = m.matriz_desde_juicios(3, {(0, 1): 3, (0, 2): 5, (1, 2): 2})
    assert A[1, 0] == pytest.approx(1 / 3) and A[2, 0] == pytest.approx(1 / 5)
    assert m.valor_desde_nivel(0) == 1 and m.valor_desde_nivel(2) == 3
    assert m.valor_desde_nivel(-2) == pytest.approx(1 / 3)
    assert m.nivel_desde_valor(3) == 2 and m.nivel_desde_valor(1 / 3) == -2
    with pytest.raises(ValueError):
        m.valor_desde_nivel(9)


def test_ahp_grupal_media_geometrica():
    A1 = m.matriz_desde_juicios(3, {(0, 1): 2, (0, 2): 4, (1, 2): 2})
    A2 = m.matriz_desde_juicios(3, {(0, 1): 8, (0, 2): 4, (1, 2): 1})
    G = m.agregar_juicios([A1, A2])
    assert G[0, 1] == pytest.approx(4.0)           # sqrt(2*8)
    assert G[0, 2] == pytest.approx(4.0)
    assert np.allclose(G * G.T, 1.0)               # sigue siendo recíproca
    assert m.agregar_juicios([A1, A1]) == pytest.approx(A1)
    # ponderando 100% al decisor 1 se recupera su matriz
    assert m.agregar_juicios([A1, A2], [1, 0]) == pytest.approx(A1)


# --------------------------------------------------------------------------------------
# Jerarquía
# --------------------------------------------------------------------------------------
def jerarquia_carro():
    return m.construir_jerarquia(
        "Carro eléctrico",
        [{"nombre": "Costo_eficiencia", "padre": "Carro eléctrico"},
         {"nombre": "Capacidad", "padre": "Carro eléctrico"}],
        {"Precio": "Costo_eficiencia", "Autonomia": "Costo_eficiencia",
         "Tiempo de carga": "Costo_eficiencia", "Seguridad": "Carro eléctrico",
         "Tipo de vehiculo": "Capacidad", "Maletero": "Capacidad"})


def test_pesos_globales_jerarquia_iguales():
    """Estructura del taller con juicios iguales: 3 criterios -> 1/3 c/u; Costo reparte 1/9,
    Capacidad reparte 1/6, Seguridad 1/3 (suma 1)."""
    raiz = jerarquia_carro()
    pg, tabla = m.pesos_jerarquia(raiz)
    esperado = {"Precio": 1 / 9, "Autonomia": 1 / 9, "Tiempo de carga": 1 / 9,
                "Seguridad": 1 / 3, "Tipo de vehiculo": 1 / 6, "Maletero": 1 / 6}
    for k, v in esperado.items():
        assert pg[k] == pytest.approx(v)
    assert pg.sum() == pytest.approx(1.0)
    assert set(tabla["tipo"]) == {"criterio", "grupo"}


def test_pesos_globales_con_juicios():
    raiz = jerarquia_carro()
    A = m.matriz_desde_juicios(3, {(0, 1): 3, (0, 2): 5, (1, 2): 2})   # 3 hijos de la meta
    juicios = {"Carro eléctrico": {"hijos": ["Costo_eficiencia", "Seguridad", "Capacidad"],
                                   "matrices": {"D1": A.tolist()}}}
    # el orden de hijos de la meta es: Costo_eficiencia, Capacidad, Seguridad (según construcción)
    hijos_meta = [h["nombre"] for h in raiz["hijos"]]
    juicios["Carro eléctrico"]["hijos"] = hijos_meta
    pg, _ = m.pesos_jerarquia(raiz, juicios)
    w, _ = m.prioridades_vector_propio(A)
    assert pg.sum() == pytest.approx(1.0)
    assert pg["Precio"] == pytest.approx(w[0] / 3)
    # juicios desactualizados -> error claro
    juicios["Carro eléctrico"]["hijos"] = ["otro", "orden", "distinto"]
    with pytest.raises(ValueError, match="no corresponden"):
        m.pesos_jerarquia(raiz, juicios)


def test_validaciones_jerarquia():
    with pytest.raises(ValueError, match="repetirse"):
        m.construir_jerarquia("M", [{"nombre": "A", "padre": "M"}], {"A": "M", "B": "M"})
    with pytest.raises(ValueError, match="no tiene"):
        m.construir_jerarquia("M", [{"nombre": "G", "padre": "M"}], {"x": "M"})
    with pytest.raises(ValueError, match="no existe"):
        m.construir_jerarquia("M", [], {"x": "Z"})
    with pytest.raises(ValueError, match="meta 'M' no tiene hijos"):
        m.construir_jerarquia("M", [{"nombre": "G1", "padre": "G2"}, {"nombre": "G2", "padre": "G1"}],
                              {"x": "G1"})
    with pytest.raises(ValueError, match="desconectados"):      # ciclo aislado de la meta
        m.construir_jerarquia("M", [{"nombre": "G1", "padre": "G2"}, {"nombre": "G2", "padre": "G1"}],
                              {"x": "G1", "y": "M"})
    raiz = m.construir_jerarquia("M", [], {"x": "M", "y": "M"})
    with pytest.raises(ValueError, match="no están"):
        m.validar_jerarquia(raiz, ["x", "y", "z"])


# --------------------------------------------------------------------------------------
# V1. Caso del carro: reproducir el código del taller AHP
# --------------------------------------------------------------------------------------
def ahp_taller(data_nb, pesos_globales):
    """Réplica literal del pipeline del notebook AHP_Carros (criterios en filas)."""
    mn = data_nb.apply(lambda fila: (fila - fila.min()) / (fila.max() - fila.min()), axis=1)
    m2 = mn.div(mn.sum(axis=1), axis=0)
    ponderada = m2.mul(pesos_globales, axis=0)
    return ponderada.sum(axis=0)


def test_ahp_carro_reproduce_taller():
    raiz = jerarquia_carro()
    pg, _ = m.pesos_jerarquia(raiz)
    res = m.evaluar_ahp(CARROS, SENT_CARROS, pg)
    # en el taller el orden de los pesos es el de las filas del notebook
    vector_taller = pg.reindex(CARROS_NB.index).values
    esperado = ahp_taller(CARROS_NB, vector_taller)
    assert res["puntaje"].values == pytest.approx(esperado.reindex(CARROS.index).values, abs=1e-12)
    assert res["puntaje"].sum() == pytest.approx(1.0)       # cada criterio reparte una unidad
    assert res["ranking"].index[0] == esperado.idxmax()
    # cada columna normalizada suma 1
    assert res["M"].sum(axis=0).values == pytest.approx(np.ones(6))


def test_normalizacion_razon():
    d = pd.DataFrame({"p": [10.0, 20.0, 20.0], "q": [1.0, 2.0, 3.0]}, index=list("ABC"))
    M = m.normalizar_ahp(d, ["min", "max"], "razon")
    assert M.sum(axis=0).values == pytest.approx([1, 1])
    assert M.loc["A", "p"] > M.loc["B", "p"]                 # más barato -> mejor
    with pytest.raises(ValueError, match="positivos"):
        m.normalizar_ahp(pd.DataFrame({"p": [0.0, 1.0], "q": [1.0, 2.0]}), ["min", "max"], "razon")


def test_criterio_constante_no_rompe():
    d = pd.DataFrame({"p": [5.0, 5.0, 5.0], "q": [1.0, 2.0, 3.0]}, index=list("ABC"))
    M = m.normalizar_ahp(d, ["max", "max"])
    assert M["p"].values == pytest.approx(np.full(3, 1 / 3))
    dn = m.distancias_normalizadas(d, ["max", "max"])
    assert (dn["p"] == 0).all()


def test_evaluacion_por_comparaciones_pareadas():
    d = pd.DataFrame({"p": [1.0, 2.0, 3.0], "q": [3.0, 2.0, 1.0]}, index=list("ABC"))
    pareada = m.matriz_desde_juicios(3, {(0, 1): 3, (0, 2): 9, (1, 2): 3})   # A >> B >> C
    pg = pd.Series({"p": 0.5, "q": 0.5})
    res = m.evaluar_ahp(d, ["max", "max"], pg, pareadas={"q": pareada})
    assert res["M"]["q"].values == pytest.approx(np.array([9, 3, 1]) / 13)
    assert res["M"]["q"].sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# V3. Programación de compromiso
# --------------------------------------------------------------------------------------
def test_compromiso_calculo_manual():
    """3 alternativas, 2 criterios a maximizar, pesos (0.6, 0.4). Calculado a mano:
         ideal = (10, 10), anti-ideal = (2, 2)
         d(A)=(0,1)  d(B)=(0.5,0.5)  d(C)=(1,0)
         L1  : A=0.4,  B=0.5,    C=0.6   -> gana A
         L2  : A=0.4,  B=sqrt(0.09+0.04)=0.36056, C=0.6 -> gana B
         Linf: A=0.4,  B=0.3,    C=0.6   -> gana B
    """
    d = pd.DataFrame({"c1": [10.0, 6.0, 2.0], "c2": [2.0, 6.0, 10.0]}, index=list("ABC"))
    dn = m.distancias_normalizadas(d, ["max", "max"])
    assert dn.loc["A"].tolist() == [0.0, 1.0] and dn.loc["B"].tolist() == [0.5, 0.5]
    dist = m.distancias_compromiso(dn, [0.6, 0.4], p=3)
    assert dist["L1"].tolist() == pytest.approx([0.4, 0.5, 0.6])
    assert dist["L2"].tolist() == pytest.approx([0.4, np.sqrt(0.13), 0.6])
    assert dist["Linf"].tolist() == pytest.approx([0.4, 0.3, 0.6])
    # Lp con p=3: B = (0.3^3 + 0.2^3)^(1/3)
    assert dist["Lp (p=3)"]["B"] == pytest.approx((0.3 ** 3 + 0.2 ** 3) ** (1 / 3))
    cc = m.conjunto_compromiso(dist)
    assert cc["mejor_por_metrica"]["L1"] == ["A"]
    assert cc["mejor_por_metrica"]["L2"] == ["B"] and cc["mejor_por_metrica"]["Linf"] == ["B"]
    assert set(cc["conjunto"]) == {"A", "B"} and cc["consenso"] == []
    ideal, anti = m.ideal_antiideal(d, ["max", "max"])
    assert ideal.tolist() == [10, 10] and anti.tolist() == [2, 2]


def compromiso_taller(data_nb, weights):
    """Réplica literal del notebook COMPROMISO_DISCRETO (criterios en filas)."""
    dn = data_nb.apply(lambda fila: (fila.max() - fila) / (fila.max() - fila.min()), axis=1)
    dp = dn.mul(weights, axis=0)
    l1 = dp.sum(axis=0)
    l2 = (dp ** 2).sum(axis=0) ** 0.5
    linf = dp.max(axis=0)
    return l1, l2, linf


@pytest.mark.parametrize("pesos", [[1 / 6] * 6, [0.3, 0.1, 0.1, 0.2, 0.2, 0.1]])
def test_compromiso_reproduce_taller_carro(pesos):
    """Réplica del notebook de compromiso (datos del carro eléctrico; pesos iguales y otros pesos cualquiera)."""
    l1, l2, linf = compromiso_taller(CARROS_NB, pesos)
    dn = m.distancias_normalizadas(CARROS, SENT_CARROS)
    dist = m.distancias_compromiso(dn, pesos, p=3)
    orden = CARROS.index
    assert dist["L1"].values == pytest.approx(l1.reindex(orden).values, abs=1e-12)
    assert dist["L2"].values == pytest.approx(l2.reindex(orden).values, abs=1e-12)
    assert dist["Linf"].values == pytest.approx(linf.reindex(orden).values, abs=1e-12)
    assert dist["L1"].idxmin() == l1.idxmin()


def test_compromiso_normalizaciones_alternativas():
    for norm in ("vectorial", "suma"):
        dn = m.distancias_normalizadas(CARROS, SENT_CARROS, norm)
        assert (dn.values >= 0).all()
        assert dn.min(axis=0).values == pytest.approx(np.zeros(6), abs=1e-12)   # algún valor es el ideal
    with pytest.raises(ValueError, match="desconocida"):
        m.distancias_normalizadas(CARROS, SENT_CARROS, "otra")


def test_validacion_pesos_y_p():
    dn = m.distancias_normalizadas(CARROS, SENT_CARROS)
    with pytest.raises(ValueError, match="sumar 1"):
        m.distancias_compromiso(dn, [0.5, 0.5, 0.5, 0, 0, 0])
    with pytest.raises(ValueError, match="no negativos"):
        m.distancias_compromiso(dn, [1.5, -0.5, 0, 0, 0, 0])
    with pytest.raises(ValueError, match="p de la métrica"):
        m.distancias_compromiso(dn, [1 / 6] * 6, p=0.5)
    assert m.normalizar_pesos([2, 2, 4]).tolist() == [0.25, 0.25, 0.5]


def test_comparar_rankings():
    pg, _ = m.pesos_jerarquia(jerarquia_carro())
    res = m.evaluar_ahp(CARROS, SENT_CARROS, pg)
    dist = m.distancias_compromiso(m.distancias_normalizadas(CARROS, SENT_CARROS), pg.reindex(CARROS.columns))
    tabla = m.comparar_rankings(res["ranking"]["posicion"], dist)
    assert list(tabla.columns)[:3] == ["AHP", "L1", "L2"]
    assert sorted(tabla["AHP"]) == list(range(1, 7))


# --------------------------------------------------------------------------------------
# Dominancia
# --------------------------------------------------------------------------------------
def test_dominancia_simple():
    d = pd.DataFrame({"precio": [10.0, 12.0, 9.0], "calidad": [5.0, 5.0, 4.0]}, index=list("ABC"))
    r = m.analisis_dominancia(d, ["min", "max"])
    assert r["dominadas"] == ["B"] and r["dominada_por"] == {"B": ["A"]}
    assert r["no_dominadas"] == ["A", "C"]


def dominancia_taller(data_nb, objetivos):
    """Réplica literal del notebook de dominancia (sobre la matriz normalizada, alternativas en filas)."""
    mn = data_nb.apply(lambda fila: (fila - fila.min()) / (fila.max() - fila.min()), axis=1).T
    data, n = mn.values, len(mn)
    dom = set()
    for i in range(n):
        for j in range(n):
            if i == j or j in dom:
                continue
            mejor_o_igual, estricto = True, False
            for k, mx in enumerate(objetivos):
                a, b = data[i, k], data[j, k]
                if mx:
                    if a < b:
                        mejor_o_igual = False
                        break
                    elif a > b:
                        estricto = True
                else:
                    if a > b:
                        mejor_o_igual = False
                        break
                    elif a < b:
                        estricto = True
            if mejor_o_igual and estricto:
                dom.add(j)
    return sorted(mn.index[list(dom)])


def test_dominancia_reproduce_taller():
    r = m.analisis_dominancia(CARROS, SENT_CARROS)
    assert sorted(r["dominadas"]) == dominancia_taller(CARROS_NB, [True] * 6)


# --------------------------------------------------------------------------------------
# Sensibilidad
# --------------------------------------------------------------------------------------
def test_reajustar_pesos():
    w = np.array([0.5, 0.3, 0.2])
    n = m.reajustar_pesos(w, 0, 0.8)
    assert n.sum() == pytest.approx(1.0) and n[0] == pytest.approx(0.8)
    assert n[1] / n[2] == pytest.approx(0.3 / 0.2)           # proporción entre los demás se conserva
    assert m.reajustar_pesos(np.array([1.0, 0, 0]), 0, 0.4).sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        m.reajustar_pesos(w, 0, 1.5)


def test_puntos_de_cambio_exactos():
    """A es mejor en el criterio 0 y B en el 1; con pesos iguales hay un cruce en t = 0.5."""
    M = pd.DataFrame({"c0": [1.0, 0.0], "c1": [0.0, 1.0]}, index=["A", "B"])
    r = m.puntos_de_cambio(M, [0.5, 0.5], 0)
    assert len(r["cruces"]) == 1 and r["cruces"].loc[0, "peso_critico"] == pytest.approx(0.5)
    assert r["cruces"].loc[0, "cambia_primero"]
    assert [x[2] for x in r["intervalos"]] == ["B", "A"]
    assert r["intervalos"][0][1] == pytest.approx(0.5)


def test_puntos_de_cambio_coinciden_con_barrido():
    """El cruce exacto debe coincidir con un barrido fino del peso."""
    pg, _ = m.pesos_jerarquia(jerarquia_carro())
    res = m.evaluar_ahp(CARROS, SENT_CARROS, pg)
    M = res["M"]
    w = pg.reindex(M.columns).values
    k = 1
    r = m.puntos_de_cambio(M, w, k)
    ts = np.linspace(0, 1, 20001)
    ganadores = [int(np.argmax(M.values @ m.reajustar_pesos(w, k, t))) for t in ts]
    cambios = [ts[i] for i in range(1, len(ts)) if ganadores[i] != ganadores[i - 1]]
    criticos = r["cruces"].loc[r["cruces"]["cambia_primero"], "peso_critico"].tolist()
    assert len(cambios) == len(criticos)
    for a, b in zip(cambios, criticos):
        assert a == pytest.approx(b, abs=1e-4)


def test_montecarlo_reproducible_y_consistente():
    pg, _ = m.pesos_jerarquia(jerarquia_carro())
    M = m.evaluar_ahp(CARROS, SENT_CARROS, pg)["M"]
    w = pg.reindex(M.columns).values
    for modo in ("dirichlet_uniforme", "u01", "dirichlet_base"):
        r1, d1 = m.montecarlo_pesos(M, w, 500, semilla=7, modo=modo)
        r2, _ = m.montecarlo_pesos(M, w, 500, semilla=7, modo=modo)
        assert r1.equals(r2)                                   # misma semilla -> mismo resultado
        assert r1["veces_primero"].sum() == 500
        assert r1["prob_primero"].sum() == pytest.approx(1.0)
        assert d1.sum(axis=0).sum() == pytest.approx(6.0)      # cada iteración reparte 6 posiciones
    ra, _ = m.montecarlo_pesos(M, w, 500, semilla=8)
    assert not ra.equals(m.montecarlo_pesos(M, w, 500, semilla=7)[0])
    with pytest.raises(ValueError):
        m.montecarlo_pesos(M, w, 0)
    with pytest.raises(ValueError):
        m.montecarlo_pesos(M, w, 10, modo="x")


def test_montecarlo_alternativa_dominante_siempre_gana():
    """Si A domina a B y C en todo, A debe quedar primera el 100 % de las veces."""
    d = pd.DataFrame({"x": [9.0, 5.0, 4.0], "y": [9.0, 6.0, 3.0], "z": [8.0, 7.0, 2.0]}, index=list("ABC"))
    M = m.normalizar_ahp(d, ["max"] * 3)
    r, _ = m.montecarlo_pesos(M, [1 / 3] * 3, 300, semilla=1)
    assert r.loc["A", "prob_primero"] == 1.0


# --------------------------------------------------------------------------------------
# Validación de datos y tamaño exigido por las bases (10 alternativas x 8 criterios)
# --------------------------------------------------------------------------------------
def test_validar_datos():
    d = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]}, index=["x", "y"])
    with pytest.raises(ValueError, match="vacías"):
        m.validar_datos(d, ["max", "max"])
    with pytest.raises(ValueError, match="sentido"):
        m.validar_datos(d.fillna(0), ["max", "otro"])
    with pytest.raises(ValueError, match="al menos 2 alternativas"):
        m.validar_datos(d.iloc[:1].fillna(0), ["max", "max"])


def test_tamano_10x8_flujo_completo():
    rng = np.random.default_rng(0)
    d = pd.DataFrame(rng.uniform(1, 100, size=(10, 8)),
                     index=[f"Alt{i + 1}" for i in range(10)], columns=[f"C{j + 1}" for j in range(8)])
    sent = ["max", "min"] * 4
    raiz = m.construir_jerarquia(
        "Meta", [{"nombre": "G1", "padre": "Meta"}, {"nombre": "G2", "padre": "Meta"}],
        {**{f"C{j}": "G1" for j in range(1, 5)}, **{f"C{j}": "G2" for j in range(5, 9)}})
    m.validar_jerarquia(raiz, list(d.columns))
    pg, tabla = m.pesos_jerarquia(raiz)
    assert pg.sum() == pytest.approx(1.0) and len(pg) == 8
    res = m.evaluar_ahp(d, sent, pg)
    assert len(res["ranking"]) == 10
    dist = m.distancias_compromiso(m.distancias_normalizadas(d, sent), pg.reindex(d.columns), p=4)
    assert dist.shape == (10, 4)
    assert m.analisis_dominancia(d, sent)["no_dominadas"]
    resumen, _ = m.montecarlo_pesos(res["M"], pg.reindex(d.columns).values, 200, semilla=3)
    assert resumen["veces_primero"].sum() == 200
