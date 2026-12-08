"""
motor.py - Motor de cálculo (sin interfaz) de la herramienta de decisión multicriterio.

Contiene, en este orden:
  1. AHP: comparaciones pareadas, prioridades, consistencia, jerarquía, evaluación.
  2. Dominancia de alternativas.
  3. Programación de compromiso discreta (L1, L2, L-infinito, Lp).
  4. Análisis de sensibilidad (deslizador exacto y Montecarlo de pesos).

Créditos: la lógica de los cálculos base sigue los notebooks del curso Introducción al Análisis de Decisiones
(profesora Patricia Jaramillo, UNAL Medellín); el código fue reescrito y se valida contra ellos en tests/.

Convenciones:
  - `datos` es un DataFrame con ALTERNATIVAS en filas y CRITERIOS en columnas,
    en las unidades naturales (el precio es positivo y su sentido es "min").
  - `sentidos` es una lista con "max" o "min" por criterio, en el orden de las columnas.
  - Todos los errores de entrada lanzan ValueError con un mensaje en español.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Constantes
# --------------------------------------------------------------------------------------

# Índice aleatorio (RI) de Saaty por tamaño de matriz.
IA_SAATY = {1: 0.00, 2: 0.00, 3: 0.58, 4: 0.90, 5: 1.12, 6: 1.24, 7: 1.32, 8: 1.41,
            9: 1.45, 10: 1.49, 11: 1.51, 12: 1.48, 13: 1.56, 14: 1.57, 15: 1.59}

# Escala fundamental de Saaty (valor -> descripción verbal).
ESCALA_SAATY = {
    1: "Igual de importante",
    2: "Entre igual y moderadamente más importante",
    3: "Moderadamente más importante",
    4: "Entre moderada y fuertemente más importante",
    5: "Fuertemente más importante",
    6: "Entre fuerte y muy fuertemente más importante",
    7: "Muy fuertemente más importante",
    8: "Entre muy fuerte y extremadamente más importante",
    9: "Extremadamente más importante",
}

UMBRAL_RC = 0.10  # razón de consistencia máxima aceptable (Saaty)


def valor_desde_nivel(nivel: int) -> float:
    """Convierte un nivel de deslizador (-8..8) en un juicio de Saaty.

    nivel =  0 -> 1      (iguales)
    nivel = +k -> k+1    (la fila es más importante que la columna)
    nivel = -k -> 1/(k+1) (la columna es más importante que la fila)
    """
    nivel = int(nivel)
    if not -8 <= nivel <= 8:
        raise ValueError("El nivel del juicio debe estar entre -8 y 8.")
    return float(nivel + 1) if nivel >= 0 else 1.0 / (abs(nivel) + 1)


def nivel_desde_valor(valor: float) -> int:
    """Operación inversa de `valor_desde_nivel` (redondea al entero de la escala más cercano)."""
    if valor <= 0:
        raise ValueError("El juicio debe ser positivo.")
    if valor >= 1:
        return int(np.clip(round(valor) - 1, 0, 8))
    return int(-np.clip(round(1.0 / valor) - 1, 0, 8))


def etiqueta_juicio(valor: float) -> str:
    """Texto verbal de un juicio, p. ej. 3 -> '3 · Moderadamente más importante'."""
    k = int(np.clip(round(valor if valor >= 1 else 1.0 / valor), 1, 9))
    if k == 1:
        return "1 · Igual de importante"
    if valor > 1:
        return f"{k} · {ESCALA_SAATY[k]}"
    return f"1/{k} · lo contrario: {ESCALA_SAATY[k].lower()}"


# --------------------------------------------------------------------------------------
# 1. AHP - matrices de comparación
# --------------------------------------------------------------------------------------

def matriz_desde_juicios(n: int, juicios: dict) -> np.ndarray:
    """Arma la matriz recíproca n x n a partir de los juicios del triángulo superior.

    `juicios` = {(i, j): valor} con i < j, donde valor = importancia de i respecto a j.
    La diagonal es 1 y la parte inferior se completa sola con a_ji = 1 / a_ij.
    Los pares que falten se toman como 1 (igual importancia).
    """
    A = np.ones((n, n))
    for (i, j), v in juicios.items():
        if not (0 <= i < n and 0 <= j < n) or i == j:
            raise ValueError(f"Par de comparación inválido: ({i}, {j}).")
        if v <= 0:
            raise ValueError("Los juicios deben ser números positivos.")
        A[i, j] = v
        A[j, i] = 1.0 / v
    return A


def validar_matriz_comparacion(A) -> np.ndarray:
    """Verifica que A sea cuadrada, positiva, con diagonal 1 y recíproca."""
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
        raise ValueError("La matriz de comparaciones debe ser cuadrada.")
    if not np.all(np.isfinite(A)) or np.any(A <= 0):
        raise ValueError("Todos los juicios deben ser números positivos y finitos.")
    if not np.allclose(np.diag(A), 1.0, atol=1e-6):
        raise ValueError("La diagonal de la matriz de comparaciones debe ser 1.")
    if not np.allclose(A * A.T, 1.0, rtol=1e-4, atol=1e-6):
        raise ValueError("La matriz debe ser recíproca: a_ji = 1 / a_ij.")
    return A


def prioridades_vector_propio(A):
    """Prioridades por vector propio principal (método de Saaty).

    Devuelve (pesos, lambda_max). Los pesos suman 1.
    """
    A = validar_matriz_comparacion(A)
    n = A.shape[0]
    if n == 1:
        return np.array([1.0]), 1.0
    valores, vectores = np.linalg.eig(A)
    k = int(np.argmax(valores.real))              # el valor propio dominante
    w = np.abs(vectores[:, k].real)               # vector de Perron: entradas del mismo signo
    return w / w.sum(), float(valores[k].real)


def prioridades_media_geometrica(A):
    """Prioridades por media geométrica de las filas. Devuelve (pesos, lambda_max)."""
    A = validar_matriz_comparacion(A)
    g = np.exp(np.log(A).mean(axis=1))
    w = g / g.sum()
    lam = float(np.mean((A @ w) / w))             # estimación de lambda_max con esos pesos
    return w, lam


def prioridades_normalizacion_columnas(A) -> np.ndarray:
    """Método aproximado visto en clase: normalizar columnas y promediar filas."""
    A = validar_matriz_comparacion(A)
    return (A / A.sum(axis=0)).mean(axis=1)


def prioridades(A, metodo: str = "vector_propio"):
    """Despacha según el método: 'vector_propio' o 'media_geometrica'."""
    if metodo == "vector_propio":
        return prioridades_vector_propio(A)
    if metodo == "media_geometrica":
        return prioridades_media_geometrica(A)
    raise ValueError(f"Método de prioridades desconocido: {metodo!r}.")


def consistencia(A, metodo: str = "vector_propio") -> dict:
    """Calcula lambda_max, IC, RI y RC de una matriz de comparaciones.

    IC = (lambda_max - n) / (n - 1)        RC = IC / RI
    Para n <= 2 la matriz siempre es consistente (RC = 0).
    """
    A = validar_matriz_comparacion(A)
    n = A.shape[0]
    if n > max(IA_SAATY):
        raise ValueError(f"La tabla de índices aleatorios llega hasta n={max(IA_SAATY)}; "
                         f"la matriz es de {n}x{n}.")
    w, lam = prioridades(A, metodo)
    if n <= 2:
        ic = rc = 0.0
    else:
        ic = (lam - n) / (n - 1)
        ic = 0.0 if abs(ic) < 1e-10 else max(ic, 0.0)   # ruido numérico en matrices consistentes
        rc = ic / IA_SAATY[n]
    return {"n": n, "pesos": w, "lambda_max": lam, "IC": ic, "RI": IA_SAATY[n], "RC": rc,
            "consistente": bool(rc <= UMBRAL_RC + 1e-12)}


def juicios_inconsistentes(A, nombres=None, top: int = 3, metodo: str = "vector_propio") -> pd.DataFrame:
    """Lista los juicios que más se alejan de los pesos calculados (los primeros a revisar).

    Para cada par (i<j) compara a_ij con w_i / w_j, que sería el valor perfectamente
    consistente. Ordena por |ln(a_ij * w_j / w_i)| descendente.
    """
    A = validar_matriz_comparacion(A)
    n = A.shape[0]
    w, _ = prioridades(A, metodo)
    nombres = list(nombres) if nombres is not None else [str(i + 1) for i in range(n)]
    filas = []
    for i in range(n):
        for j in range(i + 1, n):
            sugerido = w[i] / w[j]
            error = abs(np.log(A[i, j] * w[j] / w[i]))
            filas.append({"elemento_i": nombres[i], "elemento_j": nombres[j],
                          "juicio_actual": A[i, j], "juicio_consistente": sugerido,
                          "desviacion": error, "_i": i, "_j": j})
    tabla = pd.DataFrame(filas).sort_values("desviacion", ascending=False)
    return tabla.head(top).reset_index(drop=True)


def agregar_juicios(matrices, pesos_decisores=None) -> np.ndarray:
    """AHP grupal: agrega varias matrices por media geométrica (ponderada) elemento a elemento.

    La media geométrica conserva la reciprocidad, así que el resultado es una matriz válida.
    """
    mats = [validar_matriz_comparacion(m) for m in matrices]
    if not mats:
        raise ValueError("No hay matrices para agregar.")
    if any(m.shape != mats[0].shape for m in mats):
        raise ValueError("Todas las matrices de los decisores deben tener el mismo tamaño.")
    if pesos_decisores is None:
        p = np.ones(len(mats))
    else:
        p = np.array(pesos_decisores, dtype=float)
        if len(p) != len(mats) or np.any(p < 0) or p.sum() <= 0:
            raise ValueError("Los pesos de los decisores deben ser no negativos y sumar más de 0.")
    p = p / p.sum()
    logs = sum(pk * np.log(m) for pk, m in zip(p, mats))
    return np.exp(logs)


# --------------------------------------------------------------------------------------
# 1b. AHP - jerarquía
# --------------------------------------------------------------------------------------
# Un nodo es un diccionario {"nombre": str, "hijos": [nodos]}. Las HOJAS (sin hijos) son los
# criterios de último nivel y deben coincidir con las columnas de la matriz de decisión.
# Los juicios viven aparte: juicios[nombre_nodo] = {"hijos": [...], "matrices": {decisor: matriz}}.

def construir_jerarquia(meta: str, grupos: list, padres_criterios: dict) -> dict:
    """Arma el árbol a partir de dos tablas simples.

    grupos           : lista de {"nombre": str, "padre": str} (nodos intermedios).
    padres_criterios : {criterio: nombre_del_padre}; el padre es la meta o un grupo.
    """
    nombres_grupos = [g["nombre"] for g in grupos]
    criterios = list(padres_criterios)
    todos = [meta] + nombres_grupos + criterios
    if any(not str(n).strip() for n in todos):
        raise ValueError("Ningún nombre (meta, grupo o criterio) puede estar vacío.")
    repetidos = sorted({n for n in todos if todos.count(n) > 1})
    if repetidos:
        raise ValueError("Los nombres de meta, grupos y criterios no pueden repetirse: "
                         + ", ".join(repetidos) + ".")
    validos = {meta, *nombres_grupos}
    for g in grupos:
        if g["padre"] not in validos:
            raise ValueError(f"El padre '{g['padre']}' del grupo '{g['nombre']}' no existe.")
        if g["padre"] == g["nombre"]:
            raise ValueError(f"El grupo '{g['nombre']}' no puede ser su propio padre.")
    for c, p in padres_criterios.items():
        if p not in validos:
            raise ValueError(f"El padre '{p}' del criterio '{c}' no existe.")

    hijos_de = {n: [] for n in validos}
    for g in grupos:
        hijos_de[g["padre"]].append(g["nombre"])
    for c, p in padres_criterios.items():
        hijos_de[p].append(c)

    def armar(nombre, visitados):
        if nombre in visitados:
            raise ValueError(f"Hay un ciclo en la jerarquía que pasa por '{nombre}'.")
        if nombre in hijos_de:
            if not hijos_de[nombre]:
                if nombre == meta:
                    raise ValueError(f"La meta '{meta}' no tiene hijos: asigna al menos un criterio o "
                                     "grupo a la meta (revisa que los padres no formen un ciclo).")
                raise ValueError(f"El grupo '{nombre}' no tiene criterios ni subgrupos: "
                                 "asígnale hijos o elimínalo.")
            return {"nombre": nombre,
                    "hijos": [armar(h, visitados | {nombre}) for h in hijos_de[nombre]]}
        return {"nombre": nombre, "hijos": []}

    raiz = armar(meta, frozenset())
    alcanzados = set(hojas(raiz)) | set(nodos_internos_nombres(raiz))
    sueltos = [n for n in nombres_grupos if n not in alcanzados]
    if sueltos:
        raise ValueError("Grupos desconectados de la meta (ciclo o padre inválido): "
                         + ", ".join(sueltos) + ".")
    return raiz


def hojas(nodo: dict) -> list:
    """Nombres de las hojas (criterios de último nivel), en orden."""
    if not nodo["hijos"]:
        return [nodo["nombre"]]
    return [h for hijo in nodo["hijos"] for h in hojas(hijo)]


def nodos_internos_nombres(nodo: dict) -> list:
    """Nombres de los nodos con hijos (meta y grupos), en preorden."""
    if not nodo["hijos"]:
        return []
    return [nodo["nombre"]] + [n for h in nodo["hijos"] for n in nodos_internos_nombres(h)]


def nodos_internos(nodo: dict) -> list:
    """Nodos (diccionarios) con hijos, en preorden."""
    if not nodo["hijos"]:
        return []
    return [nodo] + [n for h in nodo["hijos"] for n in nodos_internos(h)]


def validar_jerarquia(raiz: dict, criterios: list) -> None:
    """La jerarquía debe usar cada criterio de la matriz exactamente una vez."""
    h = hojas(raiz)
    if len(h) != len(set(h)):
        raise ValueError("Hay criterios repetidos en la jerarquía.")
    faltan = [c for c in criterios if c not in h]
    sobran = [c for c in h if c not in criterios]
    if faltan:
        raise ValueError("Criterios de la matriz que no están en la jerarquía: " + ", ".join(faltan) + ".")
    if sobran:
        raise ValueError("Hojas de la jerarquía que no son criterios de la matriz: " + ", ".join(sobran) + ".")


def matriz_de_nodo(nodo: dict, juicios: dict | None, decisores=None, pesos_decisores=None) -> np.ndarray:
    """Matriz de comparaciones de los hijos de `nodo` (agregada si hay varios decisores).

    Sin juicios registrados se asumen todos iguales (matriz de unos).
    """
    n = len(nodo["hijos"])
    reg = (juicios or {}).get(nodo["nombre"])
    if not reg or not reg.get("matrices"):
        return np.ones((n, n))
    nombres_hijos = [h["nombre"] for h in nodo["hijos"]]
    if list(reg.get("hijos", [])) != nombres_hijos:
        raise ValueError(f"Los juicios guardados para '{nodo['nombre']}' no corresponden a sus hijos "
                         "actuales; vuelve a hacer las comparaciones de ese nodo.")
    mats = {d: np.array(m, dtype=float) for d, m in reg["matrices"].items()
            if decisores is None or d in decisores}
    if not mats:
        return np.ones((n, n))
    for d, m in mats.items():
        if m.shape != (n, n):
            raise ValueError(f"La matriz de '{d}' en '{nodo['nombre']}' debería ser {n}x{n}.")
    if len(mats) == 1:
        return validar_matriz_comparacion(next(iter(mats.values())))
    pesos = None
    if pesos_decisores:
        pesos = [pesos_decisores.get(d, 1.0) for d in mats]
    return agregar_juicios(list(mats.values()), pesos)


def pesos_jerarquia(raiz: dict, juicios: dict | None = None, metodo: str = "vector_propio",
                    decisores=None, pesos_decisores=None):
    """Pesos locales y globales de toda la jerarquía.

    Devuelve (pesos_globales, tabla):
      - pesos_globales: Series indexada por criterio (hoja), suma 1.
      - tabla: una fila por nodo (excepto la meta) con peso local, global y RC del padre.
    El peso global de un nodo es el producto de los pesos locales desde la meta hasta él.
    """
    filas = []
    globales = {}

    def recorrer(nodo, peso_global, nivel):
        if not nodo["hijos"]:
            globales[nodo["nombre"]] = peso_global
            return
        A = matriz_de_nodo(nodo, juicios, decisores, pesos_decisores)
        info = consistencia(A, metodo)
        for hijo, w in zip(nodo["hijos"], info["pesos"]):
            filas.append({"nodo": hijo["nombre"], "padre": nodo["nombre"], "nivel": nivel + 1,
                          "tipo": "criterio" if not hijo["hijos"] else "grupo",
                          "peso_local": w, "peso_global": peso_global * w,
                          "RC_del_padre": info["RC"]})
            recorrer(hijo, peso_global * w, nivel + 1)

    recorrer(raiz, 1.0, 0)
    return pd.Series(globales, name="peso_global"), pd.DataFrame(filas)


def consistencias_jerarquia(raiz: dict, juicios: dict | None = None, metodo: str = "vector_propio",
                            decisores=None, pesos_decisores=None) -> pd.DataFrame:
    """Una fila por nodo interno con lambda_max, IC, RI y RC de su matriz de comparaciones."""
    filas = []
    for nodo in nodos_internos(raiz):
        A = matriz_de_nodo(nodo, juicios, decisores, pesos_decisores)
        c = consistencia(A, metodo)
        filas.append({"nodo": nodo["nombre"], "n": c["n"], "lambda_max": c["lambda_max"],
                      "IC": c["IC"], "RI": c["RI"], "RC": c["RC"], "consistente": c["consistente"]})
    return pd.DataFrame(filas)


# --------------------------------------------------------------------------------------
# 1c. AHP - evaluación de alternativas
# --------------------------------------------------------------------------------------

def validar_datos(datos: pd.DataFrame, sentidos) -> None:
    """Chequeos básicos de la matriz de decisión."""
    if datos.shape[0] < 2:
        raise ValueError("Se necesitan al menos 2 alternativas.")
    if datos.shape[1] < 2:
        raise ValueError("Se necesitan al menos 2 criterios.")
    if len(sentidos) != datos.shape[1]:
        raise ValueError("Debe haber un sentido (max/min) por cada criterio.")
    malos = [s for s in sentidos if s not in ("max", "min")]
    if malos:
        raise ValueError("El sentido de cada criterio debe ser 'max' o 'min'.")
    if len(set(datos.index)) != len(datos.index):
        raise ValueError("Los nombres de las alternativas no pueden repetirse.")
    if len(set(datos.columns)) != len(datos.columns):
        raise ValueError("Los nombres de los criterios no pueden repetirse.")
    try:
        X = datos.astype(float)
    except (TypeError, ValueError):
        raise ValueError("La matriz de decisión solo puede contener números.")
    if not np.all(np.isfinite(X.values)):
        raise ValueError("La matriz de decisión tiene celdas vacías o no numéricas.")


def validar_pesos(pesos, n: int | None = None, tol: float = 1e-6) -> np.ndarray:
    """Verifica que los pesos sean no negativos y sumen 1 (con tolerancia)."""
    w = np.array(pesos, dtype=float)
    if n is not None and len(w) != n:
        raise ValueError(f"Se esperaban {n} pesos y se recibieron {len(w)}.")
    if not np.all(np.isfinite(w)) or np.any(w < 0):
        raise ValueError("Los pesos deben ser números no negativos.")
    if abs(w.sum() - 1.0) > tol:
        raise ValueError(f"Los pesos deben sumar 1 (ahora suman {w.sum():.4f}).")
    return w


def normalizar_pesos(pesos) -> np.ndarray:
    """Reescala pesos no negativos para que sumen 1."""
    w = np.array(pesos, dtype=float)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("No se pueden normalizar: hay pesos negativos o todos son cero.")
    return w / w.sum()


def normalizar_ahp(datos: pd.DataFrame, sentidos, metodo: str = "minmax_suma") -> pd.DataFrame:
    """Normaliza la matriz de decisión para AHP: cada columna (criterio) suma 1.

    'minmax_suma' (curso): 1) se invierte el signo de los criterios a minimizar y se lleva
    a 0-1 con min-max (0 peor, 1 mejor); 2) se divide por la suma para que cada criterio
    reparta una unidad entre las alternativas.
    'razon': cada valor se divide por la suma de la columna (para criterios a minimizar
    se usan los inversos 1/x). Requiere valores estrictamente positivos.
    """
    validar_datos(datos, sentidos)
    X = datos.astype(float)
    sal = pd.DataFrame(index=X.index, columns=X.columns, dtype=float)
    for c, s in zip(X.columns, sentidos):
        x = X[c]
        if metodo == "minmax_suma":
            v = x if s == "max" else -x
            rango = v.max() - v.min()
            mm = (v - v.min()) / rango if rango > 0 else pd.Series(1.0, index=x.index)
            sal[c] = mm / mm.sum()
        elif metodo == "razon":
            if (x <= 0).any():
                raise ValueError(f"La normalización 'razón' requiere valores positivos "
                                 f"(el criterio '{c}' tiene valores ≤ 0).")
            v = x if s == "max" else 1.0 / x
            sal[c] = v / v.sum()
        else:
            raise ValueError(f"Normalización AHP desconocida: {metodo!r}.")
    return sal


def prioridades_alternativas_pareadas(matriz, alternativas, metodo: str = "vector_propio") -> pd.Series:
    """Prioridades de las alternativas respecto a un criterio, desde comparaciones pareadas."""
    A = validar_matriz_comparacion(matriz)
    if A.shape[0] != len(alternativas):
        raise ValueError("La matriz pareada de alternativas no coincide con el número de alternativas.")
    w, _ = prioridades(A, metodo)
    return pd.Series(w, index=list(alternativas))


def evaluar_ahp(datos: pd.DataFrame, sentidos, pesos_globales: pd.Series,
                normalizacion: str = "minmax_suma", pareadas: dict | None = None,
                metodo: str = "vector_propio") -> dict:
    """Síntesis AHP: puntaje de cada alternativa = suma ponderada de sus prioridades.

    `pareadas` = {criterio: matriz} permite evaluar algunos criterios por comparaciones
    pareadas de alternativas en vez de usar los datos de la matriz.
    """
    pesos = pesos_globales.reindex(datos.columns)
    if pesos.isna().any():
        raise ValueError("Faltan pesos globales para algunos criterios.")
    M = normalizar_ahp(datos, sentidos, normalizacion)
    for c, mat in (pareadas or {}).items():
        if c not in M.columns:
            raise ValueError(f"El criterio '{c}' de las comparaciones pareadas no existe.")
        M[c] = prioridades_alternativas_pareadas(mat, datos.index, metodo)
    contribucion = M.mul(pesos, axis=1)           # aporte de cada criterio a cada alternativa
    puntaje = contribucion.sum(axis=1)
    ranking = pd.DataFrame({"puntaje": puntaje,
                            "posicion": puntaje.rank(ascending=False, method="min").astype(int)})
    ranking = ranking.sort_values(["posicion", "puntaje"], ascending=[True, False])
    return {"M": M, "pesos": pesos, "contribucion": contribucion, "puntaje": puntaje,
            "ranking": ranking}


# --------------------------------------------------------------------------------------
# 2. Dominancia
# --------------------------------------------------------------------------------------

def analisis_dominancia(datos: pd.DataFrame, sentidos) -> dict:
    """Detecta alternativas dominadas.

    A domina a B si A es al menos tan buena como B en todos los criterios y estrictamente
    mejor en al menos uno (respetando el sentido max/min de cada criterio).
    """
    validar_datos(datos, sentidos)
    signo = np.array([1.0 if s == "max" else -1.0 for s in sentidos])
    O = datos.astype(float).values * signo        # ahora "más es mejor" en todas las columnas
    nombres = list(datos.index)
    dominada_por = {a: [] for a in nombres}
    for i in range(len(nombres)):
        for j in range(len(nombres)):
            if i != j and np.all(O[i] >= O[j]) and np.any(O[i] > O[j]):
                dominada_por[nombres[j]].append(nombres[i])
    dominadas = [a for a, quienes in dominada_por.items() if quienes]
    return {"dominada_por": {a: q for a, q in dominada_por.items() if q},
            "dominadas": dominadas,
            "no_dominadas": [a for a in nombres if a not in dominadas]}


# --------------------------------------------------------------------------------------
# 3. Programación de compromiso discreta
# --------------------------------------------------------------------------------------

def ideal_antiideal(datos: pd.DataFrame, sentidos):
    """Punto ideal (mejor valor de cada criterio) y anti-ideal (peor valor)."""
    validar_datos(datos, sentidos)
    X = datos.astype(float)
    ideal = pd.Series({c: (X[c].max() if s == "max" else X[c].min()) for c, s in zip(X.columns, sentidos)})
    anti = pd.Series({c: (X[c].min() if s == "max" else X[c].max()) for c, s in zip(X.columns, sentidos)})
    return ideal, anti


def distancias_normalizadas(datos: pd.DataFrame, sentidos, normalizacion: str = "lineal") -> pd.DataFrame:
    """Distancia normalizada de cada alternativa al ideal, por criterio (0 = ideal).

    'lineal'   : d = (ideal - x) / (ideal - anti-ideal), siempre en [0, 1].
    'vectorial': se divide cada columna por su norma euclídea y d = |ideal' - x'|.
    'suma'     : se divide cada columna por su suma y d = |ideal' - x'|.
    """
    validar_datos(datos, sentidos)
    X = datos.astype(float)
    sal = pd.DataFrame(index=X.index, columns=X.columns, dtype=float)
    for c, s in zip(X.columns, sentidos):
        x = X[c]
        if normalizacion == "lineal":
            ideal = x.max() if s == "max" else x.min()
            anti = x.min() if s == "max" else x.max()
            rango = abs(ideal - anti)
            sal[c] = (ideal - x).abs() / rango if rango > 0 else 0.0
        elif normalizacion in ("vectorial", "suma"):
            if normalizacion == "suma" and (x < 0).any():
                raise ValueError(f"La normalización 'suma' requiere valores no negativos "
                                 f"(criterio '{c}').")
            den = np.sqrt((x ** 2).sum()) if normalizacion == "vectorial" else x.sum()
            if den == 0:
                raise ValueError(f"No se puede normalizar el criterio '{c}': todos sus valores son 0.")
            r = x / den
            ideal = r.max() if s == "max" else r.min()
            sal[c] = (ideal - r).abs()
        else:
            raise ValueError(f"Normalización de compromiso desconocida: {normalizacion!r}.")
    return sal


def distancias_compromiso(dist_norm: pd.DataFrame, pesos, p: float = 3.0) -> pd.DataFrame:
    """Métricas de distancia al ideal para cada alternativa.

    Con d_ij la distancia normalizada y w_j el peso:
      L1   = sum_j w_j d_ij
      L2   = ( sum_j (w_j d_ij)^2 )^(1/2)
      Linf = max_j w_j d_ij
      Lp   = ( sum_j (w_j d_ij)^p )^(1/p)
    Es la misma formulación de los talleres del curso (se pondera la distancia y luego se eleva).
    """
    w = validar_pesos(pesos, dist_norm.shape[1])
    if not np.isfinite(p) or p < 1:
        raise ValueError("El exponente p de la métrica Lp debe ser un número ≥ 1.")
    wd = dist_norm.mul(w, axis=1)
    sal = pd.DataFrame(index=dist_norm.index)
    sal["L1"] = wd.sum(axis=1)
    sal["L2"] = np.sqrt((wd ** 2).sum(axis=1))
    sal["Linf"] = wd.max(axis=1)
    sal[f"Lp (p={p:g})"] = ((wd ** p).sum(axis=1)) ** (1.0 / p)
    return sal


def rankings_distancias(dist: pd.DataFrame) -> pd.DataFrame:
    """Posición de cada alternativa por cada métrica (1 = menor distancia = mejor)."""
    return dist.rank(ascending=True, method="min").astype(int)


def conjunto_compromiso(dist: pd.DataFrame, tol: float = 1e-12) -> dict:
    """Mejor(es) alternativa(s) por métrica y conjunto de compromiso.

    Según el material del curso (Zeleny/Yu), el conjunto de compromiso reúne las soluciones de compromiso para
    1 < m < ∞ y, en la práctica, solo se calculan tres puntos: m = 1, 2 e ∞. Por eso `conjunto` = alternativas
    que son las mejores en L1, L2 o L∞ (la métrica Lp extra se informa en `mejor_por_metrica`, pero no entra).
    `consenso` = alternativas mejores en todas esas métricas (puede ser vacío).
    """
    mejores = {}
    for m in dist.columns:
        minimo = dist[m].min()
        mejores[m] = [a for a in dist.index if dist.loc[a, m] <= minimo + tol]
    base = [m for m in ("L1", "L2", "Linf") if m in mejores] or list(mejores)
    conjunto = [a for a in dist.index if any(a in mejores[m] for m in base)]
    consenso = [a for a in dist.index if all(a in mejores[m] for m in base)]
    return {"mejor_por_metrica": mejores, "conjunto": conjunto, "consenso": consenso}


def comparar_rankings(ranking_ahp: pd.Series, dist: pd.DataFrame) -> pd.DataFrame:
    """Tabla con la posición de cada alternativa en AHP y en cada métrica de compromiso."""
    tabla = pd.DataFrame({"AHP": ranking_ahp.reindex(dist.index)})
    tabla = tabla.join(rankings_distancias(dist))
    return tabla.sort_values("AHP")


# --------------------------------------------------------------------------------------
# 4. Sensibilidad
# --------------------------------------------------------------------------------------

def reajustar_pesos(pesos, k: int, nuevo: float) -> np.ndarray:
    """Fija el peso del criterio k en `nuevo` y reparte el resto proporcionalmente."""
    w = np.array(pesos, dtype=float)
    if not 0.0 <= nuevo <= 1.0:
        raise ValueError("El nuevo peso debe estar entre 0 y 1.")
    resto = 1.0 - w[k]
    out = np.empty_like(w)
    if resto <= 1e-12:                           # el criterio k tenía todo el peso
        out[:] = (1.0 - nuevo) / (len(w) - 1)
    else:
        out = w * (1.0 - nuevo) / resto
    out[k] = nuevo
    return out


def _parametros_lineales(M: np.ndarray, pesos: np.ndarray, k: int):
    """Para variar el peso t del criterio k: puntaje_a(t) = t * c_a + (1 - t) * r_a."""
    c = M[:, k]
    otros = [j for j in range(M.shape[1]) if j != k]
    resto = 1.0 - pesos[k]
    if resto <= 1e-12:
        r = M[:, otros].mean(axis=1)
    else:
        r = (M[:, otros] * pesos[otros]).sum(axis=1) / resto
    return c, r


def puntos_de_cambio(M: pd.DataFrame, pesos, k: int) -> dict:
    """Pesos exactos del criterio k en los que cambia el orden de las alternativas.

    Como el puntaje de cada alternativa es lineal en el peso t del criterio k (los demás se
    reajustan proporcionalmente), dos alternativas se cruzan en un t* que se calcula de forma
    exacta, sin buscar por tanteo.

    Devuelve:
      'cruces'    : DataFrame (peso_critico, alt_a, alt_b, cambia_primero)
      'intervalos': lista de (t_ini, t_fin, ganador) en [0, 1]
    """
    Mv = M.values.astype(float)
    w = np.array(pesos, dtype=float)
    c, r = _parametros_lineales(Mv, w, k)
    nombres = list(M.index)
    n = len(nombres)

    def ganador(t):
        return int(np.argmax(t * c + (1 - t) * r))

    filas = []
    for a in range(n):
        for b in range(a + 1, n):
            dc, dr = c[a] - c[b], r[a] - r[b]
            pendiente = dc - dr
            if abs(pendiente) < 1e-14:
                continue
            t = -dr / pendiente
            if 1e-9 < t < 1 - 1e-9:
                eps = 1e-7
                filas.append({"peso_critico": t, "alt_a": nombres[a], "alt_b": nombres[b],
                              "cambia_primero": ganador(max(t - eps, 0)) != ganador(min(t + eps, 1))})
    cruces = pd.DataFrame(filas, columns=["peso_critico", "alt_a", "alt_b", "cambia_primero"])
    cruces = cruces.sort_values("peso_critico").reset_index(drop=True)

    cortes = [0.0] + sorted(set(cruces.loc[cruces["cambia_primero"], "peso_critico"])) + [1.0]
    intervalos = []
    for t0, t1 in zip(cortes[:-1], cortes[1:]):
        intervalos.append((t0, t1, nombres[ganador((t0 + t1) / 2)]))
    return {"cruces": cruces, "intervalos": intervalos}


def montecarlo_pesos(M: pd.DataFrame, pesos_base, n_iter: int = 1000, semilla: int | None = 42,
                     modo: str = "dirichlet_uniforme", concentracion: float = 50.0):
    """Sensibilidad por Montecarlo: se sortean muchos juegos de pesos que suman 1 y se cuenta
    cuántas veces cada alternativa queda de primera.

    modo:
      'dirichlet_uniforme' : pesos uniformes sobre todos los juegos posibles (símplex).
      'u01'                : cada peso ~ U(0,1) y luego se normaliza (como en el taller).
      'dirichlet_base'     : pesos cercanos a los pesos base (más `concentracion`, más cerca).
    Devuelve (resumen, distribucion_de_posiciones).
    """
    if n_iter < 1:
        raise ValueError("El número de iteraciones debe ser al menos 1.")
    Mv = M.values.astype(float)                   # alternativas x criterios
    n_alt, n_crit = Mv.shape
    base = np.array(pesos_base, dtype=float)
    rng = np.random.default_rng(semilla)
    if modo == "dirichlet_uniforme":
        W = rng.dirichlet(np.ones(n_crit), size=n_iter)
    elif modo == "u01":
        W = rng.uniform(size=(n_iter, n_crit))
        W = W / W.sum(axis=1, keepdims=True)
    elif modo == "dirichlet_base":
        if concentracion <= 0:
            raise ValueError("La concentración debe ser positiva.")
        W = rng.dirichlet(np.clip(base, 1e-6, None) * concentracion, size=n_iter)
    else:
        raise ValueError(f"Modo de simulación desconocido: {modo!r}.")

    S = W @ Mv.T                                   # (iteraciones x alternativas)
    ganadores = S.argmax(axis=1)
    veces = np.bincount(ganadores, minlength=n_alt)
    posiciones = (-S).argsort(axis=1).argsort(axis=1) + 1
    resumen = pd.DataFrame({"veces_primero": veces,
                            "prob_primero": veces / n_iter,
                            "posicion_promedio": posiciones.mean(axis=0)}, index=M.index)
    resumen = resumen.sort_values(["prob_primero", "posicion_promedio"], ascending=[False, True])
    distribucion = pd.DataFrame(
        {f"#{r}": (posiciones == r).mean(axis=0) for r in range(1, n_alt + 1)}, index=M.index
    ).loc[resumen.index]
    return resumen, distribucion
