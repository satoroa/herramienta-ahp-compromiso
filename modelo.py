"""
modelo.py - Definición, guardado/apertura e importación de modelos, y cálculo completo.

Un "modelo" es un diccionario serializable a JSON (archivo propio de la herramienta, extensión
.json) con los datos del problema, la jerarquía AHP, los juicios y la configuración.
Este módulo no depende de Streamlit: la interfaz solo lo llama.
"""
from __future__ import annotations

import copy
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

import motor

VERSION = 1
CARPETA_EJEMPLOS = Path(__file__).parent / "ejemplos"

CONFIG_POR_DEFECTO = {
    "metodo_pesos": "vector_propio",          # o "media_geometrica"
    "normalizacion_ahp": "minmax_suma",       # o "razon"
    "normalizacion_compromiso": "lineal",     # o "vectorial", "suma"
    "fuente_pesos_compromiso": "ahp",         # o "directo", "iguales"
    "pesos_compromiso": None,                 # lista si la fuente es "directo"
    "p": 3.0,
    "semilla": 42,
    "n_iter": 1000,
    "modo_mc": "dirichlet_uniforme",
    "concentracion_mc": 50.0,
}

SENTIDOS_VALIDOS = {"max": "max", "maximizar": "max", "mayor": "max", "+": "max", "↑": "max",
                    "min": "min", "minimizar": "min", "menor": "min", "-": "min", "↓": "min"}


# --------------------------------------------------------------------------------------
# Creación y acceso
# --------------------------------------------------------------------------------------
def modelo_nuevo(n_alt: int = 3, n_crit: int = 3) -> dict:
    """Modelo mínimo editable (valores de ejemplo)."""
    criterios = [{"nombre": f"Criterio {j + 1}", "unidad": "", "sentido": "max"} for j in range(n_crit)]
    rng = np.random.default_rng(1)
    datos = rng.integers(1, 10, size=(n_alt, n_crit)).astype(float).tolist()
    return {
        "version": VERSION, "nombre": "Modelo nuevo", "descripcion": "",
        "meta": "Meta", "alternativas": [f"Alternativa {i + 1}" for i in range(n_alt)],
        "criterios": criterios, "datos": datos,
        "grupos": [], "padres_criterios": {c["nombre"]: "Meta" for c in criterios},
        "decisores": ["Decisor 1"], "pesos_decisores": {"Decisor 1": 1.0},
        "juicios": {}, "evaluacion_alternativas": {}, "pareadas_alternativas": {},
        "config": copy.deepcopy(CONFIG_POR_DEFECTO),
    }


def a_dataframe(modelo: dict):
    """Devuelve (datos: DataFrame alternativas x criterios, sentidos: lista)."""
    nombres = [c["nombre"] for c in modelo["criterios"]]
    datos = pd.DataFrame(modelo["datos"], index=modelo["alternativas"], columns=nombres)
    datos = datos.apply(pd.to_numeric, errors="coerce")
    return datos, [c["sentido"] for c in modelo["criterios"]]


def desde_dataframe(modelo: dict, datos: pd.DataFrame, criterios_meta: list) -> None:
    """Actualiza en sitio alternativas, criterios y datos del modelo y deja la jerarquía coherente."""
    modelo["alternativas"] = [str(a) for a in datos.index]
    modelo["criterios"] = criterios_meta
    modelo["datos"] = [[None if pd.isna(v) else float(v) for v in fila] for fila in datos.to_numpy()]
    sincronizar_jerarquia(modelo)


def sincronizar_jerarquia(modelo: dict) -> list:
    """Mantiene la jerarquía coherente con los criterios actuales.

    - Criterios nuevos cuelgan de la meta; criterios eliminados se quitan.
    - Padres que ya no existen pasan a la meta.
    - Juicios cuyos hijos cambiaron se descartan (y se avisa).
    Devuelve una lista de avisos en español.
    """
    avisos = []
    meta = modelo["meta"]
    nombres = [c["nombre"] for c in modelo["criterios"]]
    padres = modelo.get("padres_criterios", {})
    grupos = modelo.get("grupos", [])
    nombres_grupos = {g["nombre"] for g in grupos}
    validos = {meta, *nombres_grupos}
    nuevos = {}
    for c in nombres:
        p = padres.get(c, meta)
        nuevos[c] = p if p in validos else meta
    modelo["padres_criterios"] = nuevos
    for g in grupos:
        if g["padre"] not in validos or g["padre"] == g["nombre"]:
            g["padre"] = meta
    try:
        raiz = motor.construir_jerarquia(meta, grupos, nuevos)
    except ValueError:
        return avisos                       # la jerarquía está a medias; se valida al calcular
    juicios = modelo.get("juicios", {})
    vigentes = {n["nombre"]: [h["nombre"] for h in n["hijos"]] for n in motor.nodos_internos(raiz)}
    for nodo in list(juicios):
        if nodo not in vigentes or list(juicios[nodo].get("hijos", [])) != vigentes[nodo]:
            del juicios[nodo]
            avisos.append(f"Se descartaron los juicios de '{nodo}' porque cambió su lista de hijos.")
    modelo["juicios"] = juicios
    for c in list(modelo.get("pareadas_alternativas", {})):
        mat = modelo["pareadas_alternativas"][c]
        if c not in nombres or len(mat) != len(modelo["alternativas"]):
            modelo["pareadas_alternativas"].pop(c)
            modelo.get("evaluacion_alternativas", {}).pop(c, None)
            avisos.append(f"Se descartaron las comparaciones de alternativas del criterio '{c}'.")
    return avisos


def construir_raiz(modelo: dict) -> dict:
    raiz = motor.construir_jerarquia(modelo["meta"], modelo.get("grupos", []), modelo["padres_criterios"])
    motor.validar_jerarquia(raiz, [c["nombre"] for c in modelo["criterios"]])
    return raiz


# --------------------------------------------------------------------------------------
# Validación y archivo propio (.json)
# --------------------------------------------------------------------------------------
def validar_modelo(modelo: dict) -> list:
    """Lista de problemas del modelo en español (vacía si todo está bien)."""
    errores = []
    if any(not str(a or "").strip() for a in modelo["alternativas"]):
        errores.append("Hay alternativas sin nombre.")
        return errores
    if any(not str(c["nombre"] or "").strip() for c in modelo["criterios"]):
        errores.append("Hay criterios sin nombre.")
        return errores
    try:
        datos, sent = a_dataframe(modelo)
        motor.validar_datos(datos, sent)
    except (ValueError, KeyError, TypeError) as e:
        errores.append(str(e))
        return errores
    try:
        construir_raiz(modelo)
    except ValueError as e:
        errores.append(str(e))
    cfg = modelo.get("config", {})
    if cfg.get("fuente_pesos_compromiso") == "directo":
        try:
            motor.validar_pesos(cfg.get("pesos_compromiso") or [], len(modelo["criterios"]))
        except ValueError as e:
            errores.append("Pesos del compromiso: " + str(e))
    return errores


def a_json(modelo: dict) -> str:
    return json.dumps(modelo, ensure_ascii=False, indent=2)


def desde_json(texto) -> dict:
    """Lee un modelo desde texto/bytes JSON, completando campos faltantes y validando lo básico."""
    if isinstance(texto, (bytes, bytearray)):
        texto = texto.decode("utf-8")
    try:
        m = json.loads(texto)
    except json.JSONDecodeError as e:
        raise ValueError(f"El archivo no es un modelo válido (JSON dañado): {e}")
    if not isinstance(m, dict) or "alternativas" not in m or "criterios" not in m or "datos" not in m:
        raise ValueError("El archivo no parece un modelo de esta herramienta "
                         "(faltan alternativas, criterios o datos).")
    base = modelo_nuevo()
    for k, v in base.items():
        m.setdefault(k, copy.deepcopy(v))
    cfg = copy.deepcopy(CONFIG_POR_DEFECTO)
    cfg.update(m.get("config", {}))
    m["config"] = cfg
    if len(m["datos"]) != len(m["alternativas"]) or any(len(f) != len(m["criterios"]) for f in m["datos"]):
        raise ValueError("Las dimensiones de la matriz de datos no coinciden con alternativas y criterios.")
    sincronizar_jerarquia(m)
    return m


def listar_ejemplos() -> dict:
    """{nombre_visible: ruta} de los modelos de ejemplo incluidos."""
    out = {}
    for ruta in sorted(CARPETA_EJEMPLOS.glob("*.json")):
        try:
            nombre = json.loads(ruta.read_text(encoding="utf-8")).get("nombre", ruta.stem)
        except (OSError, json.JSONDecodeError):
            continue
        out[nombre] = ruta
    return out


def cargar_ejemplo(ruta) -> dict:
    return desde_json(Path(ruta).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------------------
# Importación desde CSV / Excel
# --------------------------------------------------------------------------------------
def leer_archivo_tabla(nombre: str, contenido: bytes) -> pd.DataFrame:
    """Lee un CSV o Excel como tabla de texto sin interpretar (primera fila = encabezados)."""
    ext = Path(nombre).suffix.lower()
    try:
        if ext in (".xlsx", ".xlsm", ".xls"):
            return pd.read_excel(io.BytesIO(contenido), header=None, dtype=object)
        if ext in (".csv", ".txt"):
            for enc in ("utf-8-sig", "latin-1"):
                try:
                    return pd.read_csv(io.BytesIO(contenido), header=None, dtype=object, sep=None,
                                       engine="python", encoding=enc)
                except UnicodeDecodeError:
                    continue
    except Exception as e:                     # pandas lanza varios tipos según el archivo
        raise ValueError(f"No se pudo leer el archivo '{nombre}': {e}")
    raise ValueError("Formato no soportado: use un archivo .csv o .xlsx.")


def _a_numero(v):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    s = str(v).strip().replace(" ", "")
    if not s:
        return np.nan
    if "," in s and "." not in s:                    # coma decimal (1,5)
        s = s.replace(",", ".")
    elif "," in s and "." in s:                      # 1,234.5 -> 1234.5
        s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return np.nan


def importar_tabla(tabla: pd.DataFrame):
    """Convierte una tabla leída de CSV/Excel en (alternativas, criterios, datos, avisos).

    Formato esperado:
      - Fila 1: encabezados. La primera celda es libre; las demás son los nombres de criterios.
      - Columna A: nombres de las alternativas.
      - Opcional: una fila cuya columna A diga «Sentido» (max/min) y otra que diga «Unidad».
    """
    avisos = []
    if tabla.shape[0] < 3 or tabla.shape[1] < 3:
        raise ValueError("La tabla es muy pequeña: se necesita al menos 2 alternativas y 2 criterios "
                         "(encabezados en la fila 1 y nombres en la columna A).")
    nombres_crit = [str(c).strip() for c in tabla.iloc[0, 1:]]
    cuerpo = tabla.iloc[1:].reset_index(drop=True)
    etiquetas = cuerpo.iloc[:, 0].astype(str).str.strip().str.lower()
    sentidos = ["max"] * len(nombres_crit)
    unidades = [""] * len(nombres_crit)
    quitar = []
    for i, e in enumerate(etiquetas):
        if e in ("sentido", "objetivo"):
            quitar.append(i)
            for j, v in enumerate(cuerpo.iloc[i, 1:]):
                clave = str(v).strip().lower()
                if clave not in SENTIDOS_VALIDOS:
                    raise ValueError(f"Sentido no reconocido '{v}' para el criterio '{nombres_crit[j]}'. "
                                     "Use max o min.")
                sentidos[j] = SENTIDOS_VALIDOS[clave]
        elif e in ("unidad", "unidades"):
            quitar.append(i)
            unidades = ["" if pd.isna(v) else str(v).strip() for v in cuerpo.iloc[i, 1:]]
    if not any(e in ("sentido", "objetivo") for e in etiquetas):
        avisos.append("El archivo no trae fila «Sentido»: todos los criterios quedaron en «max». "
                      "Revise cuáles deben minimizarse.")
    cuerpo = cuerpo.drop(index=quitar).reset_index(drop=True)
    alternativas = [str(a).strip() for a in cuerpo.iloc[:, 0]]
    valores = cuerpo.iloc[:, 1:].map(_a_numero)
    malos = [(alternativas[i], nombres_crit[j]) for i in range(valores.shape[0])
             for j in range(valores.shape[1]) if pd.isna(valores.iat[i, j])]
    if malos:
        ejemplos = "; ".join(f"{a} / {c}" for a, c in malos[:5])
        raise ValueError(f"Hay {len(malos)} celdas vacías o no numéricas (p. ej. {ejemplos}).")
    datos = pd.DataFrame(valores.to_numpy(dtype=float), index=alternativas, columns=nombres_crit)
    criterios = [{"nombre": n, "unidad": u, "sentido": s} for n, u, s in zip(nombres_crit, unidades, sentidos)]
    return alternativas, criterios, datos, avisos


def aplicar_importacion(modelo: dict, alternativas, criterios, datos) -> None:
    """Reemplaza los datos del modelo por los importados y reinicia jerarquía y juicios."""
    modelo["alternativas"] = alternativas
    modelo["criterios"] = criterios
    modelo["datos"] = datos.to_numpy(dtype=float).tolist()
    modelo["grupos"] = []
    modelo["padres_criterios"] = {c["nombre"]: modelo["meta"] for c in criterios}
    modelo["juicios"] = {}
    modelo["evaluacion_alternativas"] = {}
    modelo["pareadas_alternativas"] = {}
    modelo["config"]["pesos_compromiso"] = None


# --------------------------------------------------------------------------------------
# Edición: renombrar elementos sin perder juicios
# --------------------------------------------------------------------------------------
def _renombrar_referencias(modelo: dict, mapa: dict) -> None:
    """Aplica {nombre_viejo: nombre_nuevo} a padres, grupos, juicios y evaluaciones de alternativas."""
    if not mapa:
        return
    r = lambda n: mapa.get(n, n)
    for g in modelo["grupos"]:
        g["nombre"], g["padre"] = r(g["nombre"]), r(g["padre"])
    modelo["padres_criterios"] = {r(c): r(p) for c, p in modelo["padres_criterios"].items()}
    nuevos = {}
    for nodo, reg in modelo.get("juicios", {}).items():
        reg["hijos"] = [r(h) for h in reg["hijos"]]
        nuevos[r(nodo)] = reg
    modelo["juicios"] = nuevos
    for clave in ("evaluacion_alternativas", "pareadas_alternativas"):
        modelo[clave] = {r(c): v for c, v in modelo.get(clave, {}).items()}


def renombrar_meta(modelo: dict, nuevo: str) -> None:
    nuevo = str(nuevo).strip()
    viejo = modelo["meta"]
    if nuevo == viejo:
        return
    usados = {g["nombre"] for g in modelo["grupos"]} | {c["nombre"] for c in modelo["criterios"]}
    if not nuevo or nuevo in usados:
        raise ValueError("El nombre de la meta no puede estar vacío ni coincidir con un grupo o criterio.")
    modelo["meta"] = nuevo
    _renombrar_referencias(modelo, {viejo: nuevo})


def actualizar_criterios(modelo: dict, nuevos: list) -> None:
    """Reemplaza la lista de criterios conservando los datos de los que siguen existiendo.

    Si la cantidad no cambió, se asume que solo hubo renombres (se empareja por posición).
    Si cambió, se emparejan por nombre y los criterios nuevos quedan con celdas vacías.
    """
    nombres = [c["nombre"] for c in nuevos]
    if any(not str(n).strip() for n in nombres) or len(set(nombres)) != len(nombres):
        raise ValueError("Los criterios deben tener nombres no vacíos y distintos entre sí.")
    if modelo["meta"] in nombres or any(g["nombre"] in nombres for g in modelo["grupos"]):
        raise ValueError("Un criterio no puede llamarse igual que la meta o un grupo de la jerarquía.")
    viejos = [c["nombre"] for c in modelo["criterios"]]
    if len(viejos) == len(nombres):
        origen = list(range(len(nombres)))
        _renombrar_referencias(modelo, {v: n for v, n in zip(viejos, nombres) if v != n})
    else:
        origen = [viejos.index(n) if n in viejos else None for n in nombres]
        modelo["padres_criterios"] = {n: modelo["padres_criterios"].get(n, modelo["meta"]) for n in nombres}
    filas = []
    for fila in modelo["datos"]:
        filas.append([fila[k] if k is not None else None for k in origen])
    modelo["datos"] = filas
    modelo["criterios"] = copy.deepcopy(nuevos)          # copia: no compartir la lista con quien llama
    if len(viejos) != len(nombres):
        modelo["config"]["pesos_compromiso"] = None
    modelo["padres_criterios"] = {n: modelo["padres_criterios"].get(n, modelo["meta"]) for n in nombres}
    sincronizar_jerarquia(modelo)


def actualizar_grupos(modelo: dict, nuevos: list) -> None:
    """Reemplaza la lista de grupos (nombre, padre). Misma lógica de emparejado que los criterios."""
    nombres = [g["nombre"] for g in nuevos]
    if any(not str(n).strip() for n in nombres) or len(set(nombres)) != len(nombres):
        raise ValueError("Los grupos deben tener nombres no vacíos y distintos entre sí.")
    if modelo["meta"] in nombres or any(c["nombre"] in nombres for c in modelo["criterios"]):
        raise ValueError("Un grupo no puede llamarse igual que la meta o un criterio.")
    viejos = [g["nombre"] for g in modelo["grupos"]]
    mapa = {}
    if len(viejos) == len(nombres):
        mapa = {v: n for v, n in zip(viejos, nombres) if v != n}
    else:
        for v in viejos:
            if v not in nombres:                          # grupo eliminado: sus hijos pasan a la meta
                mapa[v] = modelo["meta"]
    # primero se renombran las referencias con los grupos viejos, luego se instalan los nuevos
    _renombrar_referencias(modelo, mapa)
    modelo["grupos"] = [{"nombre": g["nombre"], "padre": mapa.get(g["padre"], g["padre"])} for g in nuevos]
    sincronizar_jerarquia(modelo)


def actualizar_padres_criterios(modelo: dict, padres: dict) -> None:
    modelo["padres_criterios"] = dict(padres)
    sincronizar_jerarquia(modelo)


def renombrar_decisor(modelo: dict, viejo: str, nuevo: str) -> None:
    nuevo = nuevo.strip()
    if not nuevo or nuevo in modelo["decisores"]:
        raise ValueError("El nombre del decisor no puede estar vacío ni repetirse.")
    modelo["decisores"] = [nuevo if d == viejo else d for d in modelo["decisores"]]
    modelo["pesos_decisores"] = {(nuevo if d == viejo else d): w for d, w in modelo["pesos_decisores"].items()}
    for reg in modelo["juicios"].values():
        reg["matrices"] = {(nuevo if d == viejo else d): a for d, a in reg["matrices"].items()}


def agregar_decisor(modelo: dict, nombre: str) -> None:
    nombre = nombre.strip()
    if not nombre or nombre in modelo["decisores"]:
        raise ValueError("El nombre del decisor no puede estar vacío ni repetirse.")
    modelo["decisores"].append(nombre)
    modelo["pesos_decisores"][nombre] = 1.0


def quitar_decisor(modelo: dict, nombre: str) -> None:
    if len(modelo["decisores"]) <= 1:
        raise ValueError("Debe quedar al menos un decisor.")
    modelo["decisores"].remove(nombre)
    modelo["pesos_decisores"].pop(nombre, None)
    for reg in modelo["juicios"].values():
        reg["matrices"].pop(nombre, None)


# --------------------------------------------------------------------------------------
# Cálculo completo
# --------------------------------------------------------------------------------------
def pesos_compromiso_de(modelo: dict, pesos_ahp: pd.Series) -> np.ndarray:
    cfg = modelo["config"]
    columnas = [c["nombre"] for c in modelo["criterios"]]
    fuente = cfg["fuente_pesos_compromiso"]
    if fuente == "ahp":
        return pesos_ahp.reindex(columnas).to_numpy(dtype=float)
    if fuente == "iguales":
        return np.full(len(columnas), 1.0 / len(columnas))
    if fuente == "directo":
        return motor.validar_pesos(cfg.get("pesos_compromiso") or [], len(columnas))
    raise ValueError(f"Fuente de pesos desconocida: {fuente!r}.")


def calcular_todo(modelo: dict) -> dict:
    """Ejecuta AHP, dominancia, compromiso, comparación y sensibilidad por Montecarlo.

    Lanza ValueError (mensaje en español) si el modelo es inválido.
    """
    cfg = modelo["config"]
    datos, sentidos = a_dataframe(modelo)
    motor.validar_datos(datos, sentidos)
    raiz = construir_raiz(modelo)
    decisores = modelo.get("decisores") or None
    pesos_dec = modelo.get("pesos_decisores") or None
    juicios = modelo.get("juicios", {})

    pesos_g, tabla_nodos = motor.pesos_jerarquia(raiz, juicios, cfg["metodo_pesos"], decisores, pesos_dec)
    consist = motor.consistencias_jerarquia(raiz, juicios, cfg["metodo_pesos"], decisores, pesos_dec)
    pesos_g = pesos_g.reindex(datos.columns)

    pareadas = {c: modelo["pareadas_alternativas"][c]
                for c, modo in modelo.get("evaluacion_alternativas", {}).items()
                if modo == "pareadas" and c in modelo.get("pareadas_alternativas", {})}
    ahp = motor.evaluar_ahp(datos, sentidos, pesos_g, cfg["normalizacion_ahp"], pareadas, cfg["metodo_pesos"])

    dominancia = motor.analisis_dominancia(datos, sentidos)
    ideal, anti = motor.ideal_antiideal(datos, sentidos)
    pesos_c = pesos_compromiso_de(modelo, pesos_g)
    dn = motor.distancias_normalizadas(datos, sentidos, cfg["normalizacion_compromiso"])
    dist = motor.distancias_compromiso(dn, pesos_c, cfg["p"])
    comparacion = motor.comparar_rankings(ahp["ranking"]["posicion"], dist)
    conjunto = motor.conjunto_compromiso(dist)

    mc, mc_dist = motor.montecarlo_pesos(ahp["M"], pesos_g.to_numpy(), int(cfg["n_iter"]),
                                         int(cfg["semilla"]), cfg["modo_mc"], float(cfg["concentracion_mc"]))
    avisos = []
    malas = consist[~consist["consistente"]]
    for _, f in malas.iterrows():
        avisos.append(f"RC = {f['RC']:.3f} > 0,10 en «{f['nodo']}»: revise esos juicios.")
    return {"datos": datos, "sentidos": sentidos, "raiz": raiz, "pesos_globales": pesos_g,
            "tabla_nodos": tabla_nodos, "consistencias": consist, "ahp": ahp, "dominancia": dominancia,
            "ideal": ideal, "anti_ideal": anti, "pesos_compromiso": pd.Series(pesos_c, index=datos.columns),
            "dist_normalizadas": dn, "distancias": dist, "comparacion": comparacion,
            "conjunto_compromiso": conjunto, "montecarlo": mc, "montecarlo_posiciones": mc_dist,
            "avisos": avisos}
