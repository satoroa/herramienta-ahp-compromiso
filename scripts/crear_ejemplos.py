"""
Genera los modelos de ejemplo de la carpeta ejemplos/ (archivos .json listos para abrir en la app).

Uso:  python scripts/crear_ejemplos.py
«Carro eléctrico» usa los datos de la plantilla del taller del curso. Los modelos de validación y «portátiles 10x8»
tienen datos INVENTADOS (el de portátiles demuestra el tamaño mínimo: 10 alternativas x 8 criterios).
"""
import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import motor
import modelo as mod

SALIDA = Path(__file__).resolve().parents[1] / "ejemplos"


def armar(nombre, descripcion, meta, alternativas, criterios, datos, grupos, padres,
          juicios_por_nodo=None, decisores=("Decisor 1",), config=None):
    """Crea el modelo y registra los juicios {nodo: {decisor: {(i, j): valor}}} con el orden real de hijos."""
    m = mod.modelo_nuevo()
    m.update({"nombre": nombre, "descripcion": descripcion, "meta": meta, "alternativas": alternativas,
              "criterios": criterios, "datos": datos, "grupos": grupos, "padres_criterios": padres,
              "decisores": list(decisores), "pesos_decisores": {d: 1.0 for d in decisores}, "juicios": {}})
    if config:
        m["config"].update(config)
    raiz = motor.construir_jerarquia(meta, grupos, padres)
    nodos = {n["nombre"]: n for n in motor.nodos_internos(raiz)}
    for nodo, por_decisor in (juicios_por_nodo or {}).items():
        hijos = [h["nombre"] for h in nodos[nodo]["hijos"]]
        mats = {}
        for dec, pares in por_decisor.items():
            idx = {h: i for i, h in enumerate(hijos)}
            juicios = {(idx[a], idx[b]): v for (a, b), v in pares.items()}
            mats[dec] = motor.matriz_desde_juicios(len(hijos), juicios).tolist()
        m["juicios"][nodo] = {"hijos": hijos, "matrices": mats}
    assert not mod.validar_modelo(m), mod.validar_modelo(m)
    return m


def guardar(m, archivo):
    (SALIDA / archivo).write_text(mod.a_json(m), encoding="utf-8")
    r = mod.calcular_todo(copy.deepcopy(m))
    print(f"\n== {m['nombre']} ({archivo})")
    print(r["ahp"]["ranking"].round(4).to_string())
    print("RC por nodo:", r["consistencias"][["nodo", "RC"]].round(3).to_dict("records"))
    print("Dominadas:", r["dominancia"]["dominadas"], "| Compromiso:", r["conjunto_compromiso"]["mejor_por_metrica"])


def main():
    SALIDA.mkdir(exist_ok=True)

    # ---- 1. Carro eléctrico (taller AHP + compromiso). Juicios iguales, como la plantilla del taller.
    crit = ["Precio", "Autonomia", "Tiempo de carga", "Seguridad", "Tipo de vehiculo", "Maletero"]
    sent = ["min", "max", "min", "max", "max", "max"]
    datos_nb = [[44000, 46500, 49000, 48000, 42000, 43500],
                [570, 630, 520, 540, 480, 510],
                [32, 27, 18, 18, 26, 30],
                [9, 9.5, 9.6, 9.7, 10, 9.3],
                [7, 7, 8, 8, 9, 10],
                [400, 594, 527, 520, 318, 748]]
    datos = [[float(datos_nb[j][i]) for j in range(6)] for i in range(6)]      # alternativas x criterios
    m1 = armar(
        "Carro eléctrico (taller)",
        "Caso del taller de AHP y programación de compromiso (profesora Patricia Jaramillo, Universidad "
        "Nacional de Colombia, Sede Medellín). Datos de la plantilla del taller; los juicios de importancia son "
        "ILUSTRATIVOS (un comprador que prioriza seguridad y costo/eficiencia; la plantilla los trae todos en 1): "
        "cámbielos por los suyos en la pestaña 2.",
        "Carro eléctrico", ["BYD_seal", "Tesla", "Hyundai", "Kia", "Volvo", "Chevrolet"],
        [{"nombre": n, "unidad": "", "sentido": s} for n, s in zip(crit, sent)], datos,
        [{"nombre": "Costo_eficiencia", "padre": "Carro eléctrico"},
         {"nombre": "Capacidad", "padre": "Carro eléctrico"}],
        {"Precio": "Costo_eficiencia", "Autonomia": "Costo_eficiencia", "Tiempo de carga": "Costo_eficiencia",
         "Seguridad": "Carro eléctrico", "Tipo de vehiculo": "Capacidad", "Maletero": "Capacidad"},
        juicios_por_nodo={
            "Carro eléctrico": {"Decisor 1": {("Costo_eficiencia", "Capacidad"): 3,
                                              ("Costo_eficiencia", "Seguridad"): 1 / 2,
                                              ("Capacidad", "Seguridad"): 1 / 5}},
            "Costo_eficiencia": {"Decisor 1": {("Precio", "Autonomia"): 2, ("Precio", "Tiempo de carga"): 4,
                                               ("Autonomia", "Tiempo de carga"): 2}},
            "Capacidad": {"Decisor 1": {("Tipo de vehiculo", "Maletero"): 1 / 2}}},
        config={"fuente_pesos_compromiso": "iguales"})
    guardar(m1, "carro_electrico_taller.json")

    # ---- 2. Validación: matriz 5x5 de clase (lambda_max ~ 5.31, IC ~ 0.08, RC ~ 0.07)
    crit5 = [{"nombre": f"C{i}", "unidad": "", "sentido": "max"} for i in range(1, 6)]
    datos5 = [[7, 5, 8, 6, 9], [6, 8, 5, 7, 4], [9, 4, 6, 5, 7], [5, 7, 9, 8, 6]]
    j5 = {("C1", "C2"): 1 / 3, ("C1", "C3"): 5, ("C1", "C4"): 6, ("C1", "C5"): 5,
          ("C2", "C3"): 6, ("C2", "C4"): 7, ("C2", "C5"): 6,
          ("C3", "C4"): 3, ("C3", "C5"): 1, ("C4", "C5"): 1 / 4}
    m5 = armar(
        "Validación AHP: matriz 5x5 de clase",
        "CASO DE VALIDACIÓN. Los juicios de la meta son la matriz 5x5 del material de clase. Resultado esperado "
        "(pestaña 2, nodo «Meta»): λmáx ≈ 5,31; IC ≈ 0,08; RC ≈ 0,07 (< 0,10: se acepta). Prioridades: C2 es la "
        "más importante. Los datos de las 4 alternativas son inventados.",
        "Meta", ["Alt A", "Alt B", "Alt C", "Alt D"], crit5, [[float(v) for v in f] for f in datos5], [],
        {c["nombre"]: "Meta" for c in crit5}, {"Meta": {"Decisor 1": j5}})
    guardar(m5, "validacion_ahp_clase_5x5.json")

    # ---- 3. Validación: matriz perfectamente consistente (RC = 0)
    crit4 = [{"nombre": f"C{i}", "unidad": "", "sentido": "max"} for i in range(1, 5)]
    datos4 = [[3, 8, 5, 6], [7, 4, 9, 2], [5, 6, 3, 8]]
    j4 = {("C1", "C2"): 2, ("C1", "C3"): 4, ("C1", "C4"): 8, ("C2", "C3"): 2, ("C2", "C4"): 4, ("C3", "C4"): 2}
    m4 = armar(
        "Validación AHP: matriz consistente (RC = 0)",
        "CASO DE VALIDACIÓN. Juicios a_ij = w_i/w_j con w = (8, 4, 2, 1): la matriz es perfectamente consistente. "
        "Resultado esperado (nodo «Meta»): λmáx = 4; IC = 0; RC = 0; pesos = (8, 4, 2, 1)/15 = 0,5333 · 0,2667 · "
        "0,1333 · 0,0667. Los datos de las 3 alternativas son inventados.",
        "Meta", ["Alt A", "Alt B", "Alt C"], crit4, [[float(v) for v in f] for f in datos4], [],
        {c["nombre"]: "Meta" for c in crit4}, {"Meta": {"Decisor 1": j4}})
    guardar(m4, "validacion_ahp_consistente_rc0.json")

    # ---- 4. Validación: programación de compromiso contra cálculo manual
    crit2 = [{"nombre": "Criterio 1", "unidad": "", "sentido": "max"},
             {"nombre": "Criterio 2", "unidad": "", "sentido": "max"}]
    mc = armar(
        "Validación compromiso: cálculo manual",
        "CASO DE VALIDACIÓN, verificable a mano. Ideal = (10, 10); anti-ideal = (2, 2); pesos (0,6; 0,4); p = 3. "
        "Distancias normalizadas: A = (0, 1); B = (0,5; 0,5); C = (1, 0). Resultado esperado: "
        "L1 = A 0,40 · B 0,50 · C 0,60 (gana A); L2 = A 0,40 · B 0,3606 · C 0,60 (gana B); "
        "L∞ = A 0,40 · B 0,30 · C 0,60 (gana B). Conjunto compromiso = {A, B}.",
        "Meta", ["A", "B", "C"], crit2, [[10.0, 2.0], [6.0, 6.0], [2.0, 10.0]], [],
        {"Criterio 1": "Meta", "Criterio 2": "Meta"}, None,
        config={"fuente_pesos_compromiso": "directo", "pesos_compromiso": [0.6, 0.4], "p": 3.0})
    guardar(mc, "validacion_compromiso_manual.json")

    # ---- 5. Portátiles 10 x 8 (FICTICIO), dos decisores para AHP grupal
    crit = [("Precio", "millones COP", "min"), ("Peso", "kg", "min"), ("Batería", "horas", "max"),
            ("RAM", "GB", "max"), ("Almacenamiento", "GB", "max"), ("Rendimiento", "puntaje", "max"),
            ("Pantalla", "puntaje 1-10", "max"), ("Garantía", "años", "max")]
    datos = [[4.2, 1.6, 10, 16, 512, 78, 8, 2], [3.1, 1.9, 7, 8, 256, 55, 6, 1],
             [5.5, 1.3, 14, 16, 1000, 85, 9, 3], [2.6, 2.2, 6, 8, 256, 48, 5, 1],
             [6.8, 1.5, 12, 32, 1000, 92, 9, 2], [3.8, 1.7, 9, 16, 512, 70, 7, 2],
             [4.9, 1.4, 11, 16, 512, 80, 8, 3], [2.9, 2.0, 8, 8, 512, 52, 6, 2],
             [7.5, 1.2, 15, 32, 2000, 95, 10, 3], [5.8, 1.8, 9, 16, 512, 74, 7, 1]]
    M = "Portátil para ingeniería"
    m3 = armar(
        "Portátiles 10x8 (ficticio)",
        "Caso FICTICIO (datos inventados) para demostrar el tamaño mínimo pedido en las bases: 10 alternativas "
        "y 8 criterios, jerarquía de 2 niveles y AHP grupal con dos decisores. «Modelo J» es dominado.",
        M, [f"Modelo {c}" for c in "ABCDEFGHIJ"],
        [{"nombre": n, "unidad": u, "sentido": s} for n, u, s in crit], [[float(v) for v in f] for f in datos],
        [{"nombre": "Economía", "padre": M}, {"nombre": "Portabilidad", "padre": M},
         {"nombre": "Desempeño", "padre": M}],
        {"Precio": "Economía", "Garantía": "Economía", "Peso": "Portabilidad", "Batería": "Portabilidad",
         "RAM": "Desempeño", "Almacenamiento": "Desempeño", "Rendimiento": "Desempeño", "Pantalla": "Desempeño"},
        {M: {"Decisor 1": {("Economía", "Portabilidad"): 2, ("Economía", "Desempeño"): 1 / 2,
                           ("Portabilidad", "Desempeño"): 1 / 3},
             "Decisor 2": {("Economía", "Portabilidad"): 3, ("Economía", "Desempeño"): 1,
                           ("Portabilidad", "Desempeño"): 1 / 3}},
         "Economía": {"Decisor 1": {("Precio", "Garantía"): 4}, "Decisor 2": {("Precio", "Garantía"): 3}},
         "Portabilidad": {"Decisor 1": {("Peso", "Batería"): 1 / 2}, "Decisor 2": {("Peso", "Batería"): 1 / 3}},
         "Desempeño": {
             "Decisor 1": {("RAM", "Almacenamiento"): 2, ("RAM", "Rendimiento"): 1 / 3, ("RAM", "Pantalla"): 2,
                           ("Almacenamiento", "Rendimiento"): 1 / 4, ("Almacenamiento", "Pantalla"): 1,
                           ("Rendimiento", "Pantalla"): 5},
             "Decisor 2": {("RAM", "Almacenamiento"): 2, ("RAM", "Rendimiento"): 1 / 2, ("RAM", "Pantalla"): 3,
                           ("Almacenamiento", "Rendimiento"): 1 / 3, ("Almacenamiento", "Pantalla"): 2,
                           ("Rendimiento", "Pantalla"): 4}}},
        decisores=("Decisor 1", "Decisor 2"))
    guardar(m3, "portatiles_10x8_ficticio.json")

    # ---- 6. Ejemplo del material del curso: selección de personal (Prof. Patricia Jaramillo, "Métodos MO discretos")
    nombres = ["Alberto", "Blanca", "Carlos", "Daniel", "Emilia", "Felix", "Germán", "Hilario", "Irene"]
    pagos = [[6, 5, 28, 5, 5], [4, 2, 25, 10, 9], [7, 7, 38, 5, 10], [5, 7, 35, 9, 6], [6, 1, 27, 6, 7],
             [5, 7, 31, 7, 8], [6, 8, 30, 7, 9], [5, 6, 26, 4, 8], [3, 8, 34, 8, 7]]
    critp = [("Estudios superiores", "años", "max"), ("Experiencia", "años", "max"), ("Edad", "años", "min"),
             ("Entrevista", "0-10", "max"), ("Prueba psicotécnica", "0-10", "max")]
    mp = armar(
        "Selección de personal (material del curso)",
        "Ejemplo del documento «Análisis Multiobjetivo en problemas discretos» (profesora Patricia Jaramillo, UNAL "
        "Medellín): 9 candidatos, 5 criterios, pesos 70-80-20-40-50 (se normalizan). Resultados del documento: Félix es "
        "dominado por Germán; compromiso (sin Félix) L1/L2/L∞ = Germán 0,21/0,11/0,08 (gana), Carlos 0,25/0,15/0,12 "
        "(2.º). Pesos normalizados: 70/260, 80/260, 20/260, 40/260, 50/260.",
        "Selección de personal", nombres,
        [{"nombre": n, "unidad": u, "sentido": se} for n, u, se in critp], [[float(v) for v in f] for f in pagos],
        [], {n: "Selección de personal" for n, _, _ in critp}, None,
        config={"fuente_pesos_compromiso": "directo", "pesos_compromiso": [70 / 260, 80 / 260, 20 / 260, 40 / 260, 50 / 260]})
    guardar(mp, "seleccion_personal_curso.json")


if __name__ == "__main__":
    main()
