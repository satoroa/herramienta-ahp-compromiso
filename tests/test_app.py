"""Pruebas de humo de la interfaz: la app arranca sin excepciones con cada ejemplo y con modelos sin grupos."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import modelo as mod

RAIZ = Path(__file__).resolve().parents[1]


def correr(m=None):
    at = AppTest.from_file(str(RAIZ / "app.py"), default_timeout=60)
    if m is not None:
        at.session_state["modelo"] = m
        at.session_state["ver"] = 0
        at.session_state["up_n"] = 0
        at.session_state["flash"] = None
    return at.run()


def test_arranque_por_defecto():
    at = correr()
    assert not at.exception


@pytest.mark.parametrize("ruta", list(mod.listar_ejemplos().values()), ids=lambda r: r.stem)
def test_cada_ejemplo_renderiza(ruta):
    at = correr(mod.cargar_ejemplo(ruta))
    assert not at.exception


def test_modelo_nuevo_sin_grupos_ni_juicios():
    at = correr(mod.modelo_nuevo())
    assert not at.exception


def test_modelo_importado_sin_grupos():
    m = mod.modelo_nuevo(4, 5)
    m["alternativas"][0] = ""                      # modelo inválido: debe mostrarse el error, no romperse
    at = correr(m)
    assert not at.exception
