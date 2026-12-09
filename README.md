# Decisión multicriterio: AHP y programación de compromiso

Herramienta web (Opción 3 del concurso «Herramientas para Introducción al Análisis de Decisiones»,
Universidad Nacional de Colombia, Sede Medellín). Ordena un conjunto finito de alternativas evaluadas en varios
criterios con **AHP** y con **programación de compromiso discreta**, y compara ambos resultados.

**Aplicación publicada:** https://herramienta-ahp-compromiso-iad.streamlit.app/
**Link Video Demostrativo:** https://youtu.be/KOdCkqGsvH8

## Ejecutar

- **En la web:** abrir el enlace de arriba (no requiere instalar nada).
- **En local:** `pip install -r requirements.txt` y luego `python -m streamlit run app.py` (Python 3.10+, Streamlit ≥ 1.51).
- **Publicar (Streamlit Community Cloud, gratis):** subir esta carpeta a un repositorio de GitHub público,
  entrar a share.streamlit.io, elegir el repositorio y `app.py` como archivo principal.

## Flujo de uso
1. **Datos:** escribir o importar (CSV/Excel) la matriz alternativas × criterios; unidad y sentido (max/min) por criterio.
2. **Jerarquía AHP:** crear grupos (subcriterios, varios niveles), colgar los criterios, hacer comparaciones pareadas
   con deslizadores (escala de Saaty). Se ve el RC en vivo y los juicios que conviene revisar. Admite varios decisores.
3. **Configurar:** método de prioridades, normalizaciones, pesos y exponente *p* del compromiso.
4. **Resolver y resultados:** dominancia, ranking AHP, contribución de cada criterio, distancias L1/L2/L∞/Lp,
   conjunto compromiso y tabla AHP vs. compromiso.
5. **Sensibilidad:** deslizador de peso con puntos exactos de cambio de orden, y Montecarlo de pesos.
6. **Exportar:** Excel, CSV, reporte HTML (imprimible a PDF), gráficos PNG, y el modelo en `.json` (barra lateral).

## Métodos implementados (`motor.py`)
| Método | Función principal |
|---|---|
| Prioridades por vector propio y por media geométrica | `prioridades_vector_propio`, `prioridades_media_geometrica` |
| λmáx, IC, RC con tabla de índices aleatorios de Saaty; juicios a revisar | `consistencia`, `juicios_inconsistentes` |
| Jerarquía multinivel, pesos locales y globales | `construir_jerarquia`, `pesos_jerarquia` |
| AHP grupal (media geométrica ponderada) | `agregar_juicios` |
| Normalización AHP (min-max + suma, como en el curso; o razón) y síntesis | `normalizar_ahp`, `evaluar_ahp` |
| Evaluación de alternativas por comparaciones pareadas (opcional) | `prioridades_alternativas_pareadas` |
| Dominancia | `analisis_dominancia` |
| Compromiso: ideal/anti-ideal, normalización lineal/vectorial/suma, L1, L2, L∞, Lp, conjunto compromiso | `distancias_normalizadas`, `distancias_compromiso`, `conjunto_compromiso` |
| Sensibilidad exacta (cruces lineales) y Montecarlo de pesos con semilla | `puntos_de_cambio`, `montecarlo_pesos` |

Estructura: `motor.py` (cálculo, sin interfaz) · `modelo.py` (archivo `.json`, importación, cálculo completo) ·
`graficos.py` y `reportes.py` (gráficos y exportes) · `app.py` (interfaz) · `tests/` · `ejemplos/`.

## Validación (`python -m pytest -q`, 67 pruebas)
Cada caso mínimo de las bases tiene su prueba **y** su modelo para abrir en la app (carpeta `ejemplos/`):
- **AHP de clase** (`validacion_ahp_clase_5x5.json`): matriz 5×5 del material de clase → λmáx ≈ 5,31; IC ≈ 0,08;
  RC ≈ 0,07 (< 0,10). Además, el caso del carro eléctrico reproduce el código del taller (puntajes idénticos a 1e-12).
- **Consistencia perfecta** (`validacion_ahp_consistente_rc0.json`): juicios a_ij = w_i/w_j con w = (8, 4, 2, 1) →
  λmáx = 4, IC = 0, RC = 0. También matrices de unos.
- **Compromiso contra cálculo manual** (`validacion_compromiso_manual.json`): 3 alternativas, ideal (10, 10),
  anti-ideal (2, 2), pesos (0,6; 0,4): L1 elige A; L2 y L∞ eligen B (valores a mano en la descripción del modelo).
  Además, réplica del notebook de compromiso con los datos del carro eléctrico (pesos iguales y otros pesos).
- **Documento del curso** (*Análisis Multiobjetivo en problemas discretos*, profesora Patricia Jaramillo): el ejemplo de
  selección de personal (`seleccion_personal_curso.json`) reproduce sus tablas (Félix dominado; L1/L2/L∞ de las 8
  alternativas, gana Germán) y el ejemplo 2 (7×7) reproduce L1 y L2.
- **Dominancia:** coincide con el notebook del curso. **Tamaño:** flujo completo con 10 alternativas × 8 criterios.
- Sensibilidad: los cruces exactos coinciden con un barrido fino; el Montecarlo es reproducible con la misma semilla.
- Interfaz: pruebas de arranque con cada ejemplo, y prueba manual en navegador (carga, edición, exportes, abrir/guardar).

## Modelos de ejemplo (`ejemplos/`)
- `carro_electrico_taller.json`: ejemplo del curso (datos de la plantilla del taller; juicios iguales, como en la plantilla).
- `seleccion_personal_curso.json`: ejemplo del documento de la profesora (9 candidatos × 5 criterios).
- `portatiles_10x8_ficticio.json`: datos inventados, 10×8, dos decisores (AHP grupal), una alternativa dominada.
- `validacion_ahp_clase_5x5.json`, `validacion_ahp_consistente_rc0.json`, `validacion_compromiso_manual.json`:
  casos de validación con el resultado esperado escrito en su descripción (datos de alternativas inventados).

## Créditos y licencias
Streamlit (Apache-2.0), NumPy (BSD-3), pandas (BSD-3), Plotly (MIT), Matplotlib (licencia PSF/BSD),
openpyxl (MIT). Taller y datos de los casos: profesora Patricia Jaramillo y Luis José Mejía (curso Introducción al
Análisis de Decisiones, UNAL Medellín).

**Código del curso.** La lógica de los cálculos base (normalización min-max + suma del AHP, cálculo de pesos y
consistencia, distancias de compromiso L1/L2/L∞, análisis de dominancia, simulación de Montecarlo de pesos) sigue los
notebooks entregados en el curso por la profesora Patricia Jaramillo (AHP_Carros, Compromiso discreto, Dominancia).
El código fue reescrito y reorganizado en `motor.py`, y se validó contra esos notebooks (ver Validación).

**Autorización.** Los autores autorizan de forma explícita que esta herramienta sea usada, modificada, integrada a
otras herramientas y distribuida como software de apoyo del curso en semestres siguientes, bajo la licencia MIT
(ver `LICENSE`).

## Referencias
- Saaty, T. L. (1980). *The Analytic Hierarchy Process*. McGraw-Hill.
- Zeleny, M. (1982). *Multiple Criteria Decision Making*. McGraw-Hill (programación de compromiso).
- Jaramillo A., P. *Análisis Multiobjetivo en problemas discretos* (métodos de factores ponderantes y programación de
  compromiso; cita a Duckstein y Opricovic, 1980; Goicoechea et al., 1982). Material del curso, UNAL Medellín.
- Material y talleres del curso Introducción al Análisis de Decisiones (UNAL Medellín).
- Bases del concurso «Herramientas para Introducción al Análisis de Decisiones».

## Declaración de uso de IA
se usó Claude (Anthropic) como apoyo en la arquitectura, el motor de cálculo, la interfaz, las pruebas
automáticas y la documentación. Los métodos se tomaron del material del curso. El equipo revisó el código,
validó los resultados contra los casos del curso; ChatGPT (OpenAI) como apoyo en la revisión del código, la
ejecución de pruebas, la revisión de resultados y la elaboración del diseño del manual y del informe
técnico. La verificación se realizó mediante casos teóricos, cálculos manuales, referencias del curso y
pruebas automatizadas ejecutadas por el equipo.

## Autores
`Juan Esteban Herrera, Samuel Toro Agudelo, David Duque Diaz`

## Autorización de uso académico
Los autores, Samuel Toro Agudelo, David Duque Diaz y Juan Esteban Herrera Navarro, autorizamos expresamente el uso, reproducción, modificación, adaptación e integración de esta herramienta con otros recursos de software como material de apoyo para el curso Introducción al Análisis de Decisiones de la Universidad Nacional de Colombia, sede Medellín, en semestres posteriores.
Esta autorización se concede de manera gratuita y conforme a los términos de la licencia MIT del proyecto.
