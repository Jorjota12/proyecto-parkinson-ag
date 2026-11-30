# Selección de características acústicas con algoritmos genéticos para la detección de la enfermedad de Parkinson a partir de la voz

Proyecto Final de Aprendizaje Automático (Grado en Ingeniería Matemática, UFV). Autor: Jorge Simón Gutiérrez.

## Datos
Dataset *Parkinson's Disease Classification* (UCI Machine Learning Repository, ID 470, licencia CC BY 4.0).
Sakar, C., Serbes, G., Gunduz, A., Nizam, H., & Sakar, B. (2018). https://doi.org/10.24432/C5MS4X

## Estructura
- `data/`: el CSV original
- `results/`: tablas resumen. En `results/original/` y `results/mejorada/` están los resultados de cada semilla (prueba final y características elegidas) de las dos versiones del algoritmo
- `figures/`: figuras del artículo
- `src/utils.py`: carga de datos, reparto por paciente y métricas
- `src/01_eda.py`: análisis exploratorio (figuras en `figures/`, resumen en `results/`)
- `src/02_baseline.py`: línea base con regresión logística y las 752 características
- `src/03_ga.py`: algoritmo genético (DEAP) y comparación con PCA, información mutua, selección al azar y todas las características. Recibe la semilla como argumento
- `src/04_resumen.py`: media y desviación de los resultados en varias semillas y estabilidad de las selecciones
- `src/05_diagnostico.py`: compara la validación interna con la prueba final (sobreajuste de la selección)
- `src/06_analisis_extra.py`: estabilidad frente al azar simulada, familias elegidas y figuras 5 y 6
- `src/07_ga_mejorado.py`: versión mejorada (exploratoria) del algoritmo genético. Recibe la semilla como argumento y tarda unos 4-5 minutos por semilla
- `src/08_resumen_mejorado.py`: resumen de la versión mejorada en las 5 semillas
- `src/09_figuras_mejorado.py`: figuras 7 y 8 (comparación de versiones y MCC por reparto)

## Cómo ejecutarlo
```
pip install -r requirements.txt
python src/01_eda.py
python src/02_baseline.py
for s in 42 1 2 3 4; do python src/03_ga.py $s; done
python src/04_resumen.py
python src/05_diagnostico.py
python src/06_analisis_extra.py
for s in 42 1 2 3 4; do python src/07_ga_mejorado.py $s; done
python src/08_resumen_mejorado.py
python src/09_figuras_mejorado.py
```
Los scripts se pueden ejecutar desde cualquier carpeta. Cada semilla cambia el reparto de pacientes y la ejecución del algoritmo genético. En `02_baseline.py` la semilla es 42.

## Decisiones importantes
- Los datos se dividen siempre **por paciente** (cada paciente tiene 3 grabaciones).
- El escalado de las características se hace dentro de cada validación para no filtrar información.
- Métricas: MCC (nota entre -1 y 1), exactitud equilibrada, F1 y AUC, por el desbalance entre enfermos y sanos.
