# MundialIA

Modelo Poisson GLM para predecir resultados de partidos del Mundial, entrenado con datos históricos de la FIFA (1970-2022).

## Requisitos

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) (gestor de proyectos)

## Cómo ejecutar

```bash
uv run python main.py
```

El script entrena un modelo de regresión Poisson con los datos del archivo `fifa_wc_mens_match_dataset_1970_2022.csv` y muestra la predicción para un partido entre Argentina y Francia.

## Personalizar

Para predecir otro partido, editá la última línea de `main.py`:

```python
predecir_partido("Argentina", "France")
```

Los nombres de equipos deben estar en inglés, tal como figuran en el dataset.
