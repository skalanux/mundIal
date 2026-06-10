import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import poisson

# ==========================================
# 1. CARGA DEL DATASET
# ==========================================
df = pd.read_csv('fifa_wc_mens_match_dataset_1970_2022.csv')

# ==========================================
# 2. PREPARACIÓN DE LOS DATOS
# ==========================================
# El dataset ya viene en formato largo (una fila por equipo por partido)
# team_name -> equipo, opponent_name -> rival, goals_for -> goles, home_team -> es_local
df_modelo = df[["team_name", "opponent_name", "goals_for", "home_team"]].rename(
    columns={
        "team_name": "equipo",
        "opponent_name": "rival",
        "goals_for": "goles",
        "home_team": "es_local",
    }
)

# ==========================================
# 3. ENTRENAMIENTO DEL MODELO (Poisson GLM)
# ==========================================
# La fórmula dice: los goles dependen del equipo, del rival y de si es local o no.
formula = "goles ~ equipo + rival + es_local"
modelo = smf.glm(
    formula=formula, data=df_modelo, family=sm.families.Poisson()
).fit()

# ==========================================
# 4. FUNCIÓN PARA PREDECIR UN PARTIDO
# ==========================================



def predecir_partido(equipo_A, equipo_B):
    # En un Mundial (cancha neutral), "es_local" suele ser 0 para ambos,
    # a menos que sea el país organizador. Dejamos 0 por defecto.

    # Calculamos la media de goles esperada para el Equipo A
    input_A = pd.DataFrame(
        {"equipo": [equipo_A], "rival": [equipo_B], "es_local": [0]}
    )
    goles_esperados_A = modelo.predict(input_A).values[0]

    # Calculamos la media de goles esperada para el Equipo B
    input_B = pd.DataFrame(
        {"equipo": [equipo_B], "rival": [equipo_A], "es_local": [0]}
    )
    goles_esperados_B = modelo.predict(input_B).values[0]

    # Creamos una matriz de probabilidades (máximo 8 goles por equipo)
    max_goles = 8
    prob_matrix = np.outer(
        poisson.pmf(range(max_goles), goles_esperados_A),
        poisson.pmf(range(max_goles), goles_esperados_B),
    )

    # Calculamos las probabilidades globales
    prob_empate = np.sum(np.diag(prob_matrix))
    prob_gana_A = np.sum(np.tril(prob_matrix, -1).T)
    prob_gana_B = np.sum(np.triu(prob_matrix, 1).T)

    print(f"📊 Predicción: {equipo_A} vs {equipo_B}")
    print(f"Goles esperados {equipo_A}: {goles_esperados_A:.2f}")
    print(f"Goles esperados {equipo_B}: {goles_esperados_B:.2f}")
    print(f" Probabilidad de que gane {equipo_A}: {prob_gana_A*100:.1f}%")
    print(f" Probabilidad de Empate: {prob_empate*100:.1f}%")
    print(f" Probabilidad de que gane {equipo_B}: {prob_gana_B*100:.1f}%\n")


# ==========================================
# 5. PRUEBA DEL MODELO
# ==========================================
#predecir_partido("Argentina", "France")
predecir_partido("Mexico", "South Africa")
predecir_partido("South Korea", "Czech Republic")
