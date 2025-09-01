import pandas as pd
import json
from sklearn.model_selection import train_test_split

# === CONFIGURACIÓN DE RUTAS ===
ruta_excel = r"C:\Users\carla\OneDrive\Escritorio\TFM\dataset access log apache web app (2).xlsx"
salida_entrenamiento = r"C:\Users\carla\OneDrive\Escritorio\TFM\logs_entrenamiento.json"
salida_prueba = r"C:\Users\carla\OneDrive\Escritorio\TFM\logs_prueba.json"
salida_prueba_con_etiquetas = r"C:\Users\carla\OneDrive\Escritorio\TFM\logs_prueba_etiquetas.json"

# === TRADUCCIÓN DE ETIQUETAS ===
traduccion_etiquetas = {
    "AMAN": "SAFE",
    "BAHAYA": "DANGER",
    "DICURIGAY": "DICURIGAY"
}

# === CARGA Y PROCESAMIENTO ===
df = pd.read_excel(ruta_excel, dtype=str)
df = df.rename(columns={"detected": "classification"})
df["classification"] = df["classification"].map(traduccion_etiquetas)

columnas = ["ip", "datetime", "request", "status", "referer", "browser", "country", "classification"]
df = df[columnas]

# === DIVISIÓN 80/20 ===
df_entrenamiento, df_prueba = train_test_split(df, test_size=0.2, random_state=42)

# === GUARDAR JSON ENTRENAMIENTO (con clasificación) ===
df_entrenamiento.to_json(salida_entrenamiento, orient="records", indent=2, date_format="iso")

# === GUARDAR JSON PRUEBA (con clasificación) ===
df_prueba.to_json(salida_prueba_con_etiquetas, orient="records", indent=2, date_format="iso")

# === GUARDAR JSON PRUEBA (sin clasificación) ===
df_prueba.drop(columns=["classification"]).to_json(salida_prueba, orient="records", indent=2, date_format="iso")

print("✅ Archivos generados correctamente.")

