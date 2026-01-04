import pandas as pd
import os

# Configuración de rutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Ajustado a tu estructura: 01 - data / 01 - raw_data
RAW_PATH = os.path.join(BASE_DIR, '..', '01 - data', '01 - raw_data')
OUT_PATH = os.path.join(BASE_DIR, '..', '01 - data', '02 - preprocessed_data', 'df_integrado.csv')

def integrar_datos_ine():
    print("🚀 Iniciando integración de datos del INE...")
    
    # 1. Cargar archivos
    # Usamos nombres de columnas estándar para que coincidan con el Pipeline
    try:
        df_inflacion = pd.read_csv(os.path.join(RAW_PATH, 'inflacion.csv'), parse_dates=['fecha'])
        df_pib = pd.read_csv(os.path.join(RAW_PATH, 'pib.csv'), parse_dates=['fecha'])
        df_paro = pd.read_csv(os.path.join(RAW_PATH, 'tasa_paro.csv'), parse_dates=['fecha'])
    except FileNotFoundError as e:
        print(f"❌ Error: No se encontró uno de los archivos en {RAW_PATH}")
        return

    # Seteamos la fecha como índice para el re-muestreo
    df_inflacion = df_inflacion.set_index('fecha')
    df_pib = df_pib.set_index('fecha')
    df_paro = df_paro.set_index('fecha')

    # 2. Re-muestreo a Mensual y Forward Fill (Clave para datos trimestrales)
    # Esto asegura que el PIB y Paro tengan valor cada mes como en el Colab 2
    print("🔄 Alineando frecuencias (Resampling + Ffill)...")
    df_pib_m = df_pib.resample('MS').ffill()
    df_paro_m = df_paro.resample('MS').ffill()

    # 3. Unión (Merge)
    # Unimos todo bajo el índice de la inflación (que ya es mensual)
    df = df_inflacion.join([df_pib_m, df_paro_m], how='left')
    df = df.sort_index()

    # 4. Ingeniería de Variables (Lags óptimos seleccionados en el Colab 4/5)
    # Asegúrate de que los nombres de las columnas coincidan con tus CSV
    # (He usado los nombres que espera tu KNN)
    print("🛠️ Creando variables de retardo (Lags)...")
    
    # Lag de la variable objetivo (Inercia)
    df['Inflacion_Alimentos_Lag_1M'] = df['Inflacion_Alimentos'].shift(1)
    df['Inflacion_Alimentos_Lag_2M'] = df['Inflacion_Alimentos'].shift(2)
    
    # Lags de variables macro (Efecto retardo)
    df['Crecimiento_PIB_Lag_9M'] = df['Crecimiento_PIB'].shift(9)
    df['Crecimiento_PIB_Lag_12M'] = df['Crecimiento_PIB'].shift(12)
    
    # Nota: 'Tasa_Paro' se queda original según tu lista de predictores

    # 5. Limpieza final de NaNs (causados por los lags al inicio del dataset)
    df_final = df.dropna().reset_index()

    # 6. Guardar el dataset integrado
    # Crear la carpeta de salida si no existe
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    
    df_final.to_csv(OUT_PATH, index=False)
    print(f"✅ Proceso completado. Dataset guardado en: {OUT_PATH}")
    print(f"📊 Dimensiones finales: {df_final.shape}")

if __name__ == "__main__":
    integrar_datos_ine()