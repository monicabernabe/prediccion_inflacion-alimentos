import pandas as pd
import joblib
import os
from sklearn.neighbors import KNeighborsRegressor

# Configuración de rutas
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_INPUT = os.path.join(BASE_DIR, '..', '01 - data', '02 - preprocessed_data', 'df_integrado.csv')
PIPE_PATH = os.path.join(BASE_DIR, '..', '03 - model', 'pipeline_preprocesamiento.joblib')
MODEL_PATH = os.path.join(BASE_DIR, '..', '03 - model', 'modelo_inflacion_knn.pkl')

def entrenar_con_separacion():
    print("🏋️ Iniciando entrenamiento del modelo final...")
    
    # 1. Cargar datos integrados generados por data_integration.py
    if not os.path.exists(DATA_INPUT):
        print(f"❌ Error: No se encuentra el archivo {DATA_INPUT}. Ejecuta primero data_integration.py")
        return
    
    df = pd.read_csv(DATA_INPUT)

    # 2. SEPARACIÓN DE PREDICTORES (X) Y OBJETIVO (y)
    # Usamos exactamente los mismos nombres de columna que en el Pipeline
    predictores = [
        'Inflacion_Alimentos_Lag_1M', 
        'Tasa_Paro', 
        'Crecimiento_PIB_Lag_12M', 
        'Crecimiento_PIB_Lag_9M', 
        'Inflacion_Alimentos_Lag_2M'
    ]
    
    X = df[predictores]
    # El target es el valor actual de la inflación
    y = df['Inflacion_Alimentos']

    # 3. Cargar y aplicar el Pipeline de transformación (RobustScaler + PowerTransformer + StandardScaler)
    if not os.path.exists(PIPE_PATH):
        print(f"❌ Error: No se encuentra el Pipeline en {PIPE_PATH}")
        return
        
    print("🧪 Aplicando transformaciones del Pipeline...")
    pipeline = joblib.load(PIPE_PATH)
    X_transformed = pipeline.transform(X)

    # 4. Entrenamiento del modelo KNN optimizado
    # Usamos los mejores parámetros obtenidos en tu Colab 5
    print("🤖 Entrenando KNN con hiperparámetros optimizados...")
    knn = KNeighborsRegressor(n_neighbors=5, weights='distance', metric='euclidean')
    knn.fit(X_transformed, y)

    # 5. Guardar modelo entrenado
    # Creamos la carpeta model si no existe
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    
    joblib.dump(knn, MODEL_PATH)
    print(f"✅ Modelo KNN guardado con éxito en: {MODEL_PATH}")

if __name__ == "__main__":
    entrenar_con_separacion()