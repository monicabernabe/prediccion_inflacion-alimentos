# **MODELADO Y PREDICCIÓN DE LA INFLACIÓN DE ALIMENTOS MEDIANTE REGRESIÓN DE SERIES TEMPORALES MULTIVARIANTE**

**Introducción:**

El objetivo de este proyecto es construir un modelo predictivo capaz de estimar la variación mensual del IPC de alimentos en España. 📈

La meta principal es desarrollar un modelo robusto que capture la inercia de los precios y la influencia de variables macroeconómicas clave, priorizando la estabilidad de la predicción y la minimización del Error Absoluto Medio (MAE).

______________________________________

#**Descripción de los Datos:**

Los datos combinan series históricas de diferentes fuentes oficiales, armonizadas para un análisis de series temporales multivariante. 📊

**Descripción de las Variables (Predictores Selecciónados)**:

- **Inflacion_Alimentos_Lag_1M**: Tasa de inflación de alimentos del mes anterior (Inercia).
- **Inflacion_Alimentos_Lag_2M**: Tasa de inflación de alimentos de hace dos meses.
- **Tasa_Paro**: Porcentaje de población activa desempleada (Indicador de demanda).
- **Crecimiento_PIB_Lag_12M**: Variación interanual del PIB con un retraso de un año.
- **Crecimiento_PIB_Lag_9M**: Variación interanual del PIB con un retraso de 9 meses.
- **Target (Variable Objetivo)**: Variación porcentual del IPC de Alimentos y bebidas no alcohólicas.

______________________________________

#💻 **Tecnologías Utilizadas:**

- **Python**
- **Pandas**
- **Numpy**
- **Matplotlib**
- **Seaborn**
- **Scikit-learn**
- **Joblib**
- **Streamlit**
- **KNN**, **Random Forest**, **Ridge**, **SVR** (Modelos candidatos).

______________________________________

#⚙️ **Análisis Exploratorio y Estrategia de Modelado:**

🛠️ **Preprocesamiento y Pipeline Clave**:
- **Tratamiento de Outliers**: Se aplicó **RobustScaler** para mitigar el efecto de valores atípicos en las series macroeconómicas.
- **Corrección de Asimetría (Sesgo)**: Uso de **PowerTransformer (Yeo-Johnson)** para normalizar la distribución de los predictores 📉.- **Estandarización Final**: Aplicación de **StandardScaler** para unificar las escalas de todas las variables, facilitando la convergencia de modelos basados en distancia (como KNN).
- **Ingeniería de Características**: Generación de variables con retardo (Lags) para capturar la dependencia temporal de la inflación.

**Estrategia de Modelado y Validación**:

Dado el carácter temporal de los datos, se evitó la validación cruzada aleatoria tradicional, utilizando en su lugar **TimeSeriesSplit** (Validación Cruzada por Desplazamiento).
- **Prioridad del Modelo**: Estabilidad y capacidad de generalización en horizontes temporales no observados.
- **Métrica de Optimización**: MAE (Mean Absolute Error), para evaluar la desviación media en puntos porcentuales de inflación.

______________________________________

#🏆 **Resultados y Conclusiones Finales**:

El modelo seleccionado como Modelo Final fue el **KNN Regressor Optimizado**.

**Análisis de Rendimiento y Benchmarking**:

Tras comparar múltiples algoritmos, el KNN demostró ser el más resiliente frente al sobreajuste en comparación con Random Forest, que presentaba una alta varianza.
- **MAE en Entrenamiento (CV)**: 0.0031
- **MAE en $\mathbf{X_{\text{test}}}$ (Rendimiento Real)**: 0.0039

**Métricas Finales en el Conjunto de Prueba ($\mathbf{X_{\text{test}}}$)**:
- **MAE (Error Absoluto Medio)**: 0.0039
- **RMSE (Raíz del Error Cuadrático Medio)**: 0.0045$R^2$ 
- **Score**: 0.68

**Conclusión de Validez**:

El modelo **KNN Optimizado** se considera válido y robusto para la predicción de la inflación de alimentos. A diferencia de otros modelos más complejos, KNN mantiene una consistencia notable entre las fases de entrenamiento y test, logrando capturar la tendencia de los precios con un error medio inferior a 0.4 puntos porcentuales, lo que lo convierte en una herramienta útil de apoyo al análisis macroeconómico.

______________________________________

#📁 **Archivos del Proyecto:**

- **03 - model/modelo_inflacion_knn.pkl**: Modelo KNN final entrenado y optimizado.
- **03 - model/pipeline_preprocesamiento.joblib**: Pipeline completo (Outliers, PowerTransformer y Scaler).
- **02 - src/predict.py**: Script principal para la ejecución de predicciones por terminal.
- **04 - notebooks/**: Contiene los 5 cuadernos de Colab con el flujo completo del proyecto.

#▶️ **Ejecución Local**:
1. Clona el repositorio: git clone https://github.com/monicabernabe/prediccion_inflacion-alimentos.git.
2. Instala las dependencias: pip install -r requirements.txt
3. Ejecuta el script de predicción: python "02 - src/predict.py"

#**Autora**

Mónica Bernabé. Consultora de Validación de sistemas informatizados en entornos regulados | Ingeniera Técnica Industrial | Aseguramiento de calidad | Ciencia de Datos

______________________________________

⚠️ **ADVERTENCIA ECONÓMICA** ⚠️

**Este proyecto tiene fines estrictamente educativos y de demostración técnica en ciencia de datos. Las predicciones generadas por el modelo son estimaciones basadas en datos históricos y no deben utilizarse como base única para inversiones financieras, toma de decisiones políticas o planificación económica real. La economía está sujeta a factores geopolíticos y eventos imprevistos que ningún modelo puede garantizar al 100%.**