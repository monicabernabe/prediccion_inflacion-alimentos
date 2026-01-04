import streamlit as st
import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np # Importante para los ticks de las gráficas

# --- 1. CONFIGURACIÓN DE LA PÁGINA ---
st.set_page_config(
    page_title="Predicción IPC Alimentos", 
    page_icon="📈", 
    layout="wide"
)

# --- 2. CARGA DE ASSETS (MODELO Y PIPELINE) ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Asegúrate de que estas rutas coincidan con tu estructura de carpetas exacta
MODEL_PATH = os.path.join(BASE_DIR, '..', '03 - model', 'modelo_inflacion_knn.pkl')
PIPE_PATH = os.path.join(BASE_DIR, '..', '03 - model', 'pipeline_preprocesamiento.joblib')

@st.cache_resource
def load_assets():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(PIPE_PATH):
        st.error(f"⚠️ Archivos no encontrados. Verifica las rutas:\n- {MODEL_PATH}\n- {PIPE_PATH}")
        return None, None
    try:
        model = joblib.load(MODEL_PATH)
        pipeline = joblib.load(PIPE_PATH)
        return model, pipeline
    except Exception as e:
        st.error(f"Error técnico al cargar: {e}")
        return None, None

modelo, pipeline = load_assets()

# --- 3. DISEÑO DE LA BARRA LATERAL (SIDEBAR) ---
st.sidebar.header("📊 Variables del Modelo")
st.sidebar.info("💡 **Cómo usar:** Ajusta los indicadores económicos en los controles de abajo para ver la predicción en tiempo real.")
st.sidebar.markdown("---")

with st.sidebar.expander("📖 ¿Qué significan estos datos?"):
    st.write("**Inflación t-1/t-2:** Variación de precios en el mes anterior y hace dos meses.")
    st.write("**Tasa de Paro:** % de desempleo actual en España.")
    st.write("**PIB t-9/t-12:** Crecimiento económico con retraso de 9 y 12 meses.")

st.sidebar.markdown("---")
st.sidebar.subheader("🕹️ Ajuste de Parámetros")

# Sliders configurados con los rangos lógicos de tus datos
inf_1m = st.sidebar.slider("Inflación Alimentos (t-1)", -0.050, 0.150, 0.040, step=0.001, format="%.3f")
inf_2m = st.sidebar.slider("Inflación Alimentos (t-2)", -0.050, 0.150, 0.035, step=0.001, format="%.3f")
pib_12m = st.sidebar.slider("Crecimiento PIB (t-12)", -0.100, 0.100, 0.025, step=0.001, format="%.3f")
pib_9m = st.sidebar.slider("Crecimiento PIB (t-9)", -0.100, 0.100, 0.020, step=0.001, format="%.3f")
paro = st.sidebar.slider("Tasa de Paro Actual (%)", 8.0, 25.0, 12.5, step=0.1)

# --- 4. CUERPO PRINCIPAL ---
st.title("📈 Simulador de Inflación de Alimentos")
st.markdown("Esta herramienta permite proyectar la variación del IPC de alimentos basándose en indicadores macroeconómicos.")

if modelo and pipeline:
    # 1. Crear el DataFrame con el orden EXACTO de columnas que espera el Pipeline
    input_df = pd.DataFrame({
        'Inflacion_Alimentos_Lag_1M': [inf_1m],
        'Tasa_Paro': [paro],
        'Crecimiento_PIB_Lag_12M': [pib_12m],
        'Crecimiento_PIB_Lag_9M': [pib_9m],
        'Inflacion_Alimentos_Lag_2M': [inf_2m]
    })

    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("🎯 Resultado de la Predicción")
        
        # Transformación y Predicción
        X_scaled = pipeline.transform(input_df)
        pred = modelo.predict(X_scaled)[0]
        
        # Métrica
        st.metric(
            label="Variación Estimada IPC Alimentos", 
            value=f"{pred:.2%}", 
            delta=f"{pred - inf_1m:.2%} respecto al mes anterior",
            delta_color="inverse" # Rojo si sube, verde si baja
        )
        
        # Alertas
        if pred > 0.04:
            st.error("⚠️ **Inflación Elevada:** Se prevé un encarecimiento notable que afectará al poder adquisitivo.")
        elif pred < 0.01:
            st.success("✅ **Estabilidad:** Los precios se mantienen en un rango saludable.")
        else:
            st.info("ℹ️ **Evolución Moderada:** Se esperan variaciones dentro de la normalidad económica.")

    with col2:
        st.subheader("📊 Análisis Visual")
        
        # Configuración de estilo
        sns.set_theme(style="whitegrid")
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8))
        plt.subplots_adjust(hspace=0.5)

        # Gráfica 1: Variables de entrada
        etiquetas = ['Inf t-1', 'Paro (%)', 'PIB t-12', 'PIB t-9', 'Inf t-2']
        valores_graf = [inf_1m, paro/100, pib_12m, pib_9m, inf_2m]
        sns.barplot(x=etiquetas, y=valores_graf, palette="coolwarm", ax=ax1)
        ax1.set_title("Indicadores Seleccionados (Escala Decimal)")
        ax1.axhline(0, color='black', lw=0.8)

        # Gráfica 2: Termómetro
        ax2.set_xlim(-0.05, 0.15)
        ax2.set_title(f"Posición de la Predicción en el Rango Histórico")
        ax2.axvspan(-0.05, 0.01, color='green', alpha=0.15)
        ax2.axvspan(0.01, 0.04, color='orange', alpha=0.15)
        ax2.axvspan(0.04, 0.15, color='red', alpha=0.15)
        
        ax2.axvline(pred, color='black', linestyle='--', lw=2)
        ax2.text(pred, 0.5, f' {pred:.2%}', fontweight='bold')
        
        ax2.get_yaxis().set_visible(False)
        ax2.set_xlabel("Tasa de Variación")

        st.pyplot(fig)
else:
    st.warning("⏳ Esperando la carga de los modelos para iniciar la simulación...")

st.markdown("---")
st.caption("© 2026 Proyecto de Análisis Macroeconómico - Desarrollado por Mónica Bernabé")