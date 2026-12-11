# Dash_QUANT_risk.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from scipy.stats import norm

from src.data_loader import obtener_rendimientos
from src.classes import PortfolioRiskEngine

# =============================================================================
# CONFIGURACIÓN DE LA PÁGINA Y ESTILOS
# =============================================================================
st.set_page_config(
    page_title="Dashboard de Riesgo de Mercado (VaR & CVaR)",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Dashboard de Riesgo de Mercado: Renta Variable (VaR & CVaR)")
st.markdown("""
Estimación de **Valor en Riesgo (Histórico y Paramétrico Normal)** y **CVaR (Expected Shortfall)** 
sobre series históricas de renta variable, complementada con **análisis estadístico**, **pruebas de estrés** 
y **backtesting** de pérdidas.
""")

# =============================================================================
# SIDEBAR / VARIABLES CONFIGURABLES
# =============================================================================
st.sidebar.header("⚙️ Configuración del Portafolio")

DEFAULT_10_ETFS = "SPY, QQQ, IWM, DIA, EEM, EFA, XLK, XLV, XLF, XLE"

tickers_input = st.sidebar.text_input(
    "Tickers de ETFs separados por comas (5 a 30 ETFs):",
    value=DEFAULT_10_ETFS
)

tickers = [ticker.strip().upper() for ticker in tickers_input.split(",") if ticker.strip()]

if len(tickers) < 1:
    st.sidebar.error("Por favor, introduce al menos un ETF.")
    st.stop()

if len(tickers) > 30:
    st.sidebar.warning("Se limita el análisis a los primeros 30 ETFs configurados.")
    tickers = tickers[:30]

pesos = []
st.sidebar.subheader("⚖️ Pesos del Portafolio")
es_equitativo = st.sidebar.checkbox("Asignar Pesos Equitativos", value=True)

if es_equitativo:
    peso_igual = 1.0 / len(tickers)
    pesos = [peso_igual] * len(tickers)
    with st.sidebar.expander("Ver ponderaciones equitativas", expanded=False):
        for t in tickers:
            st.text(f"{t}: {peso_igual:.2%}")
else:
    for t in tickers:
        p = st.sidebar.slider(
            f"Peso para {t}:",
            min_value=0.0,
            max_value=1.0,
            value=round(1.0 / len(tickers), 4),
            step=0.01
        )
        pesos.append(p)

    sum_pesos = sum(pesos)
    if sum_pesos > 0:
        pesos = [p / sum_pesos for p in pesos]
    else:
        pesos = [1.0 / len(tickers)] * len(tickers)

st.sidebar.subheader("🛡️ Parámetros del Motor de Riesgo")
capital = st.sidebar.number_input(
    "Valor del Portafolio (USD):",
    min_value=10000,
    value=1000000,
    step=50000,
    format="%d"
)

ventana_dias = st.sidebar.selectbox(
    "Ventana Histórica (Días hábiles, máx. 500):",
    options=[60, 126, 252, 500],
    index=3  # 500 días por defecto dentro del límite de hasta 500 días
)

nivel_confianza = st.sidebar.selectbox(
    "Nivel de Confianza (1 - α):",
    options=[0.90, 0.95, 0.97, 0.99, 0.999],
    index=1  # 95% por defecto
)

horizonte = st.sidebar.selectbox(
    "Horizonte Temporal (Días hábiles):",
    options=[1, 5, 10],
    index=0  # 1 día hábil por defecto
)

# =============================================================================
# EXTRACCIÓN Y PROCESAMIENTO
# =============================================================================
rendimientos, rendimientos_portafolio = obtener_rendimientos(tickers, ventana_dias, pesos)

engine = PortfolioRiskEngine(
    rendimientos_portafolio=rendimientos_portafolio,
    horizonte=horizonte,
    nivel_confianza=nivel_confianza,
    capital=capital
)

res = engine.ejecutar_analisis_completo()

# =============================================================================
# PESTAÑAS DE INTERFAZ EN STREAMLIT
# =============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📐 VaR Paramétrico (Normal)",
    "📜 VaR Histórico",
    "📉 CVaR",
    "📊 Análisis Estadístico",
    "🌪️ Pruebas de Estrés",
    "🧪 Backtesting"
])

# -----------------------------------------------------------------------------
# MÓDULO 1: VAR PARAMÉTRICO (EXCLUSIVAMENTE DISTRIBUCIÓN NORMAL)
# -----------------------------------------------------------------------------
with tab1:
    st.header("VaR Paramétrico bajo Distribución Normal")
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"""
        **Metodología:** Cálculo paramétrico asumiendo **exclusivamente distribución Normal** para los rendimientos del portafolio.

        - **Media del Horizonte ({horizonte}d):** `{res.get('mu_h', 0.0):.4%}`
        - **Volatilidad del Horizonte ({horizonte}d):** `{res.get('sigma_h', 0.0):.4%}`
        - **Cuantil Normal ($z_{{{nivel_confianza:.1%}}}$):** `{res.get('z_score', norm.ppf(nivel_confianza)):.4f}`
        """)
        st.metric(
            label=f"VaR Normal {nivel_confianza*100:.1f}% ({horizonte}d hábil)",
            value=f"${res.get('var_param_mon', 0.0):,.2f} USD",
            delta=f"{res.get('var_param_pct', 0.0):.2%}",
            delta_color="inverse"
        )

        p_val = res.get("p_value_shapiro")
        if p_val is not None:
            st.write(f"**Test Shapiro-Wilk (p-value):** `{p_val:.5f}`")
            if p_val < 0.05:
                st.warning("Se rechaza normalidad empírica (p < 0.05): la distribución real presenta colas distintas a la Normal.")
            else:
                st.info("No se rechaza normalidad empírica al 5%.")

    with col2:
        mu_d = res.get("mu_diaria", float(np.mean(rendimientos_portafolio)))
        sigma_d = res.get("sigma_diaria", float(np.std(rendimientos_portafolio, ddof=1)))
        x_axis = np.linspace(mu_d - 4 * sigma_d, mu_d + 4 * sigma_d, 500)
        y_axis = norm.pdf(x_axis, mu_d, sigma_d)

        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=rendimientos_portafolio,
            nbinsx=50,
            name="Rendimientos Históricos",
            histnorm="probability density",
            opacity=0.6
        ))
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=y_axis,
            mode="lines",
            name="Distribución Normal",
            line=dict(width=2.5)
        ))
        var_diario_normal = -(mu_d - norm.ppf(nivel_confianza) * sigma_d)
        fig.add_vline(
            x=-var_diario_normal,
            line_dash="dash",
            annotation_text=f"VaR Normal ({nivel_confianza*100:.1f}%)",
            annotation_position="top left"
        )
        fig.update_layout(
            title="Rendimientos Diarios vs. Curva Normal",
            xaxis_title="Rendimiento",
            yaxis_title="Densidad",
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)

# -----------------------------------------------------------------------------
# MÓDULO 2: VAR HISTÓRICO
# -----------------------------------------------------------------------------
with tab2:
    st.header("VaR Histórico")
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown(f"""
        **Metodología:** Percentil empírico de la serie histórica de rendimientos sin imponer forma paramétrica.

        - **Ventana utilizada:** `{ventana_dias}` días hábiles
        - **Horizonte:** `{horizonte}` día(s) hábil(es)
        """)
        st.metric(
            label=f"VaR Histórico {nivel_confianza*100:.1f}% ({horizonte}d hábil)",
            value=f"${res.get('var_hist_mon', 0.0):,.2f} USD",
            delta=f"{res.get('var_hist_pct', 0.0):.2%}",
            delta_color="inverse"
        )

    with col2:
        serie_h = res.get("rendimientos_h", rendimientos_portafolio)
        corte_hist = res.get("percentil_hist", float(np.percentile(serie_h, (1 - nivel_confianza) * 100)))
        fig_hist = px.histogram(
            serie_h,
            nbins=60,
            title=f"Distribución Histórica ({horizonte}d hábil)",
            labels={"value": "Rendimiento"},
            template="plotly_white"
        )
        fig_hist.add_vline(
            x=corte_hist,
            line_dash="solid",
            line_width=3,
            annotation_text=f"VaR Histórico: {corte_hist:.2%}",
            annotation_position="top left"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# -----------------------------------------------------------------------------
# MÓDULO 3: CVAR
# -----------------------------------------------------------------------------
with tab3:
    st.header("CVaR (Expected Shortfall)")
    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("""
        **Metodología:** Promedio de las pérdidas que superan el umbral del VaR en la cola inferior de la distribución.
        """)
        st.metric(
            label=f"CVaR {nivel_confianza*100:.1f}% ({horizonte}d hábil)",
            value=f"${res.get('cvar_mon', 0.0):,.2f} USD",
            delta=f"{res.get('cvar_pct', 0.0):.2%}",
            delta_color="inverse"
        )

    with col2:
        serie_h = res.get("rendimientos_h", rendimientos_portafolio)
        corte_hist = res.get("percentil_hist", float(np.percentile(serie_h, (1 - nivel_confianza) * 100)))
        cvar_pct = abs(float(res.get("cvar_pct", 0.0)))
        fig_cvar = go.Figure()
        fig_cvar.add_trace(go.Histogram(x=serie_h, nbinsx=50, name="Rendimientos"))
        fig_cvar.add_vline(x=corte_hist, line_dash="solid", line_width=2, annotation_text="Umbral VaR")
        fig_cvar.add_vline(x=-cvar_pct, line_dash="dash", line_width=3, annotation_text="CVaR")
        fig_cvar.update_layout(title="Cola de Pérdidas y CVaR", template="plotly_white")
        st.plotly_chart(fig_cvar, use_container_width=True)

# -----------------------------------------------------------------------------
# MÓDULO 4: ANÁLISIS ESTADÍSTICO DE LOS ACTIVOS
# -----------------------------------------------------------------------------
with tab4:
    st.header("Análisis Estadístico de los Activos")
    if isinstance(rendimientos, pd.DataFrame) and not rendimientos.empty:
        stats_df = pd.DataFrame({
            "Peso": pd.Series(pesos, index=rendimientos.columns),
            "Media Diaria": rendimientos.mean(),
            "Volatilidad Diaria": rendimientos.std(ddof=1),
            "Volatilidad Anualizada (252d)": rendimientos.std(ddof=1) * np.sqrt(252),
            "Asimetría (Skew)": rendimientos.skew(),
            "Curtosis (Excess)": rendimientos.kurt(),
            "Mínimo Diario": rendimientos.min(),
            "Máximo Diario": rendimientos.max()
        })
        st.dataframe(
            stats_df.style.format({
                "Peso": "{:.2%}",
                "Media Diaria": "{:.4%}",
                "Volatilidad Diaria": "{:.4%}",
                "Volatilidad Anualizada (252d)": "{:.2%}",
                "Asimetría (Skew)": "{:.2f}",
                "Curtosis (Excess)": "{:.2f}",
                "Mínimo Diario": "{:.2%}",
                "Máximo Diario": "{:.2%}"
            }),
            use_container_width=True
        )
        st.subheader("Matriz de Correlación")
        fig_corr = px.imshow(rendimientos.corr(), text_auto=".2f", aspect="auto", title="Correlación entre ETFs")
        st.plotly_chart(fig_corr, use_container_width=True)
    else:
        st.info("Conecta el DataFrame de rendimientos por activo desde `obtener_rendimientos` para ver el desglose estadístico.")

# -----------------------------------------------------------------------------
# MÓDULO 5: PRUEBAS DE ESTRÉS
# -----------------------------------------------------------------------------
with tab5:
    st.header("Pruebas de Estrés")
    stress_res = res.get("stress_tests")
    if stress_res is not None:
        st.dataframe(stress_res, use_container_width=True)
    else:
        choques = {
            "Shock Bajista Moderado (-5% portafolio)": -0.05,
            "Corrección Severa (-10% portafolio)": -0.10,
            "Evento Extremo de Mercado (-20% portafolio)": -0.20,
        }
        df_stress = pd.DataFrame([
            {
                "Escenario": nombre,
                "Retorno del Escenario": f"{shock:.2%}",
                "Pérdida Estimada (USD)": f"${capital * shock:,.2f}",
                "Valor Post-Estrés (USD)": f"${capital * (1 + shock):,.2f}"
            }
            for nombre, shock in choques.items()
        ])
        st.table(df_stress)

# -----------------------------------------------------------------------------
# MÓDULO 6: BACKTESTING
# -----------------------------------------------------------------------------
with tab6:
    st.header("Backtesting de Estimaciones de Pérdida")
    bt_res = res.get("backtesting")
    if isinstance(bt_res, dict):
        c1, c2, c3 = st.columns(3)
        c1.metric("Excepciones Observadas", bt_res.get("excepciones", 0))
        c2.metric("Excepciones Esperadas", f"{bt_res.get('excepciones_esperadas', 0.0):.2f}")
        c3.metric("Tasa de Excepción", f"{bt_res.get('tasa_excepcion', 0.0):.2%}")
    else:
        serie = np.asarray(rendimientos_portafolio, dtype=float)
        var_serie = float(res.get("var_hist_pct", 0.0))
        excepciones = int(np.sum(serie < -var_serie))
        esperadas = len(serie) * (1.0 - nivel_confianza)
        c1, c2, c3 = st.columns(3)
        c1.metric("Observaciones Evaluadas", len(serie))
        c2.metric("Excepciones (Pérdida > VaR)", excepciones)
        c3.metric("Excepciones Esperadas", f"{esperadas:.2f}")