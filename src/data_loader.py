# src/data_loader.py
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import datetime

@st.cache_data
def descargar_datos(lista_tickers, dias_atras):
    """
    Descarga precios de cierre ajustados/de cierre desde Yahoo Finance.
    """
    fecha_fin = datetime.date.today()
    fecha_inicio = fecha_fin - datetime.timedelta(days=int(dias_atras * 1.5)) # Buffer adicional
    try:
        data = yf.download(lista_tickers, start=fecha_inicio, end=fecha_fin)['Close']
        data = data.dropna()
        return data
    except Exception as e:
        st.error(f"Error al descargar datos: {e}")
        return pd.DataFrame()

def obtener_rendimientos(tickers, ventana_dias, pesos):
    """
    Obtiene precios, los limpia según la ventana requerida y calcula
    los rendimientos logarítmicos individuales y del portafolio.
    """
    precios = descargar_datos(tickers, ventana_dias)

    if precios.empty or len(precios) < ventana_dias:
        st.warning("Datos insuficientes extraídos de Yahoo Finance para cubrir la ventana temporal. Se expandirá dinámicamente la muestra.")
        precios = yf.download(tickers, period="5y")['Close'].dropna()

    if len(tickers) == 1:
        precios = pd.DataFrame(precios)
        precios.columns = tickers

    precios_ventana = precios.tail(ventana_dias)
    rendimientos = np.log(precios_ventana / precios_ventana.shift(1)).dropna()

    array_pesos = np.array(pesos)
    rendimientos_portafolio = rendimientos.dot(array_pesos)

    return rendimientos, rendimientos_portafolio