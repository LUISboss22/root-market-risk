# Motor de Riesgo de Mercado: VaR y CVaR

Dashboard interactivo en Streamlit para medir el riesgo de un portafolio de acciones con **VaR Paramétrico, VaR Histórico y **CVaR (Expected Shortfall)**, con un comparador entre metodologías.

![Dashboard](screenshots/dashboard.png)

## Funcionalidades
- Portafolio configurable: tickers de Yahoo Finance (ej. `QQQ`), pesos equitativos o manuales y capital invertido
- VaR paramétrico (varianza-covarianza) con prueba de normalidad
- VaR histórico (simulación histórica, no paramétrico)
- VaR Monte Carlo con número de simulaciones configurable (Pendiente)
- CVaR / Expected Shortfall para riesgo de cola
- Nivel de confianza (90/95/99%), horizonte (1/5/10 días) y ventana histórica ajustables
- Comparador de métodos con tabla y gráfica

## Instalación
```bash
git clone https://github.com/LUISboss22/market-risk-var-cvar.git
cd market-risk-var-cvar
pip install -r requirements.txt
streamlit run app.py
```

## Estructura
```
app.py            # Interfaz Streamlit
src/data_loader.py  # Descarga de precios y rendimientos
src/classes.py      # Motor de riesgo (VaR, CVaR)
```

## Tecnologías
Python, Streamlit, Pandas, NumPy, SciPy, Plotly, yfinance

## Autor
Luis Fernando Reyes | [LinkedIn](https://www.linkedin.com/in/luis-fernando-r-rmz12)
