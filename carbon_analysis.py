import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import het_arch
from arch import arch_model
import scipy.stats as stats

def run_analysis():
    with open('econometric_results.txt', 'w', encoding='utf-8') as f:
        f.write("=== REPORTE ECONOMÉTRICO: MERCADOS DE CARBONO (EU ETS PROXY) ===\n\n")
        
        # 1. Obtener Datos
        ticker = "KRBN"
        print(f"Descargando datos para {ticker}...")
        data = yf.download(ticker, start="2020-07-01", end="2026-06-01")

        if data.empty:
            print("Error: No se pudieron descargar los datos.")
            return

        try:
            prices = data['Adj Close', 'KRBN'].dropna()
        except KeyError:
            try:
                prices = data['Adj Close'].iloc[:, 0].dropna()
            except KeyError:
                prices = data['Close'].iloc[:, 0].dropna()

        returns = np.log(prices / prices.shift(1)).dropna()

        f.write("1. PRUEBAS DE ESTACIONARIEDAD (Augmented Dickey-Fuller)\n")
        f.write("-" * 60 + "\n")
        adf_returns = adfuller(returns.squeeze())
        f.write(f"ADF sobre Retornos Logarítmicos:\n")
        f.write(f"  Estadístico: {adf_returns[0]:.4f}, p-value: {adf_returns[1]:.4e}\n")
        f.write(f"  Conclusión: {'Estacionaria' if adf_returns[1] < 0.05 else 'No estacionaria'}\n\n")

        returns_demeaned = returns.squeeze() - returns.squeeze().mean()

        f.write("2. SELECCIÓN DE MODELO GARCH (Asumiendo colas pesadas: T-Student)\n")
        f.write("-" * 60 + "\n")
        print("Ajustando modelos GARCH(p,q) con distribución T de Student para capturar Cisnes Negros...")
        
        best_aic = np.inf
        best_model = None
        best_p, best_q = 0, 0
        
        returns_scaled = returns_demeaned * 100 
        
        for p in [1, 2]:
            for q in [1, 2]:
                try:
                    # USAMOS DISTRIBUCIÓN T-STUDENT ('t') EN VEZ DE NORMAL PARA CAPTURAR COLAS PESADAS
                    am = arch_model(returns_scaled, vol='Garch', p=p, o=0, q=q, dist='t')
                    res = am.fit(disp='off')
                    f.write(f"GARCH({p},{q}) t-Student -> AIC: {res.aic:.4f} | BIC: {res.bic:.4f}\n")
                    
                    if res.aic < best_aic:
                        best_aic = res.aic
                        best_model = res
                        best_p, best_q = p, q
                except Exception as e:
                    f.write(f"GARCH({p},{q}) falló en converger: {e}\n")

        f.write(f"\n=> MODELO ÓPTIMO SELECCIONADO: GARCH({best_p},{best_q}) con T-Student\n")
        f.write(best_model.summary().as_text())
        
        # --- FASE 3: CALCULO DE RIESGO (FHS - Filtered Historical Simulation) ---
        print("Calculando VaR/CVaR usando Simulación Histórica Filtrada para evitar sesgo distribucional...")
        f.write("\n\n3. ANÁLISIS DE RIESGO: CARBON VaR & CVaR (Simulación Histórica Filtrada)\n")
        f.write("-" * 60 + "\n")
        
        conditional_volatility = best_model.conditional_volatility / 100
        mean_return = returns.squeeze().mean()
        
        # Obtenemos los residuos estandarizados empíricos (esto no asume NINGUNA distribución teórica, toma lo real)
        std_resid = (best_model.resid / best_model.conditional_volatility).dropna()
        
        # Calculamos el cuantil empírico al 5% (nuestro z_95 histórico)
        alpha_95 = 0.05
        empirical_q95 = np.percentile(std_resid, alpha_95 * 100)
        
        # Calculamos la media de los peores escenarios (excedencias) para el CVaR empírico
        worst_scenarios = std_resid[std_resid < empirical_q95]
        empirical_cvar95 = worst_scenarios.mean()
        
        # Re-escalamos usando la volatilidad condicional de cada día
        var_95 = mean_return + empirical_q95 * conditional_volatility
        cvar_95 = mean_return + empirical_cvar95 * conditional_volatility
        
        risk_df = pd.DataFrame({
            'Returns': returns.squeeze(),
            'Volatility': conditional_volatility,
            'VaR_95': var_95,
            'CVaR_95': cvar_95
        }, index=returns.index)
        
        violations_var = risk_df[risk_df['Returns'] < risk_df['VaR_95']]
        violation_rate = len(violations_var) / len(risk_df) * 100
        
        # Test de normalidad para evidenciar colas pesadas
        kurtosis = stats.kurtosis(returns.squeeze())
        skewness = stats.skew(returns.squeeze())
        f.write(f"Test de Momentos de la Serie:\n")
        f.write(f"  Asimetría (Skewness): {skewness:.4f} (Mercado sesgado hacia {'pérdidas' if skewness < 0 else 'ganancias'})\n")
        f.write(f"  Curtosis: {kurtosis:.4f} (>3 indica Colas Pesadas / Cisnes Negros muy frecuentes)\n\n")

        f.write(f"Métricas al 95% de Confianza (FHS):\n")
        f.write(f"  VaR Promedio Diario: {risk_df['VaR_95'].mean() * 100:.2f}%\n")
        f.write(f"  CVaR Promedio Diario (Riesgo de Cola Extremo): {risk_df['CVaR_95'].mean() * 100:.2f}%\n")
        f.write(f"  Tasa empírica de excedencias del VaR: {violation_rate:.2f}% (Esperado: 5.00%)\n")
        f.write(f"\nInterpretación FHS:\nAl abandonar el supuesto de normalidad y usar la Simulación Histórica Filtrada, nuestro CVaR ({abs(risk_df['CVaR_95'].mean() * 100):.2f}%) captura fielmente los peores shocks reales del mercado (Cisnes Negros), evitando la subestimación del riesgo.\n")

        # Plot de VaR FHS
        plt.figure(figsize=(14, 6))
        plt.plot(risk_df.index, risk_df['Returns'], color='gray', alpha=0.5, label='Retornos Logarítmicos')
        plt.plot(risk_df.index, risk_df['VaR_95'], color='orange', label='VaR (95%) - FHS T-Student')
        plt.plot(risk_df.index, risk_df['CVaR_95'], color='darkred', linestyle='--', label='CVaR (95%) - FHS Tail Risk')
        plt.title('Riesgo Extremo en Mercados de Carbono: Modelado de Cisnes Negros (FHS)')
        plt.xlabel('Fecha')
        plt.ylabel('Retorno / VaR')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig('05_black_swan_var_plot.png')
        print("-> Gráfico de VaR/CVaR (FHS) guardado como '05_black_swan_var_plot.png'")

    print("-> ¡Fase 3 (Black Swan Edition) completada! Resultados exportados.")

if __name__ == "__main__":
    run_analysis()
