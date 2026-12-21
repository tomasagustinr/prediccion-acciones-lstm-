# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn


# ── Configuracion ────────────────────────────────────────────────────────────

SEMILLA = 42
# Todas relativas, para que no dependan del nivel de precio. RETORNO va primero: es el target.
FEATURES = ['RETORNO', 'VOLUMEN_REL', 'RSI', 'DIST_EMA_20', 'DIST_EMA_50', 'DIST_EMA_200']
PROP_TEST = 0.2         # tramo final reservado para la evaluacion walk-forward
PROP_VAL = 0.1          # final de los datos de ajuste, solo para early stopping
REENTRENAR_CADA = 20    # dias de mercado entre reentrenamientos (1 = todos los dias)
NIVEL_INTERVALO = 0.8   # cobertura nominal de los intervalos del pronostico
MIN_DIAS = 100          # minimo de dias de mercado desde la fecha de inicio


# ── Modelo LSTM en PyTorch ───────────────────────────────────────────────────

class LSTMModel(nn.Module):
    def __init__(self, n_features, hidden_size=64):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


# ── Funciones ────────────────────────────────────────────────────────────────

def descargar_datos(ticker):
    df = yf.download(
        tickers=ticker,
        period='max',
        progress=False,
        auto_adjust=False
    )

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.droplevel(1)
    df = df.reset_index()
    df['Stock'] = ticker

    if 'Adj Close' not in df.columns:
        if 'Close' in df.columns:
            df['Adj Close'] = df['Close']
        else:
            raise ValueError(f'No se encontró columna de precio de cierre para {ticker}')

    df = df.rename(columns={
        'Open': '1. Open', 'High': '2. High', 'Low': '3. Low',
        'Close': '4. Close', 'Volume': '5. Volume',
        'Adj Close': '7. Adj Close', 'Stock': '6. Stock'
    })
    df = df.drop(columns=['1. Open', '2. High', '3. Low', '4. Close'], errors='ignore')
    return df


def calcular_rsi(series, periodo=14):
    delta = series.diff()
    ganancia = delta.where(delta > 0, 0.0)
    perdida = -delta.where(delta < 0, 0.0)
    avg_ganancia = ganancia.rolling(window=periodo, min_periods=1).mean()
    avg_perdida = perdida.rolling(window=periodo, min_periods=1).mean()
    rs = avg_ganancia / avg_perdida
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def calcular_indicadores(data):
    data = data.copy()
    data['EMA_20'] = data['7. Adj Close'].ewm(span=20, adjust=False).mean()
    data['EMA_50'] = data['7. Adj Close'].ewm(span=50, adjust=False).mean()
    data['EMA_200'] = data['7. Adj Close'].ewm(span=200, adjust=False).mean()
    data['RSI'] = calcular_rsi(data['7. Adj Close'])

    log_precio = np.log(data['7. Adj Close'])
    data['RETORNO'] = log_precio.diff().fillna(0.0)
    volumen_medio = data['5. Volume'].rolling(20, min_periods=1).mean()
    data['VOLUMEN_REL'] = (data['5. Volume'] / volumen_medio).fillna(1.0)
    for span in (20, 50, 200):
        data[f'DIST_EMA_{span}'] = log_precio - np.log(data[f'EMA_{span}'])
    data['VOLATILIDAD'] = np.sqrt((data['RETORNO'] ** 2).ewm(span=20, adjust=False).mean())
    return data


def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length, 0])
    return np.array(X), np.array(y)


def entrenar_modelo(valores, seq_length=7, epochs=100, semilla=SEMILLA):
    """Entrena con `valores` (filas = dias, columnas = FEATURES), que debe contener solo pasado.

    El ultimo PROP_VAL se usa solo para early stopping: ni los pesos ni los
    el escalador se ajustan con el.
    """
    np.random.seed(semilla)
    torch.manual_seed(semilla)

    n_val = max(1, int(PROP_VAL * (len(valores) - seq_length)))
    corte = len(valores) - n_val

    scaler = StandardScaler().fit(valores[:corte])

    X, y = create_sequences(scaler.transform(valores), seq_length)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    n_train = corte - seq_length
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    model = LSTMModel(n_features=valores.shape[1])
    optimizer = torch.optim.Adam(model.parameters())
    criterion = nn.MSELoss()

    # Entrenamiento con EarlyStopping manual
    best_val_loss = float('inf')
    best_state = None
    patience_counter = 0
    patience = 10
    batch_size = 16

    for epoch in range(epochs):
        model.train()
        indices = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            batch_idx = indices[start:start + batch_size]
            optimizer.zero_grad()
            loss = criterion(model(X_train[batch_idx]), y_train[batch_idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val), y_val).item()

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, scaler


def pronosticar(modelo, historial, seq_length=7, dias=7):
    """Precios pronosticados para los `dias` dias de mercado que siguen a `historial`.

    El modelo predice el retorno de cada dia, que se aplica sobre el ultimo precio.
    `historial` debe ser la serie completa, no solo desde la fecha de inicio: asi
    las EMAs de cada paso se calculan igual que en el entrenamiento.
    """
    model, scaler = modelo
    precios = historial['7. Adj Close'].tolist()
    volumenes = historial['5. Volume'].tolist()

    for _ in range(dias):
        extendido = calcular_indicadores(
            pd.DataFrame({'7. Adj Close': precios, '5. Volume': volumenes}))
        ventana = scaler.transform(extendido[FEATURES].to_numpy(dtype=float)[-seq_length:])
        with torch.no_grad():
            pred_scaled = model(torch.tensor(ventana, dtype=torch.float32).unsqueeze(0)).item()
        retorno = pred_scaled * scaler.scale_[0] + scaler.mean_[0]
        precios.append(precios[-1] * np.exp(retorno))
        volumenes.append(np.mean(volumenes[-20:]))  # volumen futuro desconocido: el promedio
    return np.array(precios[-dias:])


def evaluar_walk_forward(data, inicio, seq_length=7, dias=7, epochs=100,
                         reentrenar_cada=REENTRENAR_CADA, semilla=SEMILLA):
    """Recorre el tramo de test dia por dia, usando en cada paso solo datos anteriores.

    Para cada dia pronostica los `dias` siguientes y los compara con el precio real y
    con el baseline ingenuo (el ultimo precio conocido se mantiene). El modelo se
    reentrena desde cero cada `reentrenar_cada` dias con todo el pasado disponible.
    """
    n = len(data)
    n_test = int(PROP_TEST * (n - inicio - seq_length))
    primer_test = n - n_test
    precios = data['7. Adj Close'].to_numpy(dtype=float)

    # Fila = dia de test, columna = horizonte. NaN cuando el dia real todavia no existe.
    pred, real, naive = (np.full((n_test, dias), np.nan) for _ in range(3))
    for k, objetivo in enumerate(range(primer_test, n)):
        pasado = data.iloc[:objetivo]
        if k % reentrenar_cada == 0:
            modelo = entrenar_modelo(
                pasado[FEATURES].to_numpy(dtype=float)[inicio:], seq_length, epochs, semilla)
        h = min(dias, n - objetivo)
        pred[k, :h] = pronosticar(modelo, pasado, seq_length, h)
        real[k, :h] = precios[objetivo:objetivo + h]
        naive[k, :h] = precios[objetivo - 1]

    # Error relativo en unidades de la volatilidad que habia al momento de predecir
    volatilidad = data['VOLATILIDAD'].to_numpy()[primer_test - 1:n - 1, None]
    error_normalizado = np.abs(np.log(real / pred)) / volatilidad

    metricas = pd.DataFrame({
        'RMSE LSTM': np.sqrt(np.nanmean((pred - real) ** 2, axis=0)),
        'RMSE base': np.sqrt(np.nanmean((naive - real) ** 2, axis=0)),
        'MAE LSTM': np.nanmean(np.abs(pred - real), axis=0),
        'MAE base': np.nanmean(np.abs(naive - real), axis=0),
        'Margen': np.nanquantile(error_normalizado, NIVEL_INTERVALO, axis=0),
    }, index=pd.RangeIndex(1, dias + 1, name='Dias adelante'))

    serie = pd.DataFrame({
        'Date': data['Date'].to_numpy()[primer_test:],
        'Real': real[:, 0], 'LSTM': pred[:, 0], 'Naive': naive[:, 0],
    })
    return {'metricas': metricas, 'serie': serie}


def entrenar_y_predecir(df_stocks, ticker, fecha_inicio, seq_length=7, dias=7, epochs=100):
    data = df_stocks[df_stocks['6. Stock'] == ticker].copy()
    data.sort_values('Date', inplace=True)
    data.reset_index(drop=True, inplace=True)
    data = calcular_indicadores(data)

    data_lstm = data[data['Date'] >= pd.Timestamp(fecha_inicio)].reset_index(drop=True)
    if len(data_lstm) < MIN_DIAS:
        raise ValueError(
            f'Hay {len(data_lstm)} dias de mercado desde {fecha_inicio} y se necesitan al menos '
            f'{MIN_DIAS} para entrenar y evaluar. Elegi una fecha mas antigua.')
    inicio = len(data) - len(data_lstm)

    evaluacion = evaluar_walk_forward(data, inicio, seq_length, dias, epochs)

    # Modelo final: se entrena con todos los datos disponibles hasta hoy
    modelo = entrenar_modelo(data_lstm[FEATURES].to_numpy(dtype=float), seq_length, epochs)
    predictions = pronosticar(modelo, data, seq_length, dias)

    # Ancho del intervalo: error medido en el walk-forward a cada horizonte, ajustado a
    # la volatilidad actual
    margen = evaluacion['metricas']['Margen'].to_numpy() * data['VOLATILIDAD'].iloc[-1]
    df_future = pd.DataFrame({
        # Dias habiles: cada paso del modelo es un dia de mercado (no contempla feriados)
        'Date': pd.bdate_range(start=data['Date'].iloc[-1] + pd.Timedelta(days=1), periods=dias),
        '7. Adj Close': predictions,
        'Retorno': predictions / data['7. Adj Close'].iloc[-1] - 1,  # acumulado desde hoy
        'Inferior': predictions * np.exp(-margen),
        'Superior': predictions * np.exp(margen),
    })

    return data, data_lstm, df_future, evaluacion


def mostrar_evaluacion(evaluacion):
    metricas, serie = evaluacion['metricas'], evaluacion['serie']
    print(f'--- Evaluacion walk-forward ({len(serie)} dias, '
          f"{serie['Date'].iloc[0]:%Y-%m-%d} a {serie['Date'].iloc[-1]:%Y-%m-%d}) ---")
    print('Error en USD ("base" = suponer que el precio no cambia):')
    print(metricas[['RMSE LSTM', 'RMSE base', 'MAE LSTM', 'MAE base']].round(2).to_string())
    print()


def graficar(data, data_lstm, df_future, evaluacion, ticker):
    precio_actual = data['7. Adj Close'].iloc[-1]
    ema20_actual  = data['EMA_20'].iloc[-1]
    ema50_actual  = data['EMA_50'].iloc[-1]
    ema200_actual = data['EMA_200'].iloc[-1]
    rsi_actual = data['RSI'].iloc[-1]
    vol_actual = data['5. Volume'].iloc[-1]
    vol_promedio = data['5. Volume'].rolling(20).mean().iloc[-1]

    if precio_actual > ema20_actual and precio_actual > ema50_actual:
        senal_ema = 'Tendencia ALCISTA: precio por encima de EMA 20 y EMA 50'
    elif precio_actual < ema20_actual and precio_actual < ema50_actual:
        senal_ema = 'Tendencia BAJISTA: precio por debajo de EMA 20 y EMA 50'
    else:
        senal_ema = 'Tendencia MIXTA: precio entre EMA 20 y EMA 50'

    if rsi_actual > 70:
        senal_rsi = f'SOBRECOMPRA (RSI {rsi_actual:.1f}) — posible correccion bajista'
    elif rsi_actual < 30:
        senal_rsi = f'SOBREVENTA (RSI {rsi_actual:.1f}) — posible rebote alcista'
    elif rsi_actual > 60:
        senal_rsi = f'Zona ALCISTA (RSI {rsi_actual:.1f})'
    elif rsi_actual < 40:
        senal_rsi = f'Zona BAJISTA (RSI {rsi_actual:.1f})'
    else:
        senal_rsi = f'Zona NEUTRAL (RSI {rsi_actual:.1f})'

    ratio_vol = vol_actual / vol_promedio if vol_promedio > 0 else 0
    if ratio_vol > 1.5:
        senal_vol = f'Volumen ALTO ({ratio_vol:.1f}x promedio 20d) — confirma movimiento'
    elif ratio_vol < 0.5:
        senal_vol = f'Volumen BAJO ({ratio_vol:.1f}x promedio 20d) — movimiento debil'
    else:
        senal_vol = f'Volumen NORMAL ({ratio_vol:.1f}x promedio 20d)'

    print(f'Precio actual: ${precio_actual:.2f} | EMA 20: ${ema20_actual:.2f} | EMA 50: ${ema50_actual:.2f} | EMA 200: ${ema200_actual:.2f}')
    print(f'Senal EMA:     {senal_ema}')
    print(f'Senal RSI:     {senal_rsi}  [sobrecompra >70 | sobreventa <30]')
    print(f'Senal Volumen: {senal_vol}')

    print(f'\n--- Prediccion proximos {len(df_future)} dias (intervalo {NIVEL_INTERVALO:.0%}) ---')
    for _, row in df_future.iterrows():
        print(f"  {row['Date'].strftime('%Y-%m-%d')}:  ${row['7. Adj Close']:.2f} ({row['Retorno']:+.1%})"
              f"  [${row['Inferior']:.2f} - ${row['Superior']:.2f}]")
    print()
    mostrar_evaluacion(evaluacion)

    fig1, ax1 = plt.subplots(figsize=(14, 4))
    ax1.plot(data['Date'], data['7. Adj Close'],
             label='Precio Ajustado (Historico)', color='#1f77b4', linewidth=1.2)
    ax1.set_title(f'Historial del Precio Ajustado de {ticker}', fontsize=13)
    ax1.set_xlabel('Fecha')
    ax1.set_ylabel('Precio (USD)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    plt.show()

    fig2, ax2 = plt.subplots(figsize=(14, 4))
    ultimos = data_lstm[['Date', '7. Adj Close', 'EMA_20', 'EMA_50', 'EMA_200']].tail(30)
    ax2.plot(ultimos['Date'], ultimos['7. Adj Close'],
             label='Ultimos 30 dias reales', color='#1f77b4', linewidth=1.2)
    ax2.plot(ultimos['Date'], ultimos['EMA_20'],
             label='EMA 20', color='#ff7f0e', linewidth=1.2, linestyle='--')
    ax2.plot(ultimos['Date'], ultimos['EMA_50'],
             label='EMA 50', color='#2ca02c', linewidth=1.2, linestyle='--')
    ax2.plot(ultimos['Date'], ultimos['EMA_200'],
             label='EMA 200', color='#9467bd', linewidth=1.2, linestyle='--')
    ax2.plot(df_future['Date'], df_future['7. Adj Close'],
             label=f'Prediccion LSTM ({len(df_future)} dias)',
             color='#d62728', linewidth=2, linestyle='--', marker='o', markersize=5)
    ax2.fill_between(df_future['Date'], df_future['Inferior'], df_future['Superior'],
                     color='#d62728', alpha=0.15, label=f'Intervalo {NIVEL_INTERVALO:.0%}')
    ax2.axvline(x=data_lstm['Date'].iloc[-1], color='gray', linestyle=':', linewidth=1,
                label='Hoy')
    ax2.set_title(f'Prediccion LSTM para {ticker} (proximos {len(df_future)} dias)', fontsize=13)
    ax2.set_xlabel('Fecha')
    ax2.set_ylabel('Precio (USD)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    plt.show()

    serie = evaluacion['serie']
    fig3, ax3 = plt.subplots(figsize=(14, 4))
    ax3.plot(serie['Date'], serie['Real'], label='Precio real', color='#1f77b4', linewidth=1.2)
    ax3.plot(serie['Date'], serie['LSTM'], label='Prediccion LSTM a 1 dia',
             color='#d62728', linewidth=1.2, linestyle='--')
    ax3.plot(serie['Date'], serie['Naive'], label='Baseline (manana = hoy)',
             color='gray', linewidth=1, linestyle=':')
    ax3.set_title(f'Evaluacion walk-forward de {ticker}', fontsize=13)
    ax3.set_xlabel('Fecha')
    ax3.set_ylabel('Precio (USD)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    fig3.tight_layout()
    plt.show()


# ── Ejecucion ────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    ticker = input('Introduce el ticker (ej: AAPL, TSLA): ').strip().upper()

    if not ticker or not all(c.isalnum() or c == '-' for c in ticker):
        print('Ticker invalido. Usa solo letras, numeros y guiones (ej: AAPL, BRK-B).')
        exit(1)

    fecha = input('Fecha de inicio para el modelo (YYYY-MM-DD, default 2024-01-01): ').strip()
    if not fecha:
        fecha = '2024-01-01'

    print(f'\nDescargando datos de {ticker}...')
    try:
        df_stocks = descargar_datos(ticker)
    except Exception as e:
        print(f'Error al descargar datos: {e}')
        exit(1)

    if df_stocks.empty or ticker not in df_stocks['6. Stock'].values:
        print(f'Ticker "{ticker}" no encontrado. Verifica que sea un simbolo valido.')
        exit(1)

    print('Entrenando y evaluando modelo LSTM (puede tardar unos minutos)...')
    try:
        data, data_lstm, df_future, evaluacion = entrenar_y_predecir(df_stocks, ticker, fecha)
    except ValueError as e:
        print(f'Error: {e}')
        exit(1)

    print('Listo!\n')
    graficar(data, data_lstm, df_future, evaluacion, ticker)
