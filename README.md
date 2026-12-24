# Prediccion de Precios de Acciones con LSTM (PyTorch)

Modelo de prediccion de precios bursatiles usando una red neuronal LSTM (Long Short-Term Memory) con PyTorch. Descarga datos historicos via `yfinance`, calcula indicadores tecnicos (RSI, EMA, Volumen) y predice el retorno de los proximos 7 dias con analisis de senales.

---

## Como usarlo?

### Opcion 1 — Notebook interactivo (.ipynb)

1. Abri `lstm_prediccion_acciones.ipynb` en [Google Colab](https://colab.research.google.com/) o Jupyter Notebook
2. Ejecuta la **celda 1** para instalar las dependencias
3. Ejecuta la **celda 2** para cargar el visualizador
4. Ingresa el ticker de la accion (ej: `TSLA`, `AAPL`, `GOOGL`)
5. Selecciona la fecha de inicio para el entrenamiento
6. Hace click en **Establecer prediccion**

### Opcion 2 — Script por terminal (.py)

```bash
python lstm_prediccion_acciones.py
```

Te pide el ticker y la fecha de inicio por consola.

> Requiere Python 3.12 (PyTorch no soporta Python 3.14 todavia).

---

## Que muestra?

### Senales de analisis

```
Precio actual: $354.72 | EMA 20: $368.07 | EMA 50: $365.36 | EMA 200: $377.29
Senal EMA:     Tendencia BAJISTA: precio por debajo de EMA 20 y EMA 50
Senal RSI:     Zona NEUTRAL (RSI 48.2)  [sobrecompra >70 | sobreventa <30]
Senal Volumen: Volumen ALTO (1.8x promedio 20d) — confirma movimiento

--- Prediccion proximos 7 dias (intervalo 80%) ---
  <fecha>:  $<precio> (<retorno acumulado>)  [$<inferior> - $<superior>]
  ...
```

- **Senal EMA**: tendencia alcista, bajista o mixta segun precio vs EMA 20 y EMA 50
- **Senal RSI**: sobrecompra (>70), sobreventa (<30), o zona alcista/bajista/neutral
- **Senal Volumen**: volumen del dia vs promedio de 20 dias (alto confirma movimiento, bajo sugiere debilidad)

### Graficos

**Grafico 1 — Historial completo**
Precio de cierre ajustado desde el inicio de los datos disponibles.

**Grafico 2 — Prediccion LSTM**
Ultimos 30 dias reales + prediccion a 7 dias con su intervalo del 80%, con indicadores EMA 20, EMA 50 y EMA 200 superpuestos.

**Grafico 3 — Evaluacion walk-forward**
Precio real, prediccion de la LSTM a 1 dia y baseline "manana = hoy" en el tramo de test.

---

## Evaluacion

El ultimo 20% de los datos se recorre dia por dia (walk-forward): en cada paso el modelo solo ve el pasado, predice y se compara con el precio real. Se informan RMSE y MAE en USD, de 1 a 7 dias adelante, junto a los del baseline "el precio no cambia". **Si la LSTM no le gana al baseline, su pronostico no aporta informacion.**

- **Reentrenamiento**: desde cero cada 20 dias de mercado. Con `REENTRENAR_CADA = 1` se reentrena todos los dias, pero tarda unas 20 veces mas.
- **Sin fuga de datos**: el escalador se ajusta solo con train. El ultimo 10% de los datos de ajuste es validacion y se usa solo para early stopping.
- **Intervalos**: salen del error que la LSTM no supero en el 80% de los casos del walk-forward a cada horizonte, medido en relacion a la volatilidad de ese momento y ajustado a la actual. Son aproximados: con pocos dias de test, o si la volatilidad cambia de golpe, cubren menos del 80%.
- **Minimo de datos**: 100 dias de mercado desde la fecha de inicio. Conviene usar dos anos o mas: con pocos meses la evaluacion tiene muy pocos dias.
- **Reproducibilidad**: semilla fija (`SEMILLA = 42`).

---

## Modelo

- **Arquitectura**: LSTM (64 unidades) → Dropout (0.2) → Dense (1)
- **Framework**: PyTorch
- **Optimizador**: Adam
- **Funcion de perdida**: MSE
- **EarlyStopping**: manual, patience=10, restaura mejores pesos
- **Ventana de secuencia**: 7 dias
- **Forecast**: autoregresivo, recalcula los indicadores en cada paso con el historial completo; fechas en dias habiles (no contempla feriados)
- **Target**: retorno logaritmico del dia siguiente, que se reconvierte a precio
- **Escalado**: StandardScaler, ajustado solo con train

### Features de entrada

| Feature | Descripcion |
|---------|-------------|
| Retorno | Retorno logaritmico diario del cierre ajustado |
| Volumen relativo | Volumen del dia / promedio de 20 dias |
| RSI (14) | Indice de Fuerza Relativa |
| Distancia a EMA 20, 50 y 200 | Diferencia logaritmica entre el precio y cada media movil (3 features) |

---

## Dependencias

```
yfinance
torch
scikit-learn
pandas
numpy
matplotlib
ipywidgets        # solo para el notebook
```

Instalacion rapida:

```bash
pip install yfinance torch scikit-learn pandas numpy matplotlib
```

> En Google Colab se instalan automaticamente con la primera celda del notebook.

---

## Estructura del repositorio

```
├── lstm_prediccion_acciones.ipynb   # Notebook con visualizador interactivo (widgets)
├── lstm_prediccion_acciones.py     # Script para ejecutar por terminal
└── README.md
```

---

## Advertencia

Este proyecto es de caracter **educativo**. Las predicciones generadas por el modelo no constituyen asesoramiento financiero y no deben usarse para tomar decisiones de inversion.

---

## Scoring de CEDEARs (en desarrollo)

La carpeta `scoring/` contiene un modelo nuevo, independiente del LSTM: ordena 98 acciones de EE. UU. con CEDEAR segun su chance de rendir mas que la mediana del grupo en los proximos 3 meses. Por ahora incluye los datos y la validacion; las features y los modelos vienen despues.

```bash
pip install -r requirements-scoring.txt
python -m scoring.build    # baja precios y balances, los controla y guarda cache/muestra.pkl
python -m pytest           # controles contra fuga de datos
```

- **Precios**: Yahoo Finance. Se guardan en `cache/`; `--actualizar` los vuelve a bajar.
- **Balances**: API de la SEC. Cada dato se usa desde el dia siguiente a su presentacion. La SEC pide identificarse: se puede definir `SEC_USER_AGENT` con un contacto propio.
- **Validacion**: un corte por anio, entrenando solo con el pasado y dejando 3 meses de separacion. 2015-2020 para tunear, 2021-2023 para elegir el modelo y 2024 en adelante como prueba final, que se usa una sola vez.
- **Limitacion**: el universo son empresas que existen hoy, asi que los resultados historicos son optimistas.
