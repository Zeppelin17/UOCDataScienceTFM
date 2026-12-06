# UOC Data Science TFM

Estudio de aprendizaje automático como filtro de las señales de momentum y reversión. El desarrollo utiliza datos mensuales de **1927–1989**. La evaluación final abarca de enero de 1990 a septiembre de 2026 con el protocolo fijado en desarrollo.

El trabajo se ejecuta mediante **notebooks**, sin CLI ni archivos de configuración. Los cuadernos muestran las fuentes, los periodos y los supuestos; las funciones reutilizables están en `src/tfm`.

La estructura de entrega reúne seis cuadernos de desarrollo y uno de evaluación final. [Estructura de los cuadernos](docs/estructura_notebooks.md)

## Cómo empezar

Con Python 3.11 o posterior, desde la raíz del repositorio:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,notebooks,models]"
```

En PowerShell, activa el entorno con `.venv\Scripts\Activate.ps1`. El extra `models` incorpora scikit-learn y SciPy para el modelado e `interpret-core` para EBM. Si ya tenías el entorno de notebooks, actualiza el extra con `python -m pip install -e ".[models]"`. Los cuadernos 01–04 y las secciones de calendario del 05 se pueden ejecutar con el extra `notebooks`.

Para reproducir el entorno verificado, crea el entorno virtual con **Python 3.14** y ejecuta `python -m pip install -c requirements-lock.txt -e ".[dev,notebooks,models]"`. El fichero fija las versiones del flujo base, pytest y modelado verificadas en macOS. NumPy y SciPy requieren Python 3.12 como mínimo en las versiones fijadas. Las dependencias específicas de Jupyter se instalan con el extra `notebooks`.

Abre los cuadernos con un editor compatible con Jupyter, selecciona el Python de `.venv`, reinicia el kernel y ejecuta las celdas en orden. Pueden ejecutarse desde la raíz del proyecto o desde `notebooks/`.

| Cuaderno | Qué hace | Entradas necesarias |
|---|---|---|
| [01 Datos y fuentes](notebooks/01_datos_y_fuentes.ipynb) | Prepara Shiller, señales, RF y componentes de rentabilidad. Incluye un diagnóstico opcional de fuentes | Reutiliza originales, descarga Shiller y French si faltan o admite archivos locales |
| [02 Estrategias de referencia](notebooks/02_estrategias_de_referencia.ipynb) | Simula las cuentas básicas, la sensibilidad a costes y dividendos, el veto bajista y el escalado por volatilidad | Tablas del 01 |
| [03 Características y etiquetas](notebooks/03_caracteristicas_y_etiquetas.ipynb) | Construye diez entradas y etiqueta cada operación mensual frente al efectivo, con una sensibilidad al coste de negociación | Tablas del 01 y originales de industrias y crédito |
| [04 Análisis exploratorio](notebooks/04_analisis_exploratorio.ipynb) | Prepara diez variables y examina ocho de régimen mediante HAC, BH al 10 %, terciles, subperiodos y sombras | Haber ejecutado 01 → 03 |
| [05 Modelado y validación temporal](notebooks/05_modelado_y_validacion_temporal.ipynb) | Prepara los calendarios y compara las logísticas, el bosque, boosting y EBM | Tablas de 01 y 03, cribado del 04 para los compuestos y extra `models` para el ajuste |
| [06 Validación del filtro](notebooks/06_validacion_del_filtro.ipynb) | Evalúa las sombras, Clustered MDA, las cuentas y el sobreajuste del desarrollo | Tablas y registros de los cuadernos 01, 03, 04 y 05 según el bloque, y extra `models` |
| [Evaluación final](notebooks/evaluacion_final.ipynb) | Presenta el contraste de Sharpe, las cuentas netas y las métricas predictivas desde 1990. Incluye el ensayo sobre datos de desarrollo | Resultados archivados de `outputs/evaluacion_final/` para consultar la ejecución |

Para consultar la evaluación final, coloca sus siete tablas Parquet y el manifiesto `ejecucion.json` en `outputs/evaluacion_final/` y ejecuta las tres primeras secciones del cuaderno final. El cuaderno verifica las huellas SHA-256 de las tablas y muestra la ejecución guardada. Los originales de la evaluación se archivan en `data/raw/evaluacion_final/`, con su manifiesto `fuentes.json`. La reconstrucción requiere también los originales de industrias y crédito de `data/raw/diagnosis/` y las tablas de desarrollo identificadas en el manifiesto, con sus informes. Estas entradas y salidas se conservan fuera de Git. [Protocolo y alcance de la evaluación](docs/protocolo_evaluacion_final.md)

Para reproducir las simulaciones, ejecuta 01 → 02. El diagnóstico está al final del 01 y se activa desde su propia sección. El 03 prepara las diez características candidatas y conserva los 756 meses, de los que 749 tienen todas las variables completas. También genera la etiqueta central y la alternativa sin negociación sobre las mismas filas. El 04 implementa el cribado descrito en [Hipótesis y protocolo](docs/hipotesis_y_cribado.md), con preparación causal y una muestra común tras su calentamiento. Es descriptivo: no selecciona automáticamente variables ni estima habilidad fuera de muestra.

El 05 prepara dos [calendarios de validación](docs/plan_validacion_temporal.md), cada uno con seis bloques, quince combinaciones, purga de un mes y embargo de seis. El calendario de 120 meses alimenta los experimentos con compuestos. El calendario inicial alimenta la logística de diez variables y las comparaciones vinculadas a ese diseño.

La sección 3 del 05 ejecuta el [primer experimento de logística L2](docs/primer_modelo.md), con las diez candidatas, `C=1` y sin ponderación de clases ni búsqueda de parámetros. Guarda las cinco predicciones de validación por ejemplo y su media mensual, log-loss/AUC y coeficientes. La referencia es la frecuencia positiva del entrenamiento. El historial de intentos está en `outputs/experiments/logistic_trials.jsonl`. Sus sombras y la selección de grupos se presentan en las secciones 1 y 2 del 06.

La sección 1 del 06 aplica el [protocolo de sombras del modelo](docs/sombras_logistica.md). Desplaza juntas las diez características sobre los 713 meses comunes, conservando etiquetas, señales y particiones, y repite los ajustes para 642 desplazamientos con distancia circular mínima de 36 meses. Compara la mejora de log-loss original con el percentil 95 de las sombras; la AUC de las sombras es descriptiva. El criterio operativo se fija tras conocer el 05 y antes de calcular las sombras. No equivale a un contraste exacto o a demostrar rentabilidad. Guarda dos tablas y un historial separado en `outputs/experiments/logistic_shadow_trials.jsonl`, conservando las salidas originales del 05.

La sección 2 del 06 aplica la [selección interna mediante Clustered MDA](docs/seleccion_clustered_mda.md). Reserva el último bloque de cada entrenamiento exterior para seleccionar, agrupa con Spearman absoluto y enlace completo (umbral 0,70) sobre los otros tres, mide el aumento de log-loss al permutar cada grupo treinta veces y conserva los grupos con media positiva. Después reajusta con todo el entrenamiento exterior y evalúa sus bloques reservados. Si no queda ningún grupo, usa solo el intercepto. Guarda cinco tablas `mda_*` y el historial de la variante, y conserva la logística del 05 y sus sombras de la sección 1 del 06. La selección corresponde a esta variante de la logística. SciPy se declara como dependencia directa de modelado y ya estaba instalada con scikit-learn.

La sección 7 del 05 desarrolla la [comparación cronológica con y sin régimen](docs/validacion_walk_forward.md) prevista tras la guía del 15 de noviembre. Reentrena cada año con ventana expansiva y purga de un mes anterior, y prueba 1950–1989. M0 es la frecuencia positiva del entrenamiento; M1 utiliza retorno mensual y momentum 12–1; M2 añade volatilidad, retorno de 24 meses y drawdown; M3 añade mercado bajista × volatilidad. Conserva las mismas fechas, etiquetas y parámetros. Guarda las referencias y comparaciones de M0–M3, y diagnostica las tres retiradas individuales de M2 con las mismas condiciones. Las tablas identifican cada variante y sus métricas; los recuentos conservan años no estimables. La sección 8 [evalúa en CPCV los mismos seis candidatos](docs/cpcv_regimen.md) y muestra también el resumen de 1950–1989. La [evaluación económica del 06](docs/evaluacion_economica.md) usa las predicciones cronológicas y acepta señales solo con probabilidad mayor que 0,5, comparando cuentas continuas con las referencias. El 06 reúne también las sombras específicas y los controles de sobreajuste del desarrollo.

La sección 9 del 05 incorpora un [random forest pequeño](docs/random_forest.md), con 200 árboles, profundidad máxima tres y mínimo veinte observaciones por hoja. Compara RF_M1/RF_M2/RF_M3 en los mismos cuarenta años y con las mismas columnas y disponibilidad, incluyendo comparaciones con las logísticas M1/M2 correspondientes. Sus cuatro tablas `forest_walk_forward_*` conservan predicciones, métricas, diagnósticos y diferencias; M0 aparece una sola vez. La sección 4 del 06 compara la cuenta de reversión de RF_M1 con la logística y las referencias económicas.

## Supuestos y datos

La fuente principal es Shiller: **promedios mensuales nominales**, no cierres negociables ni precios de SPY. Se conservan 25 meses previos de calentamiento desde diciembre de 1924 y 756 meses de desarrollo. D es anualizado e interpolado: dividirlo entre doce es una aproximación contable retrospectiva, no un pago observado ni un predictor conocido entonces.

El escenario central utiliza capital normalizado 100, negociación del 0,10 % del nominal, préstamo del 1 % anual para cortos y dividendos aproximados incluidos. La sección de supuestos del 02 comparte estos valores entre las simulaciones. Si los cambias, ejecuta todo el 02 para mantener comparables las cuentas. En el mismo cuaderno se fijan la ventana de 12 meses y el objetivo de volatilidad del 12 %.

Las fuentes oficiales están fijadas en los lectores. `yfinance` sigue utilizándose en el diagnóstico de `^GSPC`. Las series no se empalman. Las [características](docs/caracteristicas.md) documentan fórmulas, unidades y retrasos. Consulta el [diagnóstico de fuentes](docs/diagnostico_fuentes.md) y las [decisiones y limitaciones](docs/decisiones.md).

## Archivos y arquitectura

```text
notebooks → fuentes y preparación → señales y componentes → simuladores → tablas y gráficos
```

```text
notebooks/                Recorrido explicativo y ejecución del estudio
src/tfm/
  data.py                 Preparación, lectura y guardado con nombres fijos
  sources/                Lectores y descargas
  preparation/            Normalización y controles de las fuentes
  signals/                Fórmulas de momentum y reversión
  returns.py              Precio, dividendo aproximado y RF
  simulation.py           Cuenta mensual y métricas
  sensitivity.py          Escenarios de costes y dividendos
  comparators.py          Filtro bajista
  volatility.py           Escalado por riesgo y comparación conjunta
  diagnostics.py          Cobertura de fuentes y contraste de medias/cierres
  features.py             Diez características con fechas de fuente explícitas
  labels.py               Etiquetas mensuales aisladas y sensibilidad de negociación
  screening.py            Preparación causal, regresiones HAC, BH, terciles y sombras
  validation.py           Calendario CPCV, purga, embargo y recuentos por regla
  logistic.py             Primer clasificador L2, probabilidades y registro de variantes
  model_shadows.py        Rotaciones conjuntas y comparación del modelo con sus sombras
  clustered_mda.py        División interna, grupos e importancia para la logística seleccionada
  walk_forward.py         Calendario anual y comparación cronológica M0–M3
  walk_forward_ablation.py Retiradas individuales de M2 y contribución condicionada
  cpcv_regime.py           Robustez CPCV de los seis candidatos fijados
  economics.py            Decisiones con umbral fijo y cuentas continuas cronológicas
  forest.py               Random forest pequeño y comparaciones cronológicas emparejadas
data/raw/                Originales locales (fuera de Git)
data/processed/          Tablas Parquet y resúmenes JSON (fuera de Git)
outputs/diagnosis/       Tablas del diagnóstico (fuera de Git)
outputs/experiments/     Historial científico de intentos de modelado (fuera de Git)
tests/                   Comprobaciones esenciales sin red
docs/                    Decisiones y hallazgos para documentar el TFM
```

Los JSON describen los resultados y sus supuestos: no se editan para dirigir la ejecución. Las tablas mantienen nombres fijos. Volver a preparar Shiller retira señales, componentes, características, etiquetas y simulaciones anteriores; preparar French retira componentes, etiquetas y simulaciones, conservando señales. Los bloques de simulación del 02 guardan sus resultados por separado. Regenerar señales, componentes o características retira también el conjunto etiquetado; vuelve a ejecutar la sección de etiquetas del 03 tras preparar sus entradas. Regenerar sus entradas, incluidas las etiquetas, retira las cinco tablas `screening_*` y sus informes; vuelve a ejecutar el 04. Esas mismas preparaciones retiran también las dos tablas `validation_*` y sus informes; vuelve a ejecutar el 05. Repetir el 04 no las invalida. Un fallo de publicación restaura las salidas anteriores de esa tabla.

Los originales se reutilizan y no se sustituyen automáticamente. No se modifican los datos históricos conservados al actualizar el código. Si falta una tabla, ejecuta el cuaderno que la prepara. Si regeneras el 01, vuelve a ejecutar las simulaciones del 02 que necesites.

Regenerar entradas de 01 o 03, o publicar el calendario inicial del 05, retira también las cuatro tablas `logistic_*` y sus informes. Repetir el 04 las conserva. El historial científico se mantiene aunque se recalculen las tablas; repetir una variante no la convierte en otra configuración. Las medias de probabilidades no son trayectorias de rentabilidad para DSR/PBO.

Recalcular cualquiera de las cuatro tablas logísticas del 05 retira también `logistic_shadows` y `logistic_shadow_comparison`, con sus JSON. Sus entradas anteriores las retiran igualmente; el cribado 04 las conserva. Los historiales de intentos permanecen intactos. La sección 1 del 06 necesita la familia completa de sombras para calcular sus umbrales y muestra el progreso cada 25 rotaciones.

Regenerar 01 o 03, el calendario inicial o la logística del 05 retira también las cinco tablas `mda_*` y sus JSON. Repetir el 04 o las sombras de la sección 1 del 06 las conserva: no son entradas de esta selección. Su historial está en `outputs/experiments/clustered_mda_trials.jsonl` y no se elimina al preparar datos. La frecuencia de selección entre particiones es descriptiva y no fija una lista global retrospectiva de variables.

Recalcular entradas de 01 o 03 retira todas las familias de resultados walk-forward y sus JSON. Republicar M0/M1 retira las cuatro tablas de M2 y las cuatro de M3; republicar M2 retira M3. Ambas referencias retiran también las retiradas individuales; republicar M3 las conserva. El 04, los calendarios del 05 y las secciones 1 y 2 del 06 conservan las salidas walk-forward de M0–M3 del recorrido original. Republicar `screening_120_monthly` desde el 04 retira los compuestos y la comparación M2 del 05 y los diagnósticos de sobreajuste actualizados. El historial `outputs/experiments/walk_forward_trials.jsonl` permanece. Calcular solo M3 conserva sus referencias; ejecutar todo el cuaderno recalcula primero M1 y M2. Las predicciones cronológicas no son las medias CPCV ni los retornos aislados del etiquetado.

Las cinco tablas `cpcv_regime_*` dependen de las tablas del 03 y el calendario CPCV inicial del 05. Se retiran al regenerar esas entradas o sus fuentes. Publicar modelos anteriores, incluidos los de walk-forward, las conserva. La sección 8 del 05 puede ejecutarse por separado con esas entradas. Su historial está en `outputs/experiments/cpcv_regime_trials.jsonl`.

Las cuatro tablas `walk_forward_economic_*` dependen de las entradas de datos y de M0/M1/M2/M3. Publicar cualquiera de esas familias o regenerar sus datos retira las cuentas económicas; publicar CPCV, sombras o las retiradas de M2 las conserva. La sección 3 del 06 puede ejecutarse por separado con esos modelos preparados, sin ajustar de nuevo. El historial `outputs/experiments/walk_forward_economics_trials.jsonl` permanece. Todas las cuentas empiezan en efectivo en enero de 1950, mantienen los 480 meses y liquidan en diciembre de 1989, sin reinicios anuales.

Las cuatro tablas `forest_walk_forward_*` requieren las entradas de datos y referencias M0/M1/M2 logísticas. Regenerar esas entradas o publicar dichas referencias las retira; publicar M3 logístico, CPCV, sombras, retiradas o cuentas económicas las conserva. La sección 9 del 05 puede ejecutarse por separado en un kernel nuevo. Su historial `outputs/experiments/forest_trials.jsonl` registra tres configuraciones nuevas por regla; cada año y árbol no es una configuración independiente. No se añaden dependencias.

## Verificación

```bash
python -m pytest -q
```

Las pruebas revisan fuentes, fechas, fórmulas financieras y el recorrido de preparación y simulación sin red ni datos del usuario. El recorrido de notebooks requiere las dependencias opcionales indicadas. Antes de hacer commit, usa **Clear All Outputs** y guarda los cuadernos. Más detalles en [notebooks/README.md](notebooks/README.md) y [tests/README.md](tests/README.md).
