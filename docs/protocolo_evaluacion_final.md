# Protocolo de la evaluación final

Protocolo fijado el 28 de noviembre de 2026 con la evidencia de desarrollo hasta diciembre de 1989. Pol autorizó la evaluación desde enero de 1990 el 6 de diciembre de 2026 y acordó empezar por la verificación del ensayo.

## Selección a partir del desarrollo

**Momentum M1** pasa a la evaluación final como el único filtro de aprendizaje automático. La AUC de 0,59717 supera la referencia de 0,54 y el percentil 95 de las 558 sombras, de 0,54696. M1 mantiene un Sharpe descriptivo superior a la regla original, al veto, al escalado por volatilidad y al control retrospectivo de igual exposición media. Los intervalos de Sharpe frente a las tres primeras referencias incluyen cero. Octubre y noviembre de 1987 aportan el 84,7 % de la brecha logarítmica final frente a la regla original. La evaluación final comprobará si la ventaja se sostiene en el tramo posterior. [Puerta predictiva](sombras_momentum_m1.md#sombras-con-120-meses) · [Contraste económico](contraste_economico.md#m1-con-120-meses-de-historia)

**Reversión** se mantiene en la evaluación mediante la regla original y los controles fijos, con el efectivo como referencia económica. Sus filtros históricos mostraron una evidencia débil de mejora neta frente al efectivo. La evaluación conserva ese resultado de desarrollo y examina la regla de reversión en el tramo posterior. M2 con compuestos redujo la AUC frente a M1 tanto en walk-forward como en CPCV. Ningún régimen cumplió los criterios acordados de aceptación. El resultado de régimen se comunica con la tabla de aceptación. El mapa SHAP queda condicionado a disponer de regímenes aceptados. [Comparación de régimen](validacion_walk_forward.md#m2-con-compuestos-de-régimen) · [DSR y PBO](dsr_pbo.md#actualización-del-diagnóstico)

## Reglas fijadas

| Elemento | Decisión |
|---|---|
| Periodo objetivo | Enero de 1990 a octubre de 2026, último mes completo al fijar el protocolo. Se verificará la cobertura de las fuentes antes de calcular retornos. Si el último mes común completo es anterior, esa disponibilidad determina el corte y se deja constancia. Un hueco interno se trata como incidencia de datos. |
| Subperiodos | 1990–2007 y 2008–corte, segmentando las cuentas continuas. |
| Filtro | Logística L2 con retorno de precio del último mes y momentum 12–1. Se mantienen `C=1`, solver `lbfgs`, intercepto, pesos uniformes, tolerancia `1e-8` y máximo de 2.000 iteraciones. |
| Preparación | Winsorización causal 1/99 y z-score expansivo con 120 meses de historia. Se aplica la elegibilidad común del desarrollo para entrenar y se exige probabilidad válida para cada señal activa de momentum en evaluación. |
| Reentrenamiento | Ventana expandida con un reajuste al inicio de cada año. Se purga el mes objetivo inmediatamente anterior al primer mes de prueba. Por ejemplo, para 1990 se usan etiquetas como máximo hasta noviembre de 1989. Las características de cada mes conservan su actualización causal. |
| Posición | Se ejecuta la señal original con exposición completa si `p > 0.5`. Las señales rechazadas y los meses sin señal permanecen en efectivo. Una predicción activa ausente detiene el cálculo y se revisa su causa. |
| Datos y ejecución | Medias mensuales de Shiller como aproximación, dividendo mensual reconstruido y efectivo remunerado con la serie RF de French. Se mantienen la decisión con información del mes anterior, la convención de precios medios y la contabilidad de las cuentas de desarrollo. |
| Costes | Escenario central con comisión del 0,10 % sobre nominal negociado y préstamo del 1 % anual sobre cortos. Capital inicial de 100, posiciones continuas y liquidación al corte. |
| Comparadores | Compra y mantenimiento, efectivo, momentum y reversión originales, veto bajista de 24 meses y escala de volatilidad con objetivo del 12 % anual y sin apalancamiento. Los comparadores usan las mismas fechas y supuestos. |
| Resultado principal | Diferencia de Sharpe neto anualizado de momentum M1 frente al momentum original y su intervalo bilateral del 95 %. Se mantiene el bootstrap emparejado por bloques de 12 meses como método del TFM. Si el número de meses de la evaluación no es múltiplo de 12, se concatenan suficientes bloques y se recortan al número completo de meses del tramo evaluado. El veto y el escalado son comparaciones secundarias. |
| Resultados de apoyo | Rentabilidad neta, volatilidad, caída máxima, rotación y costes. Se muestran AUC y log-loss cuando sean estimables y el desglose descriptivo por subperiodos. El efectivo guía la interpretación de reversión. |

La auditoría de desarrollo reúne 22 configuraciones por regla y 21 cuentas cronológicas comparables. El extremo conservador del DSR incorpora las 22 configuraciones. El PBO usa las 21 cuentas con series comparables. Clustered MDA figura en el registro por su evaluación CPCV. [Cobertura de la auditoría](dsr_pbo.md#ampliación-a-las-otras-familias-con-120-meses)

El control retrospectivo de igual exposición media se interpreta en el desarrollo. Los parámetros, la selección, el umbral y los comparadores quedan fijados antes de abrir el periodo reservado. Se realizará una sola evaluación final con los reajustes anuales programados. Los resultados solo se usarán para evaluar el procedimiento ya fijado.

Antes de acordar la separación temporal se consultaron datos de SPY de 1993–2020 para auditorías de datos y una comparación descriptiva de comprar y mantener. La selección del filtro se ha basado en el desarrollo hasta 1989. Esta exposición previa y la limitación de los precios medios de Shiller se declaran al presentar los resultados finales.

## Ensayo antes de la evaluación

El notebook `evaluacion_final.ipynb` reproduce el procedimiento en el tramo enero de 1980–octubre de 1989. Parte de las tablas mensuales de desarrollo antes de la transformación causal y vuelve a calcular las señales de precio, los componentes, las etiquetas, los ajustes de M1 y las nueve cuentas. El contraste emparejado comprueba también el caso con un último bloque de menos de doce meses. Los resultados del ensayo sirven para verificar el código.

La prueba temporal compara el recorrido largo con un recorte de todas sus entradas en octubre de 1984. Deben coincidir las variables transformadas, las etiquetas, las probabilidades y las decisiones hasta el corte, y las cuentas hasta el mes anterior a la liquidación. La ruta de ensayo solo admite fechas hasta diciembre de 1989.

El ensayo del 6 de diciembre de 2026 superó la prueba temporal. Se verificaron diez reajustes anuales con la purga de diciembre y 86 predicciones idénticas a las de la referencia de desarrollo en las mismas fechas. M1 aceptó 71 señales. Se comprobaron la continuidad del capital y los costes de negociación, préstamo y liquidación en las nueve cuentas de 118 meses. El contraste emparejado produjo intervalos estimables en las tres comparaciones y conservó los 118 meses. Las cifras del ensayo documentan la verificación del procedimiento.

## Ejecución y resultado

La evaluación se completó el 6 de diciembre de 2026 con 441 meses, de enero de 1990 a septiembre de 2026. En octubre faltaba el dividendo anualizado de Shiller necesario para reconstruir el dividendo mensual. La serie de efectivo de French también terminaba en septiembre. Se conservaron las versiones de las fuentes de desarrollo hasta diciembre de 1989 y se incorporaron las versiones archivadas desde enero de 1990. La preparación reprodujo exactamente las 756 filas de características de desarrollo. [Shiller](https://shillerdata.com/) · [Biblioteca de Kenneth French](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) · [Moody’s Baa](https://fred.stlouisfed.org/series/BAA) · [Moody’s Aaa](https://fred.stlouisfed.org/series/AAA)

Momentum M1 aceptó 297 de 352 señales. Su Sharpe neto fue 0,676 frente a 0,807 del momentum original. La diferencia fue −0,131, con un intervalo del 95 % de −0,266 a 0,004 y un valor p bilateral de 0,0584. La ventaja estimada en desarrollo no se sostuvo en el periodo reservado. La regla original obtuvo también el Sharpe descriptivo más alto de las dos en 1990–2007 y en 2008–septiembre de 2026. En reversión, la regla y ambos controles fijos quedaron por debajo del efectivo.

El cuaderno muestra las nueve cuentas, los dos subperiodos y las métricas predictivas. Las tablas de `outputs/evaluacion_final/` se leen a partir del resultado guardado. Su manifiesto `ejecucion.json` identifica el corte, los supuestos, los originales y las huellas SHA-256. Los originales se conservan en `data/raw/evaluacion_final/`.
