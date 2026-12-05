# Incertidumbre del Sharpe y series para DSR y PBO

La sección 7 del notebook 06 usa las cuentas netas guardadas en la sección 3 y, cuando está disponible, la cuenta de reversión con el bosque de la sección 4. Cada cuenta debe cubrir los mismos 480 meses de enero de 1950 a diciembre de 1989 y compartir los retornos mensuales del efectivo. Los resultados se muestran en el notebook. Se conserva el periodo desde 1990 para la evaluación final autorizada.

## Contraste fijado

Se compara la logística M1 de momentum con la regla original, el veto bajista y el ajuste por volatilidad. Se mantiene la política de ejecución de las cuentas guardadas. El Sharpe anualizado usa la media del retorno neto mensual en exceso del efectivo y su desviación típica muestral. La diferencia es el Sharpe de M1 menos el de su comparador.

Se adapta el bootstrap circular studentizado de Ledoit y Wolf. Cada réplica toma 40 bloques de 12 meses con reemplazo y usa el mismo índice temporal para las dos cuentas. La longitud se fija en un año antes del cálculo. Se usan 5.000 réplicas y semilla 42. El error estándar observado usa la contribución por mes de la diferencia de Sharpe y una estimación HAC de Bartlett con 11 retardos. Cada réplica estima su error estándar a partir de las sumas de esas contribuciones en sus propios bloques. La calibración de la longitud por simulación y el estimador espectral preblanqueado que proponen los autores se sustituyen por esas decisiones para este ejercicio mensual. Se muestran intervalos bilaterales del 95 % obtenidos con el estadístico studentizado absoluto y valores p bilaterales por comparación. [Ledoit y Wolf, apartado 3.2.2](https://www.econ.uzh.ch/apps/workingpapers/wp/iewwp320.pdf)

El diagnóstico por décadas usa tramos fijos de 120 meses y segmenta las cuentas continuas. Conserva cargos, posiciones y liquidación originales. Sirve para describir dónde aparece la diferencia.

## Resultados del primer recorrido

| Comparador | Diferencia de Sharpe | IC del 95 % | Valor p |
|---|---:|---:|---:|
| Momentum original | +0,157 | [−0,278, +0,593] | 0,267 |
| Veto bajista | +0,160 | [−0,293, +0,613] | 0,273 |
| Ajuste por volatilidad | +0,158 | [−0,192, +0,509] | 0,219 |

M1 obtiene un Sharpe descriptivo mayor en la cuenta completa. Los tres intervalos incluyen cero. En los años cincuenta M1 queda ligeramente por debajo de los tres comparadores. En cada una de las tres décadas siguientes queda por encima, con la mayor diferencia en los ochenta.

## Cuándo se acumula la ventaja de M1

El gráfico de brecha acumulada de la sección 7 usa los capitales mensuales de las cuentas guardadas en la sección 3 del 06. Traza $\log(V_{\mathrm{M1},t}) - \log(V_{\mathrm{referencia},t})$ frente al momentum original, el veto bajista y el ajuste por volatilidad. La brecha empieza en cero porque las cuentas parten del mismo capital. Su variación mensual mide cuánto terreno ganó o perdió M1 frente al comparador en ese mes. Se conservan las posiciones, los costes y la liquidación de las cuentas originales.

| Comparador | Brecha final | Aporte de octubre y noviembre de 1987 | Aporte del resto de los meses | Porcentaje de la brecha final aportado por esos dos meses |
|---|---:|---:|---:|---:|
| Momentum original | 0,2810 | 0,2659 | 0,0151 | 94,6 % |
| Veto bajista | 0,3627 | 0,2659 | 0,0968 | 73,3 % |
| Ajuste por volatilidad | 0,3576 | 0,2182 | 0,1394 | 61,0 % |

En octubre y noviembre de 1987, M1 quedó en efectivo y los tres comparadores mantuvieron exposición. El ajuste por volatilidad redujo su exposición en noviembre. Esos dos meses, identificados al inspeccionar las curvas, explican gran parte de la ventaja acumulada de M1, sobre todo frente al momentum original. Su aporte se mide en unidades logarítmicas y los 480 meses permanecen en la comparación principal. Se trata de un diagnóstico descriptivo que complementa el contraste de Sharpe. Los capitales proceden de una simulación con precios medios mensuales.

## M1 con 120 meses de historia

La sección 5 del notebook 06 reutiliza las probabilidades cronológicas de M1 con 120 meses de calentamiento para preparar las variables. Aplica el mismo umbral mayor que 0,5, el escenario central de costes y los mismos comparadores sobre los 480 meses de 1950–1989. Los comparadores coincidieron mes a mes con los del recorrido anterior. Las tablas `walk_forward_120_economic_*` guardan las decisiones, las cuentas y las métricas, con el identificador de la referencia de predicción que las produjo.

| Cuenta | Rentabilidad anualizada neta | Sharpe | Caída máxima |
|---|---:|---:|---:|
| Comprar y mantener | 12,38 % | 0,614 | −39,16 % |
| Efectivo | 5,20 % | — | 0,00 % |
| Momentum original | 10,08 % | 0,532 | −26,04 % |
| Momentum con veto bajista | 9,86 % | 0,529 | −26,04 % |
| Momentum con ajuste por volatilidad | 9,87 % | 0,531 | −21,79 % |
| Momentum M1 | 10,95 % | 0,706 | −15,04 % |
| Reversión original | −5,66 % | −0,842 | −90,76 % |
| Reversión M1 | 3,64 % | −0,243 | −23,80 % |

Momentum M1 ejecutó 279 de las 331 señales y mejoró descriptivamente el Sharpe frente a sus tres referencias. Comprar y mantener obtuvo la mayor rentabilidad con una caída máxima más profunda. Reversión M1 ejecutó 75 de las 479 señales, redujo la pérdida de la regla original y quedó por debajo del efectivo. Estas cifras corresponden a los precios medios mensuales de Shiller. Los intervalos de Sharpe del recorrido anterior corresponden a sus propias cuentas.

| Comparador de momentum | Brecha final | Aporte de oct.–nov. de 1987 | Aporte de los otros 478 meses | Parte de la brecha final |
|---|---:|---:|---:|---:|
| Momentum original | 0,3138 | 0,2659 | 0,0479 | 84,7 % |
| Veto bajista | 0,3955 | 0,2659 | 0,1296 | 67,2 % |
| Ajuste por volatilidad | 0,3904 | 0,2182 | 0,1721 | 55,9 % |

Con 120 meses de calentamiento, M1 siguió en efectivo en octubre y noviembre de 1987. Esos dos meses aportaron más de la mitad de la brecha logarítmica frente a los tres comparadores. El resto de los meses aportó un saldo positivo en los tres casos. El diagnóstico cuantifica la concentración de la ventaja dentro del desarrollo y conserva el episodio en la simulación.

### Contraste de Sharpe con 120 meses

La sección 7 del notebook 06 repite el contraste directo sobre las cuatro cuentas vigentes de momentum. La hipótesis de referencia es que la diferencia de Sharpe anualizado entre M1 y cada comparador es cero. Se mantienen los 480 meses emparejados, el escenario central, el bootstrap de 5.000 réplicas con bloques de 12 meses y los intervalos bilaterales del 95 % por comparación. Un intervalo completamente por encima de cero respaldaría una ventaja frente a ese comparador. Los tramos por década sirven para describir el resultado. [Ledoit y Wolf, apartado 3.2.2](https://www.econ.uzh.ch/apps/workingpapers/wp/iewwp320.pdf)

| Comparador | Sharpe del comparador | Diferencia M1 menos comparador | IC del 95 % | Valor p bilateral |
|---|---:|---:|---:|---:|
| Momentum original | 0,532 | +0,173 | [−0,228, +0,575] | 0,232 |
| Veto bajista | 0,529 | +0,176 | [−0,246, +0,599] | 0,242 |
| Ajuste por volatilidad | 0,531 | +0,174 | [−0,155, +0,504] | 0,189 |

M1 obtuvo un Sharpe de 0,706 y las tres diferencias observadas fueron positivas. Los intervalos cruzan cero y abarcan mejoras y empeoramientos, por lo que la superioridad frente a los controles sigue siendo incierta. En el desglose, M1 obtuvo un Sharpe mayor que los tres comparadores en cada década, con diferencias más amplias en los años setenta y ochenta. El desglose mide Sharpe y el gráfico de 1987 mide la brecha acumulada de capital. Describen aspectos distintos de las mismas cuentas de desarrollo.

### Control de exposición y costes

El control exploratorio invierte el 84,29 % del capital después de negociar en cada uno de los 331 meses con señal de momentum. La fracción procede de las 279 señales aceptadas por M1 y equipara ambas exposiciones medias objetivo al 58,13 % en los 480 meses. El control usa todo el desarrollo para fijar esa fracción. La comparación mantiene fechas, dividendos y reglas contables. Se verificó que el escenario central reproduce las cuentas originales de momentum y M1.

| Comisión | Sharpe original | Sharpe a igual exposición | Sharpe M1 |
|---|---:|---:|---:|
| 0,00 % | 0,5413 | 0,5413 | 0,7307 |
| 0,10 % | 0,5322 | 0,5319 | 0,7057 |
| 0,25 % | 0,5185 | 0,5177 | 0,6678 |
| 0,50 % | 0,4954 | 0,4938 | 0,6040 |

Con la comisión central, el control obtuvo un 9,36 % anual neto y M1 un 10,95 %, con volatilidades anualizadas del 7,81 % y el 7,90 %. La rotación anual fue el 74,24 % del capital en el control, el 85,03 % en la regla original y el 199,90 % en M1. M1 mantuvo una ventaja descriptiva en los cuatro escenarios. Esto aporta evidencia a favor de la selección de meses dentro de la muestra de desarrollo. Las cuentas tienen patrones de exposición y negociación distintos. Se interpreta junto a la concentración de la brecha en 1987 y la incertidumbre de los contrastes directos de Sharpe.

### Placebo de vetos aleatorios de momentum M1

Protocolo fijado antes del cálculo, a raíz de la concentración observada en 1987 y de la sugerencia del tutor. La pregunta es si M1 selecciona meses mejor que un veto uniforme al azar con el mismo número de señales aceptadas. El análisis es exploratorio y usa los 480 meses de enero de 1950 a diciembre de 1989. La referencia es la cuenta M1 con 120 meses de historia mínima y umbral estricto de 0,5. Acepta 279 de las 331 señales originales y veta 52. Los 47 vetos corresponden al recorrido inicial de 36 meses.

El notebook 06 simula 1.000 conjuntos de 52 vetos, con muestreo uniforme sin reemplazo dentro de cada conjunto. Recalcula cada cuenta con el simulador de desarrollo, las mismas fuentes, la comisión central y la liquidación en diciembre de 1989. La comparación emplea el Sharpe neto anualizado sobre el efectivo de los 480 meses. Se informa del percentil 95 de los placebos, de la proporción con Sharpe estrictamente inferior al de M1 y del recuento que lo iguala o supera. El percentil de M1 usa esa proporción estricta para que los empates queden en el extremo de igualar o superar.

La segunda lectura fija los vetos de octubre y noviembre de 1987 y sortea otros 50 entre las 329 señales restantes. Vuelve a simular 1.000 cuentas. Los dos sorteos usan secuencias independientes derivadas de la semilla 42. Este escenario retrospectivo pregunta si M1 sigue destacando cuando todas las cuentas salen en esas dos fechas. Conserva los 480 meses y sus efectos en capital, costes y rotación. Un Sharpe alto en el placebo principal y ordinario al fijar 1987 señalaría que el episodio merece cautela al interpretar la ventaja, sin atribuirle causalmente toda la diferencia.

Esta comprobación complementa el contraste de Sharpe frente a la regla original. Las réplicas son referencias de azar para el mismo candidato y no cuentan como nuevas configuraciones en el DSR o el PBO. La elección del filtro y el protocolo final permanecen fijados.

Con un Sharpe neto anualizado de **0,7057**, M1 obtuvo los siguientes resultados.

| Sorteo | Mediana | Percentil 95 | Réplicas con Sharpe igual o mayor que M1 | Porcentaje por debajo de M1 |
|---|---:|---:|---:|---:|
| 52 vetos al azar | 0,4594 | 0,5766 | 0 de 1.000 | 100,0 % |
| Octubre y noviembre de 1987 y otros 50 vetos al azar | 0,5521 | 0,6616 | 8 de 1.000 | 99,2 % |

En el primer sorteo, 22 de las 1.000 cuentas vetaron ambos meses de 1987. Fijarlos eleva la mediana de la distribución. M1 sigue destacando entre los sorteos que también evitaron el episodio. El recuento finito describe los sorteos realizados. La lectura se circunscribe al desarrollo y al comparador uniforme, con el mismo número de vetos y costes recalculados. El intervalo de la diferencia de Sharpe frente a momentum original sigue siendo la medida de incertidumbre de esa comparación.

## Inventario de variantes

El inventario recoge los identificadores registrados por regla en el desarrollo y reúne sus intentos. Cada serie publicada se enlaza con el intento de predicción de la logística o con el lote del bosque. Las repeticiones con la misma variante, las comprobaciones CPCV de candidatos cronológicos, los años de reajuste y las sombras aportan resultados a sus respectivas pruebas sin aumentar el número de identificadores de candidatos. M0 y los comparadores fijos siguen en las cuentas como referencias.

| Estado antes de construir la matriz común | Momentum | Reversión |
|---|---:|---:|
| Cuenta neta disponible | 3 | 4 |
| Recorrido cronológico registrado, cuenta pendiente | 9 | 8 |
| Comparación por bloques, reproducir predicciones y simular | 4 | 4 |
| Predicciones CPCV, preparar recorrido cronológico si se incluye | 2 | 2 |

La logística inicial con diez entradas y el último escalón por bloques comparten la especificación de variables e hiperparámetros, evaluada bajo dos diseños temporales. El inventario conserva ambos orígenes. Antes de los experimentos con 120 meses, el registro contenía 36 combinaciones de identificador y regla. La sección 8 del cuaderno 06 construye la matriz de ese recorrido. El inventario actualizado está en su sección 9. [Auditoría del registro y las cuentas](series_dsr_pbo.md#auditoría-del-registro-y-las-cuentas)
