# DSR y PBO en el desarrollo

La sección 8 del notebook 06 usa la matriz de retornos de enero de 1950 a diciembre de 1989. Se aplica el mismo protocolo a momentum y reversión por separado. El universo es el de las 16 variantes cronológicas por regla fijadas en [la matriz de selección](series_dsr_pbo.md). Las cinco referencias sirven para las comparaciones económicas. Cada dato es el retorno mensual después de costes menos el retorno del efectivo del mismo mes. El periodo desde 1990 queda reservado.

## DSR

El Sharpe mensual se calcula como media del exceso dividida por su desviación típica muestral. Calculamos la dispersión muestral de esos 16 Sharpes y la correlación de Pearson media entre las parejas de series mensuales de exceso. Según el apéndice A.3 de Bailey y López de Prado, interpolamos entre una prueba cuando la correlación es uno y 16 pruebas cuando es cero. Usamos `N_efectivo = 1 + (16 − 1) × (1 − correlación)`, acotando la correlación a [0, 1]. La cifra fraccionaria se conserva y se redondea hacia arriba para aplicar la aproximación del máximo normal con un número entero de pruebas. También se muestra la sensibilidad con las 16 pruebas como independientes.

El máximo esperado bajo Sharpe nulo utiliza la dispersión de los Sharpes y la aproximación normal de la ecuación (2). Con una sola prueba su referencia es cero. El DSR aplica el ajuste por asimetría y curtosis ordinaria a la diferencia entre el Sharpe observado y esa referencia, usando los 480 meses. Los cálculos usan unidades mensuales y solo se anualizan los Sharpes de las tablas. El número efectivo es una estimación de la redundancia lineal. El DSR clásico usa el tamaño muestral nominal y conserva sus supuestos sobre la dependencia temporal. El contraste por bloques de Ledoit y Wolf responde por separado a la comparación directa con las referencias. [Bailey y López de Prado, ecuación (2) y apéndice A.3](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)

## PBO

Dividimos los 480 meses en **16 bloques consecutivos de 30 meses** y enumeramos las **12.870** formas de elegir ocho. Cada combinación usa 240 retornos para elegir el filtro con el mayor Sharpe y otros 240 para calcular su rango entre los 16 filtros. Los empates al elegir se resuelven por el orden alfabético del identificador. Los empates de rango reciben el rango promedio. Se guarda el número de combinaciones con empate de selección y de rango exactamente mediano. El rango va de 1, el peor, a 16, el mejor. Se divide por 17 y se aplica el logit. El **PBO** es la fracción de combinaciones cuyo logit es estrictamente negativo, correspondiente a quedar por debajo de la mediana. Los casos exactamente medianos se muestran por separado.

CSCV vuelve a ordenar las cuentas cronológicas guardadas en las dos mitades. Se mantienen sus posiciones y costes ya calculados. Las mitades se reutilizan entre combinaciones, que comparten meses. El PBO mide la fragilidad de seleccionar por Sharpe dentro de este universo histórico. Se acompaña con la fracción de selecciones que tuvieron Sharpe negativo en la mitad complementaria, ya que una buena posición relativa puede coincidir con un Sharpe bajo. [Bailey et al., algoritmo 2.3](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)

Los dos controles son diagnósticos del desarrollo. M1 de momentum y el bosque M1 de reversión se señalan por su seguimiento anterior. El análisis incluye también las variantes desfavorables. La elección de la evaluación final se documentará con el resto de la evidencia.

## Resultados de desarrollo

| Regla y filtro de seguimiento | Correlación media | Pruebas estimadas / usadas | Sharpe anualizado | Referencia de Sharpe anualizada | DSR | DSR con 16 pruebas |
|---|---:|---:|---:|---:|---:|---:|
| Momentum, logística M1 | 0,8532 | 3,2013 / 4 | 0,6897 | 0,0480 | 0,999956 | 0,999897 |
| Reversión, bosque M1 | 0,5823 | 7,2652 / 8 | 0,0288 | 0,1874 | 0,158934 | 0,101150 |

| Regla | Ganador por debajo de la mediana | PBO | Ganador con Sharpe negativo en el complemento |
|---|---:|---:|---:|
| Momentum | 7.832 de 12.870 | 60,85 % | 7 de 12.870 (0,05 %) |
| Reversión | 3.225 de 12.870 | 25,06 % | 7.915 de 12.870 (61,50 %) |

En momentum, los filtros tienen Sharpes globales próximos y positivos. M1 tiene alta evidencia respecto al Sharpe nulo ajustado por selección. El PBO muestra que elegir el máximo de Sharpe entre estos filtros suele producir una posición relativa modesta al cambiar de meses, aunque casi siempre se mantiene Sharpe positivo en el complemento. El valor del contraste de Sharpe frente a la regla sin filtrar conserva su propia incertidumbre. En reversión, aunque el ganador conserva mejor su posición relativa, su Sharpe complementario suele ser negativo. El DSR del bosque M1 es bajo.

Se guardan `development_dsr` (32 filas), `development_pbo` (dos) y `development_pbo_splits` (25.740), vinculados al intento de la matriz. Hubo un empate al elegir en reversión y ningún caso exactamente mediano en las dos reglas.

## Actualización del diagnóstico

La sección 9 del notebook 06 incorpora las cuentas de M1 y M2 con 120 meses de calentamiento a las 16 variantes anteriores. La cuenta de M2 se simula con sus probabilidades cronológicas ya guardadas. Aplica el umbral estricto de 0,5 y los mismos costes, dividendos y retornos del efectivo, desde enero de 1950 hasta diciembre de 1989. El registro de la búsqueda cuenta 19 configuraciones por regla. Clustered MDA se evaluó mediante CPCV y queda representado en el recuento de la búsqueda.

Para el DSR estimamos el número efectivo sobre la matriz de correlaciones de Pearson de los **retornos mensuales netos** de las cuentas disponibles. El método de correlación media calcula `1 + (M − 1) × (1 − ρ̄)` con la media fuera de la diagonal y limita el resultado a `M` si esa media es negativa. El método espectral pedido por el tutor calcula `(Σλᵢ)² / Σλᵢ²` con los autovalores de la misma matriz. El menor de los dos valores, redondeado hacia arriba como en el diagnóstico anterior, fija el extremo optimista. El total auditado fija el extremo conservador. [Bailey y López de Prado, ecuación (2) y apéndice A.3](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf)

En ambos extremos usamos la misma varianza muestral de los Sharpes mensuales en exceso del efectivo de las cuentas disponibles, con divisor `M − 1`. La cifra conservadora refleja la sensibilidad al recuento con esa dispersión observada. La dispersión que aportaría una cuenta cronológica de Clustered MDA sigue sin estimar. Usamos 0,95 como referencia para indicar si la lectura del DSR cambia entre extremos. Esta lectura se refiere al Sharpe nulo ajustado por selección. La comparación directa con la regla original y la concentración de la ventaja en 1987 se examinan por separado.

El PBO vuelve a seleccionar por Sharpe en los mismos 16 bloques de 30 meses y compara el porcentaje por debajo de la mediana y el porcentaje con Sharpe negativo en el complemento. Calculamos ese resumen para los dos conjuntos, de 16 y 18 cuentas, con la misma convención para empates y rangos. [Bailey et al., algoritmo 2.3](https://www.davidhbailey.com/dhbpapers/backtest-prob.pdf)

### Resultados sobre 18 cuentas por regla

Momentum M2 obtuvo un 11,03 % anual neto con Sharpe 0,714. M1 obtuvo 10,95 % y 0,706. La caída máxima pasó del 15,04 % con M1 al 14,02 % con M2. En reversión, M2 obtuvo 3,44 % anual y Sharpe −0,310, frente al 3,64 % y −0,243 de M1. Ambos quedaron por debajo del efectivo, que obtuvo 5,20 % anual. El incremento descriptivo de momentum se interpreta junto a la menor AUC de M2 en las dos validaciones.

| Regla | Correlación media | N por correlación media | N por autovalores | N optimista aplicado | N conservador |
|---|---:|---:|---:|---:|---:|
| Momentum | 0,8593 | 3,392 | 1,314 | 2 | 19 |
| Reversión | 0,6026 | 7,756 | 2,183 | 3 | 19 |

| Regla y filtro | Sharpe anualizado | DSR conservador | DSR optimista |
|---|---:|---:|---:|
| Momentum M1 · 120 meses | 0,706 | 0,999931 | 0,999985 |
| Momentum M2 · compuestos | 0,714 | 0,999942 | 0,999987 |
| Reversión RF_M1 | 0,029 | 0,086439 | 0,301540 |
| Reversión M1 · 120 meses | −0,243 | 0,000459 | 0,008068 |
| Reversión M2 · compuestos | −0,310 | 0,000018 | 0,000867 |

La lectura frente a 0,95 es la misma en ambos extremos para todas las cuentas. Los 18 filtros de momentum quedan por encima en ambos extremos. Los 18 de reversión quedan por debajo.

| Regla | Cuentas | PBO | Ganador con Sharpe negativo en el complemento |
|---|---:|---:|---:|
| Momentum | 16 | 60,85 % | 0,05 % |
| Momentum | 18 | 60,92 % | 0,05 % |
| Reversión | 16 | 25,06 % | 61,50 % |
| Reversión | 18 | 22,33 % | 61,51 % |

En momentum, la elección del máximo Sharpe cae por debajo de la mediana en el complemento en aproximadamente seis de cada diez divisiones, aunque el Sharpe complementario casi siempre es positivo. En reversión, la posición relativa del ganador se mantiene con más frecuencia, pero en alrededor de seis de cada diez divisiones su Sharpe es negativo en el complemento. Las divisiones comparten meses. Ambos resultados describen la búsqueda en el periodo de desarrollo.

En esta auditoría, las cinco tablas `development_audited_*` guardaban la comparación económica de M1 y M2, las series ampliadas, las horquillas del DSR, el PBO de ambos conjuntos y el detalle de las 12.870 divisiones por regla del conjunto ampliado. Los informes indicaban una cobertura de 18 de 19 configuraciones.

## Ampliación a las otras familias con 120 meses

La auditoría vigente añade las cuentas cronológicas de random forest,
gradient boosting y EBM con las entradas de M1 y la preparación de 120 meses.
Conserva una sola cuenta para la logística M1 de 120 meses. Se comprueba que
las cuentas y sus intentos correspondan a la referencia vigente y que
compartan los 480 meses, los costes, el retorno del efectivo y las
referencias de la matriz anterior. Las tres configuraciones nuevas se
identifican por separado de sus equivalentes con 36 meses.

El DSR se calcula sobre las 21 cuentas comparables y usa las configuraciones
probadas del registro para el extremo conservador. Con los experimentos
previstos son 22 por regla. Clustered MDA continúa en ese recuento porque
formó parte de la búsqueda en CPCV. Para el extremo optimista se mantiene
el menor número efectivo entre correlación media y autovalores, redondeado
hacia arriba. Los dos extremos usan la misma varianza muestral de los
Sharpes mensuales sobre el efectivo de las 21 cuentas.

El PBO compara los universos de 16, 18 y 21 cuentas con las mismas
divisiones, criterio de Sharpe y tratamiento de empates. Por separado se
indica en qué porcentaje de divisiones el ganador obtiene un Sharpe negativo
en el complemento. El diagnóstico mide el efecto de ampliar la búsqueda y
mantiene el criterio predictivo acordado para elegir el filtro. Utiliza
exclusivamente retornos de desarrollo de 1950 a 1989.

### Resultados con 21 cuentas por regla

La matriz conserva los 480 meses de las 21 cuentas por regla. Las 22
configuraciones probadas incluyen Clustered MDA, la única con evaluación
solo CPCV en este inventario.

| Regla | N por correlación media | N por autovalores | N optimista aplicado | N conservador |
|---|---:|---:|---:|---:|
| Momentum | 3,954 | 1,340 | 2 | 22 |
| Reversión | 9,801 | 2,458 | 3 | 22 |

El veredicto frente a 0,95 se mantiene en ambos extremos para las 21 cuentas
de cada regla. Todas las de momentum superan ese valor y todas las de
reversión quedan por debajo. Momentum M1 con 120 meses tiene DSR entre
0,999848 y 0,999981. El bosque de reversión con 120 meses obtiene un Sharpe
descriptivo de 0,130 y un DSR entre 0,198704 y 0,534320.

| Regla | Cuentas | PBO estricto | Divisiones en la mediana | Ganador con Sharpe negativo en el complemento |
|---|---:|---:|---:|---:|
| Momentum | 16 | 60,85 % | 0 | 0,05 % |
| Momentum | 18 | 60,92 % | 0 | 0,05 % |
| Momentum | 21 | 37,02 % | 206 | 0,05 % |
| Reversión | 16 | 25,06 % | 0 | 61,50 % |
| Reversión | 18 | 22,33 % | 0 | 61,51 % |
| Reversión | 21 | 20,58 % | 354 | 54,56 % |

Con 21 cuentas hay una posición central. Si se incluyeran en el numerador las
veces que el ganador queda en la mediana, la proporción pasaría a 38,62 % en
momentum y 23,33 % en reversión. La reducción es clara en momentum y la
dirección de la pequeña diferencia de reversión depende de la convención.
El PBO publicado conserva el criterio estricto. Añadir cuentas cambia tanto
el conjunto del que sale el ganador como su clasificación en el
complemento. Las dos lecturas pertenecen al mismo periodo de desarrollo.

Las tablas `development_audited_*` guardan la matriz de 21 cuentas, el DSR
del conjunto vigente, el PBO de los tres universos y el detalle de las
12.870 divisiones por regla para el conjunto vigente. El cuaderno 06 muestra
las horquillas de los filtros con 120 meses y exporta las 21 series por regla.
