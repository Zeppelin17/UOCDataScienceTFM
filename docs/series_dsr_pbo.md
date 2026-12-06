# Series mensuales para DSR y PBO

La sección 8 del notebook 06 prepara y guardan una matriz de retornos netos de enero de 1950 a diciembre de 1989. El conjunto de variantes se fija antes de simular las cuentas nuevas. La comparación se hará por separado para momentum y reversión, porque cada una parte de una regla de inversión distinta.

## Qué entra en la comparación

| Familia | Filtros por regla |
|---|---|
| Logística de referencia | M1, M2 y M3 |
| Retiradas individuales de M2 | Sin volatilidad, sin retorno de 24 meses y sin distancia al máximo |
| Bloques sucesivos | Con media, con crédito, con industrias y con el bloque de régimen de precios |
| Random forest | RF_M1, RF_M2 y RF_M3 |
| Gradient boosting | GB_M1 y GB_M2 |
| EBM | EBM_M1 |

Entran las 16 variantes cronológicas de cada regla, incluidas las que rindieron peor y las que surgieron para explicar un resultado. M0 es la referencia de frecuencia. Con el umbral fijo, su cuenta coincide con la regla original en momentum y con efectivo en reversión. La matriz conserva cinco comparadores fijos para cada regla: la regla original, el veto bajista, el ajuste por volatilidad, comprar y mantener y efectivo. Los comparadores acompañan la evaluación de las estrategias como referencias.

El último escalón por bloques representa la especificación de logística con diez variables que también se evaluó mediante CPCV. Clustered MDA queda fuera de esta matriz porque su selector se ajustó con un esquema interno específico del CPCV. Para incorporarlo habría que definir y evaluar un selector cronológico adicional. Su resultado predictivo sigue siendo parte del TFM. Las sombras y los reajustes anuales mantienen sus funciones de contraste y predicción. Este alcance define qué búsqueda económica podrá cubrir el análisis de sobreajuste posterior.

## Cómo se construyen las cuentas

Se leen las probabilidades cronológicas guardadas y se reproducen en memoria los cuatro recorridos por bloques partiendo de la misma referencia M1. Las cuentas usan el umbral estricto de 0,5 y el motor contable de la sección 3 del cuaderno 06. Una señal activa exige una probabilidad válida. Tras aplicar el filtro se conserva la dirección de la regla y se simula una cuenta continua, con los mismos dividendos aproximados, efectivo, costes y liquidación que en la evaluación anterior. Las cuentas M1–M3 y la de reversión con RF_M1, si está guardada, deben reproducir exactamente sus retornos previos.

La tabla `development_selection_returns.parquet` reúne **20.160 filas**. Cada regla tiene 16 filtros y 5 comparadores, todos con 480 meses. Cada fila contiene la regla, la función de la cuenta en la comparación, el identificador de la variante o referencia, el mes, el retorno neto y el retorno del efectivo. El JSON conserva los supuestos y el origen de las predicciones. Cambiar las tablas de origen exige regenerar esta salida.

El cálculo de DSR y PBO de la misma sección usa estas series sincronizadas para el DSR y el PBO. Las series utilizadas en este diagnóstico terminan en diciembre de 1989. [Método y resultados](dsr_pbo.md)

## Auditoría del registro y las cuentas

La sección «Inventario para DSR y PBO» de la sección 9 del notebook 06 coteja el registro de experimentos con las salidas guardadas. La unidad es una configuración de filtro por regla. Los eventos de inicio y cierre forman un intento. Las ejecuciones repetidas, los reajustes anuales y las comprobaciones CPCV de una configuración ya registrada conservan su función de validación. M0, las sombras y los comparadores fijos quedan fuera del recuento de filtros.

En cada regla hay 56 intentos completados y 20 identificadores de variantes. La logística de diez variables del notebook 05 y el último escalón por bloques de la sección 10 del 05 usan las mismas diez entradas, el mismo modelo, la etiqueta central y los mismos costes. Verificamos esa equivalencia en el registro y contamos la especificación una vez, con la cuenta del recorrido cronológico. Clustered MDA sí cuenta por separado porque aplica selección de entradas en cada entrenamiento. M1 con calentamiento de 120 meses también cuenta por separado, porque cambia la preparación causal de las entradas.

| Estado al iniciar la auditoría | Momentum | Reversión |
|---|---:|---:|
| Configuraciones distintas con resultado completado | 19 | 19 |
| Cuentas de la matriz publicada | 16 | 16 |
| Cuenta de M1 con 120 meses lista para incorporar | 1 | 1 |
| M2 con compuestos y predicciones cronológicas, cuenta pendiente | 1 | 1 |
| Clustered MDA con evaluación CPCV | 1 | 1 |

Las 17 cuentas comparables por regla abarcan enero de 1950 a diciembre de 1989 con el mismo umbral, costes y serie del efectivo. Los comparadores de las cuentas de M1 con 120 meses coinciden mes a mes con los de la matriz publicada. Las predicciones cronológicas de M2 con compuestos se verificaron frente a su M1 en fechas, etiquetas y probabilidades de referencia. La auditoría lee las salidas existentes y deja la matriz y los cálculos previos intactos.

La celda siguiente simula la cuenta de M2 con compuestos y publica las 18 series por regla en la matriz ampliada. Al volver a ejecutar el inventario, las dos variantes nuevas figuran como incorporadas. Clustered MDA aporta un resultado predictivo y cuenta para la cota conservadora de 19 configuraciones del DSR. El PBO describe el conjunto con cuentas comparables. Los cinco comparadores fijos permanecen como referencias de rentabilidad y riesgo. [Diagnóstico actualizado](dsr_pbo.md#actualización-del-diagnóstico)
