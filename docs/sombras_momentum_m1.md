# Sombras de la logística M1 en momentum

El contraste comprueba si las dos entradas de M1 aportan información predictiva para momentum cuando están en sus fechas reales. Se fija tras revisar los resultados predictivos y económicos del desarrollo y antes de calcular estas sombras. Se usa la logística L2 con `C=1`, el etiquetado central y el CPCV de M1 guardado en la sección 8 del notebook 05. Este contraste utiliza datos de desarrollo. [Evaluación final](protocolo_evaluacion_final.md#ejecución-y-resultado)

## Comparación fijada

El modelo real y cada sombra usan las mismas quince particiones, con purga de un mes y embargo de seis. Para cada señal se promedian las cinco probabilidades obtenidas cuando su mes queda en validación. La métrica principal se calcula sobre todo el desarrollo utilizable de M1 en momentum. M0 se calcula como la proporción de etiquetas favorables dentro del entrenamiento de cada partición y conserva también su promedio de cinco predicciones por señal.

Para crear una sombra se desplazan juntas las dos columnas transformadas de M1 sobre los 713 meses del calendario común. Las señales, las etiquetas, los meses de entrenamiento y los de validación conservan sus fechas. Se reutilizan las 642 rotaciones de la sección 1 del 06, de 36 a 677 meses, con distancia circular mínima de 36. Cada rotación repite los quince ajustes de momentum. Se comprueba que el recorrido sin desplazar reproduzca las probabilidades guardadas de M1 y M0.

Aplicamos el mismo criterio operativo que a la logística de diez entradas. El M1 real debe alcanzar AUC de al menos 0,54, mejorar la log-loss de M0 y superar estrictamente el percentil 95 de las mejoras de las sombras. La mejora se calcula como `log_loss(M0) − log_loss(modelo)`. El AUC de las sombras se presenta como diagnóstico. El percentil exige disponer de la familia completa de rotaciones.

Las rotaciones son referencias artificiales y están relacionadas entre sí. El resultado informa sobre la capacidad predictiva del modelo dentro del desarrollo y se interpreta junto a su cuenta económica. [Protocolo de sombras de la logística](sombras_logistica.md) · [CPCV de M1](cpcv_regimen.md)

## Resultados

| Medida | Valor |
|---|---:|
| Señales activas en el resumen CPCV | 442 |
| AUC de M1 con las fechas reales | 0,593238 |
| Log-loss de M0 | 0,680904 |
| Log-loss de M1 real | 0,663221 |
| Mejora de M1 real frente a M0 | 0,017683 |
| Percentil 95 de las mejoras de las sombras | 0,002731 |
| Mayor mejora entre las 642 sombras | 0,009167 |

M1 cumple las tres condiciones. Su mejora de log-loss frente a M0 supera la de las 642 sombras. Con las fechas reales, las dos entradas aportan evidencia predictiva frente a estas referencias artificiales en desarrollo.

Se completaron 9.630 ajustes de sombras y 15 ajustes para reproducir la referencia sin desplazamiento. La sección 6 del notebook 06 muestra el histograma y guarda `momentum_m1_shadows` y `momentum_m1_shadow_comparison`. El historial queda en `outputs/experiments/momentum_m1_shadow_trials.jsonl`. Las tablas y los historiales de los experimentos anteriores se conservaron durante la verificación.

## Sombras con 120 meses

La puerta predictiva del candidato actual se aplica a la AUC del CPCV completo. Exige AUC de al menos 0,54 y estrictamente mayor que el percentil 95 de las AUC de las sombras, calculado por el orden superior. Se conserva la log-loss frente a M0 como dato complementario. Esta comprobación se fija con el M1 actualizado ya definido y antes de sus nuevas rotaciones.

Se desplazan conjuntamente las dos columnas causales de M1 por el calendario de 629 meses entre agosto de 1937 y diciembre de 1989. En cada una de las 558 rotaciones con distancia circular de al menos 36 meses se mantienen las señales, etiquetas y las quince particiones ya publicadas, incluida la purga de un mes y el embargo de seis. Se promedian cinco probabilidades por señal antes de calcular el AUC. El recorrido sin desplazamiento debe reproducir exactamente las predicciones guardadas. Se exige completar toda la familia para puntuar la puerta. Las rotaciones generan una referencia descriptiva y mantienen el recuento de configuraciones del DSR y el PBO.

Se completaron 8.370 ajustes de sombras y los 15 ajustes de comprobación. En 405 señales, el AUC real fue 0,59717 frente a un percentil 95 de 0,54696. El 99,64 % de las sombras quedó por debajo del AUC real. La log-loss de M1 fue 0,66517 y la de M0, 0,68399. Momentum M1 pasa la puerta predictiva del desarrollo. Las tablas `momentum_m1_120_shadows` y `momentum_m1_120_shadow_comparison` identifican el intento de referencia. La celda de lectura muestra los resultados ya guardados.
