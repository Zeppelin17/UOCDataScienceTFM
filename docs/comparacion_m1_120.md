# Comparación de las cuatro familias con M1 y 120 meses

La hipótesis es que una relación no lineal entre las dos entradas de M1 y la
probabilidad de superar al efectivo podría ayudar a filtrar las señales que
propone cada regla. Contrastamos random forest, gradient boosting y EBM frente a
la logística L2 de la sección 4 del cuaderno 05. M0 conserva la frecuencia de
éxitos como referencia predictiva. El diseño se fija después de conocer los
experimentos de 36 meses y antes de ajustar las tres familias con 120 meses.
Sus resultados son exploratorios dentro del desarrollo.

## Qué se mantiene fijo

- Las dos entradas son el retorno del último mes y momentum 12–1. Las dos
  proceden del mismo recorte causal a percentiles 1 y 99 y z-score expansivo con
  un mínimo de 120 meses. Se conserva la elegibilidad común de diez variables
  del recorrido de referencia. Un ajuste recibe las dos columnas de M1.
- La etiqueta identifica las señales que, evaluadas como operaciones aisladas
  según los supuestos del estudio, superaron al efectivo. Ajustamos por
  separado momentum y reversión.
- Usamos los hiperparámetros ya fijados de cada familia. No hay búsqueda de
  parámetros, calibración, selección de entradas ni ajustes del umbral.
- Walk-forward usa entrenamiento expansivo, purga de un mes objetivo y un
  ajuste en cada año de prueba entre 1950 y 1989. CPCV reutiliza las 15
  combinaciones de la sección 1 del cuaderno 05, con purga de un mes y embargo
  de seis. Los resúmenes CPCV promedian cinco probabilidades por señal y se
  muestran para todo el calendario utilizable y para 1950–1989.

## Cómo cambia la recomendación

La comparación principal usa AUC y log-loss reunidas de walk-forward frente a
la logística M1. La evidencia predictiva favorable requiere mayor AUC, menor
log-loss y mejora estricta de AUC en al menos 21 de los 40 años. Se conservan
empates y años sin AUC. CPCV sirve de comprobación de dirección en el periodo
común y comparte datos de desarrollo con walk-forward.

Las cuentas traducen solo las probabilidades cronológicas con el umbral
estricto superior a 0,50, capital inicial 100, escenario central de costes y
las referencias fijas del cuaderno 06. Se muestran señales aceptadas,
rentabilidad, Sharpe, caída máxima, rotación y costes. También se compara la
brecha acumulada con la logística M1 para identificar cuándo se separan sus
cuentas y las de cada nueva familia.

Un candidato justificaría una revisión adicional si supera el criterio
predictivo, mantiene la mejora de AUC y log-loss en el CPCV común y obtiene
mayor Sharpe neto que la logística y los comparadores de su regla con Sharpe
estimable. En reversión se exige también terminar por encima del efectivo.
La revisión posterior estudiaría incertidumbre y concentración antes de
cambiar ninguna decisión. Esta sección no cambia el protocolo de evaluación
final.

## Registro y alcance

Se reutiliza el intento guardado de logística con 120 meses. Las tres familias
añaden tres configuraciones por regla al registro, con los mismos ajustes
tanto en su versión cronológica como en CPCV. Repetir una ejecución deja un
nuevo intento de cada configuración. Los DSR y PBO ya publicados describen
las 18 cuentas y 19 configuraciones del diagnóstico anterior. Para extender
esa lectura habría que incorporar las tres cuentas comparables y su registro.
La comparación usa objetivos hasta diciembre de 1989.

## Resultados del desarrollo

| Regla | Familia | AUC cronológica | Log-loss cronológica | Años que mejora la AUC frente a L2 | Sharpe neto |
|---|---|---:|---:|---:|---:|
| Momentum | Logística L2 | 0,5921 | 0,6694 | Referencia | 0,706 |
| Momentum | Random forest | 0,5998 | 0,6815 | 16 de 40 | 0,885 |
| Momentum | Gradient boosting | 0,5819 | 0,6927 | 15 de 40 | 0,635 |
| Momentum | EBM | 0,5977 | 0,6798 | 17 de 40 | 0,673 |
| Reversión | Logística L2 | 0,6338 | 0,6475 | Referencia | −0,243 |
| Reversión | Random forest | 0,6624 | 0,6310 | 16 de 40 | 0,130 |
| Reversión | Gradient boosting | 0,6526 | 0,6399 | 20 de 40 | −0,057 |
| Reversión | EBM | 0,6531 | 0,6335 | 19 de 40 | −0,053 |

Los modelos comparan las mismas 331 señales de momentum y 479 de reversión.
La AUC de momentum se pudo comparar en 32 años y la de reversión en 39.
Ningún candidato alcanza el criterio predictivo conjunto. En reversión las
tres familias mejoran AUC y log-loss reunidas frente a la logística, tanto
en walk-forward como en CPCV en el periodo común. El bosque obtiene la
mayor AUC y la menor log-loss cronológicas en reversión.

El bosque también obtiene el mayor Sharpe entre los filtros en ambas reglas.
En momentum termina en 9.148,40 unidades con rentabilidad anualizada del
11,95 %, frente a las 6.384,78 unidades y 10,95 % de la logística. En reversión
termina en 993,13 frente a 761,01 del efectivo. La diferencia acumulada
frente a la logística aparece en varios tramos. En momentum ya era de
0,319 unidades logarítmicas al cierre de los años setenta y acaba en
0,360. En reversión pasa de 0,200 al cierre de los sesenta a 0,673 al
cierre de los setenta y 0,865 al final. Estas cifras son descriptivas.
Ningún candidato alcanza las condiciones fijadas para revisar la elección.
