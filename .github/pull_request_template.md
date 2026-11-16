Closes #<número del issue>

<!-- Un solo ticket por PR. Título: `T<épica>.<n>: <qué se hizo>`. Rama: `T<épica>.<n>-<slug>`.
     Si este PR está apilado sobre otro todavía sin mergear, indicalo acá: "Apilado sobre #N". -->

## Qué cambia

<!-- Qué se hizo, en pocas líneas. Lo que el revisor tiene que saber para entender el diff. -->

## Cómo se verificó

<!-- Cómo comprobaste que se cumple el criterio de aceptación del issue (comandos, resultados, capturas). -->

## Resultados registrados

<!-- Si hubo corridas de entrenamiento, evaluación o benchmark: enlaces a los JSON de `results/`.
     Si no hubo experimentos, escribí "No aplica". -->

## A tener en cuenta

<!-- Decisiones, limitaciones, desviaciones del issue o cosas que quedan pendientes. Si no hay, borrá la sección. -->

## Checklist

- [ ] Rama `T<épica>.<n>-<slug>` y título `T<épica>.<n>: …`
- [ ] `Closes #N` con el número del issue
- [ ] El criterio de aceptación del issue está cumplido y verificado
- [ ] Si hubo corridas, sus métricas están en `results/` (con `log_run`)
- [ ] Si el PR agrega o modifica JSON en `results/`: la entrada de «Experimentos» está en la bitácora de la épica
- [ ] Si es el último ticket de la épica: etiqueta `cierra-epica` y bitácora completa
- [ ] Documentación afectada actualizada (README, `docs/`)
- [ ] Project actualizado: el ticket está «En revisión» y los tickets que dependían de este se revisarán al mergear
- [ ] Sin dataset, pesos, videos ni claves en el diff
- [ ] Si el PR está apilado: su base ya es `main` antes de mergearlo (si no, el cambio no llega a `main`)
