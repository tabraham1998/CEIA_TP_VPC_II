<!--
PLANTILLA DE BITÁCORA DE ÉPICA. Copiala como `docs/bitacoras/epica-NN.md` (dos dígitos, por ejemplo `epica-01.md`).
El orden y los títulos de las secciones son los de AGENTS.md, sección 7.

Cuándo se escribe:
- El primer PR con experimentos de la épica crea el archivo desde esta plantilla y completa el encabezado.
- Cada PR que agrega o modifica JSON de corridas en `results/` suma una entrada en la sección 4 «Experimentos».
- El PR del último ticket de la épica (etiqueta `cierra-epica`) completa TODAS las secciones.

Al cerrar la épica no puede quedar ningún texto entre `<…>` ni la palabra TODO: el CI (T1.7) lo marca.
Las instrucciones en comentarios HTML (como este) se pueden borrar al completar.
Este archivo, por empezar con guion bajo, no se valida.
-->

# Épica <N> · <Nombre de la épica>

**Fechas:** <fecha de inicio> a <fecha de cierre>
**PRs:** <#N, #M, …>

## 1. Backlog comprometido vs. completado

<!-- Todos los tickets de la épica, con sus SP y cómo terminaron. Estados: ✅ Completado, 🔄 En progreso, ⏳ No iniciado (arrastre), ❌ Descartado. -->

| Ticket | SP | Estado |
|---|---|---|
| <T…> · <título> (#N) | <SP> | <estado> |

Total completado: <X>/<Y> story points.

## 2. Objetivos modificados

<!-- Del catálogo de abajo, cuáles tuvieron cambios observables en esta épica y qué cambió concretamente.
     Puede no haber ninguno (épica de infraestructura): se declara explícitamente, no se omite la sección. -->

| # | Objetivo |
|---|---|
| O1 | Detectar residuos en imágenes |
| O2 | Segmentar residuos (máscaras) |
| O3 | Comparar rendimiento: precisión y velocidad |
| O4 | Demo en video |
| O5 | Reproducibilidad (repo, dependencias, datos) |

<O#>: <qué cambió, con la evidencia>.

## 3. Objetivos no modificados

<!-- El resto del catálogo, listado completo. No hace falta explicar cada uno. -->

<O#, O#, …>

## 4. Experimentos

<!-- Una entrada por experimento, acumuladas durante la épica (cada PR que suma JSON en `results/` agrega la suya).
     Formato de cada entrada: -->

### <T…> · <nombre del experimento>

- **Hipótesis:** <qué se esperaba y por qué>
- **Configuración:** <archivo de `configs/`, semilla, split, modelo>
- **Resultado:** <métricas clave y enlace al JSON de `results/`>
- **Decisión:** <qué se hace a partir de esto y por qué>

## 5. Aspectos relevantes

<!-- Se arma al cerrar la épica, a partir de los comentarios de los issues. Concreto, no genérico.
     - Decisiones técnicas y su justificación.
     - Problemas que surgieron y cómo se resolvieron.
     - Desviaciones del plan (tickets abandonados, SP reales mayores a los estimados, tareas movidas). -->

<decisiones, problemas y desviaciones>

## 6. Métricas clave

<!-- Las pocas cifras que resumen la épica, con enlace al JSON de `results/` o al snapshot `results/snapshots/epica-NN.json`. -->

| Métrica | Valor | Fuente |
|---|---|---|
| <métrica> | <valor> | <enlace al JSON> |

## 7. Insumos para el paper

<!-- Qué sección del informe alimenta cada resultado de esta épica: Metodología, Resultados, Análisis, Conclusiones. -->

| Resultado o decisión | Sección del paper |
|---|---|
| <qué> | <dónde va> |

## 8. Pendientes y arrastres

<!-- Tickets sin completar, deuda técnica detectada, cosas para atender en una épica posterior. Si no hay, escribilo. -->

<pendientes>
