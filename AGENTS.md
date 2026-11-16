# Lineamientos de trabajo — TP Visión por Computadora II (Grupo 12)

Este archivo es **obligatorio** para las cuatro personas del grupo y para cualquier agente que trabaje en el repo. Si una regla acá choca con una instrucción puntual, se frena y se consulta; no se salta.

Plazo: exposición y entrega el **7 de diciembre de 2026** (paper y repo hasta las 23:59). Contexto, alcance y tareas están en los issues del repo y en el [Project «cv2 TP reciclaje»](https://github.com/users/fecheromero/projects/3).

> **Estado de la automatización.** Las plantillas de issue, de PR y de bitácora ya existen, y también el helper `log_run` con su esquema (`results/README.md`). Todavía faltan los checks del CI y `make check` (T1.7). Mientras no estén mergeados, no hay checks que esperar: antes de abrir el PR, verificá a mano la rama, el título, `Closes #N` y la plantilla completa, y validá los JSON con `python src/utils/log_run.py --validate results/`.
>
> **Sincronización del tablero.** `src/sync_board.py` y el workflow `Sincronizar tablero` dejan el `Status` de cada ticket de acuerdo con el estado de los issues. El workflow necesita el secret `PROJECT_TOKEN`; mientras no esté cargado, no hace nada y los cambios se aplican a mano con el script.
>
> La rama principal de este repo es `main`.

## 1. Estructura del repo

| Carpeta | Qué va ahí |
|---|---|
| `src/` | Código reutilizable (entrenamiento, evaluación, benchmark, utilidades). |
| `tests/` | Pruebas de lo que hay en `src/`. |
| `notebooks/` | Exploración y análisis. Sin lógica que otro script necesite importar. |
| `configs/` | Un YAML por experimento. Los hiperparámetros viven acá, no en el código. |
| `data/` | Solo manifiestos livianos (`splits.json`). Las imágenes **nunca** van a git. |
| `results/` | Un JSON por corrida y los snapshots por épica (ver sección 6). |
| `docs/` | Cómo se usa el tablero (`tablero.md`), bitácoras (`docs/bitacoras/epica-NN.md`) y notas técnicas. El backlog vive en los issues, no acá. |
| `paper/` | Fuentes LaTeX del informe y el `.bib`. |

**No se versiona nunca:** imágenes del dataset, pesos (`*.pt`, `*.pth`), `runs/`, videos, claves o tokens.

## 2. Reglas generales

1. **Todo trabajo tiene un ticket.** Si no hay issue, no se empieza. Si surge trabajo nuevo, primero se crea el issue (con SP, alcance y criterio de aceptación).
2. **Ninguna tarea supera 5 SP.** Si una crece, se parte en dos issues antes de seguir.
3. **Nadie hace push directo a `main`.** Todo entra por PR.
4. **Nada se hace en secreto.** Los cambios de alcance, los bloqueos y las decisiones se comentan en el issue.
5. **Semilla fija: 42** en todo lo que tenga aleatoriedad. El split, el entrenamiento y el muestreo deben ser reproducibles.
6. **Idioma:** documentación, issues, commits y bitácoras en español. Identificadores del código en inglés.
7. **Las cifras del informe salen de `results/`.** Ningún número se copia a mano.

## 3. Estados del ticket en el Project

`Bloqueada → Lista → En progreso → En revisión → Hecho`

- **Bloqueada:** tiene alguna dependencia abierta (relación «Bloqueado por» del issue).
- **Lista:** todas sus dependencias están cerradas y nadie la tomó.
- Cada persona tiene como máximo **2 tickets en progreso** a la vez.

**El backlog se actualiza en cada transición. Es obligatorio y es parte del trabajo, no un extra:**

| Momento | Qué se hace | Quién |
|---|---|---|
| Tomar un ticket | Asignarse el issue, pasarlo a **En progreso** y crear la rama | Quien lo toma |
| Abrir el PR | Pasarlo a **En revisión** | Autor del PR |
| Aparece un bloqueo | Comentar en el issue, marcar «Bloqueado por» y pasarlo a **Bloqueada** | Quien lo detecta |
| Cambia el alcance o los SP | Comentar el cambio en el issue antes de seguir. Si pasa de 5 SP, partirlo | Quien lo detecta |
| Mergear el PR | Verificar que el issue se cerró y está en **Hecho** | Autor del PR |
| Cerrar un ticket | Revisar los que dependían de él: los que ya no tengan bloqueos pasan a **Lista**. Lo hace la sincronización del tablero; si no está activa o el tablero no coincide, correr `python src/sync_board.py --apply` (ver [`docs/tablero.md`](docs/tablero.md)) | Autor del PR |
| Abandonar un ticket | Comentar el motivo, quitarse como asignado y devolverlo a **Lista** | Quien lo abandona |

## 4. Iniciar un ticket

1. Elegí un ticket de la columna **Lista** del tablero Kanban del Project, sin asignado (ver [`docs/tablero.md`](docs/tablero.md)).
2. Leé su issue completo: alcance, criterio de aceptación y dependencias.
3. Asignate el issue y pasalo a **En progreso**.
4. Creá la rama desde `main` actualizado, con este nombre:

   ```
   T<épica>.<n>-<slug-corto>      ejemplo: T1.3-resplit-estratificado
   ```

   El *slug* va en minúsculas y con guiones, de 2 a 4 palabras.

5. Si el alcance real difiere del issue, comentalo en el issue **antes** de seguir.

**Ticket nuevo.** Si surge trabajo que no está en el backlog, primero se crea el issue con la plantilla «Ticket de trabajo» (`.github/ISSUE_TEMPLATE/ticket.md`) y se carga en el Project. Los pasos están en [`docs/tablero.md`](docs/tablero.md).

## 5. Terminar un ticket y crear el PR

Un ticket está terminado cuando se cumple el **criterio de aceptación del issue y la definición de hecho**:
- PR mergeado.
- Métricas registradas en `results/` si hubo corrida.
- Documentación afectada actualizada.
- Bitácora al día, si el ticket tuvo experimentos (sección 7).

**Requisitos del PR (el CI los valida):**
- **Rama:** `T<épica>.<n>-<slug>`.
- **Título:** `T<épica>.<n>: <qué se hizo>` (ejemplo: `T1.3: Re-split estratificado del dataset`). El título del *issue* usa «·» (`T1.3 · …`) y el del PR usa «:».
- **Cuerpo:** completo según la plantilla del repo. Incluye `Closes #<N>` con el número del issue, en la primera línea.
- **Un solo ticket por PR.** PR chicos: si el diff es difícil de revisar, se parte.
- **PR apilados.** Si tu ticket necesita código de un PR que todavía no se mergeó, podés apilar: la rama sale de la del PR previo y tu PR apunta a esa rama como base. Indicalo al principio del cuerpo («Apilado sobre #N»).
  - **Orden de merge: primero el PR base, y recién después los apilados.** Cada PR apilado tiene que tener la base en `main` **antes** de mergearse: cuando el PR base llegue a `main`, abrí el PR apilado, *Edit* y cambiá la base a `main`, y rebaseá: `git rebase --onto main <rama-base> <tu-rama>`.
  - **Nunca mergees un PR cuya base no sea `main`.** Si se mergea sobre la rama intermedia, el cambio queda en esa rama y **no llega a `main`**, aunque GitHub marque el PR como mergeado. Ya pasó con #31, #32 y #39.
  - **Verificación obligatoria:** después de mergear, confirmá que los archivos del ticket están en `main` y que su issue quedó cerrado.
- **Revisión:** no es obligatoria. Quien quiera una segunda opinión la pide en el PR. Antes de mergear, el autor se relee el diff completo.
- **Merge:** lo hace el autor, en *squash* y con el CI en verde. El repo es privado en plan gratuito y GitHub no puede bloquear el merge: **un check en rojo se trata como bloqueante igual**. Un agente no mergea salvo que la persona se lo pida explícitamente.
- **Antes de abrir el PR**, correr `make check` en local (reproduce los checks del CI).

## 6. Métricas y resultados

Toda corrida de entrenamiento, evaluación o benchmark se registra con `src/utils/log_run.py`, que escribe `results/<épica>/<run_id>.json`. El esquema está documentado en `results/README.md`.

**Momentos obligatorios de registro:**
1. Al terminar cada corrida, aunque salga mal o se descarte.
2. Al cerrar una épica: un snapshot en `results/snapshots/epica-NN.json` con las métricas que resumen la épica.
3. Al descartar un experimento: el JSON queda y se anota el motivo en la bitácora.

Los pesos entrenados van fuera de git. El JSON guarda el enlace.

## 7. Bitácora

Hay una bitácora por épica: `docs/bitacoras/epica-NN.md`, con la estructura de `docs/bitacoras/_plantilla.md`. Es la fuente de la retrospectiva y de las secciones de metodología y resultados del paper.

**Cuándo hay que escribirla (obligatorio):**

Un **ticket con experimentos** es el que, en su PR, agrega o modifica archivos JSON en `results/` (`results/<épica>/*.json` o `results/snapshots/*.json`). Es una regla objetiva: si hay una corrida registrada, hay entrada. Los demás archivos de `results/`, como su README, no cuentan.

| Momento | Qué se escribe |
|---|---|
| **PR de un ticket con experimentos** | Una entrada en la sección «Experimentos» de la bitácora de su épica: hipótesis, configuración, resultado y qué se decide a partir de él. El primer PR con experimentos de la épica crea el archivo desde la plantilla. |
| **PR de un ticket sin experimentos** | Nada. Las decisiones, los problemas y los cambios de alcance se dejan como comentarios en el issue. |
| **Último ticket de una épica** | El PR lleva la etiqueta `cierra-epica` y **compila la bitácora**: completa todas las secciones, consolidando las entradas de experimentos y los comentarios de los issues de la épica. |

Un ticket es el **último de su épica** cuando, al mergearlo, no queda abierto ningún otro issue con la etiqueta de esa épica (sin contar los `opcional`).

**Secciones de la bitácora de cierre**, en este orden, después del encabezado (épica, fechas y PRs):
1. Backlog comprometido contra completado (tickets, SP, estado).
2. Objetivos modificados: del catálogo O1 a O5 (O1 detectar, O2 segmentar, O3 comparar rendimiento, O4 demo en video, O5 reproducibilidad).
3. Objetivos no modificados.
4. Experimentos: una entrada por experimento, acumuladas durante la épica.
5. Aspectos relevantes: decisiones con su justificación, problemas y su resolución, y desviaciones del plan. Concreto, no genérico. Se arma al cerrar, a partir de los comentarios de los issues.
6. Métricas clave, con enlaces a los JSON de `results/`.
7. Insumos para el paper: qué sección del informe alimenta cada resultado.
8. Pendientes y arrastres.

Una bitácora de cierre con secciones vacías o sin completar no es válida; el CI lo detecta.

## 8. Reglas adicionales para agentes

- Antes de trabajar, leé este archivo y el issue del ticket. No trabajes en nada que no esté en un ticket asignado a tu usuario.
- Trabajá con la **identidad de git de la persona a la que asistís**, no con otra. Verificá `git config user.email` antes de commitear.
- **Pedí confirmación** antes de: crear o cerrar issues, modificar el Project, abrir PR, pushear o borrar archivos.
- Nunca hagas `force push`. No mergees un PR salvo que la persona te lo pida explícitamente.
- No inventes métricas ni números: si no hay un JSON en `results/`, el dato no existe.
- Si un paso de este documento no se puede cumplir, decilo en el issue. No lo omitas en silencio.
- Si detectás que el tablero y el estado real del repo no coinciden, avisá y corregí. No lo ignores.

## 9. Qué no hacer

- Commitear dataset, pesos, videos o claves.
- Tocar archivos de un ticket ajeno sin avisar en su issue.
- Cambiar el split (`data/splits.json`) o la semilla sin un ticket específico: invalida las comparaciones.
- Cerrar un ticket sin cumplir su criterio de aceptación.
- Dejar números del paper escritos a mano.
