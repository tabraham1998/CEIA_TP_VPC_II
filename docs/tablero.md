# Tablero del proyecto

El backlog vive en los **issues de este repo** y se organiza en el Project de GitHub **«cv2 TP reciclaje»**: https://github.com/users/fecheromero/projects/3

El Project es una vista sobre los issues: no guarda datos propios. Si el Project desapareciera, los issues y sus relaciones seguirían en el repo.

## Vista Kanban

Hay una sola vista, **Kanban**, con una columna por estado. Se lee de izquierda a derecha:

| Columna (`Status`) | Qué significa | Qué hacer |
|---|---|---|
| **Bloqueada** | Tiene alguna dependencia abierta | Nada: esperar a que se cierren sus bloqueantes |
| **Lista** | Todas sus dependencias están cerradas y nadie la tomó | **Es la columna para tomar tareas** |
| **En progreso** | Alguien la está trabajando | — |
| **En revisión** | Tiene un PR abierto | Mergear el PR (ver `AGENTS.md`, sección 5) |
| **Hecho** | PR mergeado e issue cerrado | — |

## Campos de cada ticket

| Campo | Valores |
|---|---|
| `Status` | Bloqueada, Lista, En progreso, En revisión, Hecho |
| `Story points` | Número. Máximo 5 por ticket |
| `Épica` | E1 Fundaciones, E2 Detección, E3 Segmentación, E4 Demo en video, E5 Informe y presentación |
| `Sprint` | Sprint 1 (14 al 20 de nov), Sprint 2 (21 al 27), Sprint 3 (28 de nov al 4 de dic), Cierre (5 al 7 de dic) |

El Sprint es solo un calendario: indica cuándo conviene que se haga cada ticket. La bitácora se escribe por épica, no por sprint.

## Tomar y mover un ticket

- **Moverlo de estado:** arrastrar la tarjeta a otra columna del Kanban, o cambiar el campo `Status` desde el panel del issue.
- **Asignarse:** desde el panel lateral del issue (*Assignees*) o con `gh issue edit <N> --add-assignee @me`. Verificá que `gh` esté usando tu cuenta personal.

## Dependencias

Cada dependencia se marca con la relación nativa de GitHub **«Bloqueado por»** (panel lateral del issue, sección *Relationships*), además de nombrarse en el texto del issue. En ese mismo panel, la sección **«Blocking»** lista los tickets que dependen de él.

Cuando se cierra un issue, hay que revisar los que figuran en su «Blocking»: los que ya no tengan bloqueantes abiertos pasan de **Bloqueada** a **Lista**.

## Crear un ticket nuevo

1. Crear el issue con la plantilla «Ticket de trabajo» (`.github/ISSUE_TEMPLATE/ticket.md`). Si pasa de 5 SP, partirlo.
2. Agregarle la etiqueta `epica: …` y, si corresponde, `opcional`.
3. Marcar sus «Bloqueado por».
4. Cargarlo en el Project con `Story points`, `Épica` y `Sprint`. Su `Status` es **Lista** si no tiene dependencias abiertas y **Bloqueada** si las tiene.

## Etiquetas

| Etiqueta | Uso |
|---|---|
| `epica: fundaciones`, `epica: deteccion`, `epica: segmentacion`, `epica: demo-video`, `epica: informe` | Épica a la que pertenece el ticket |
| `opcional` | Ticket que se toma solo si hay tiempo |
| `cierra-epica` | Se pone en el PR del último ticket de una épica: indica que compila la bitácora |

## Acceso

El Project es de la cuenta `fecheromero`. Quien tenga que editarlo (mover tickets, asignarse) necesita ser colaborador del Project con rol **Write** (Project → Settings → Manage access). Si todavía no lo sos, pedíselo a `fecheromero`, que es quien administra el Project. Para ver el contenido de los issues también hace falta acceso al repo, que ya tienen los colaboradores.

## Recrearlo en otra cuenta

GitHub no copia un Project de una cuenta a otra. Para recrearlo: crear el Project, agregar los campos de la tabla de arriba, crear la vista Kanban agrupada por `Status` y cargar los issues del repo.
