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

Cuando se cierra un issue, los que figuran en su «Blocking» y ya no tienen bloqueantes abiertos pasan de **Bloqueada** a **Lista**. Eso lo hace la sincronización del tablero (sección siguiente); si no está activa, se hace a mano o corriendo el script.

## Sincronización del tablero

`src/sync_board.py` deja el `Status` de cada ticket de acuerdo con el estado real de los issues:

| Situación del issue | Status que le corresponde |
|---|---|
| Cerrado | **Hecho** |
| Abierto, con todos sus bloqueantes cerrados | **Lista** |
| Abierto, con algún bloqueante abierto | **Bloqueada** |

No toca los tickets que están **En progreso** o **En revisión**: esos los mueve una persona. Es idempotente: correrlo dos veces seguidas no cambia nada la segunda vez. Usa solo la biblioteca estándar de Python, así que no hay nada que instalar.

### Correrlo a mano

Hace falta un token con permiso sobre el repo y sobre el Project: el de `gh` de una persona con rol Write en el Project sirve.

```bash
GH_TOKEN=$(gh auth token --user <tu-usuario>) python src/sync_board.py            # solo muestra qué cambiaría
GH_TOKEN=$(gh auth token --user <tu-usuario>) python src/sync_board.py --apply    # aplica los cambios
```

### Que corra solo (GitHub Actions)

El workflow `.github/workflows/sync-board.yml` ejecuta el script con `--apply` cuando se cierra o se reabre un issue, cuando se mergea un PR, a mano desde la pestaña *Actions* y una vez por hora (marcar una relación «Bloqueado por» no dispara ningún evento, y el horario cubre ese caso). Para escribir en el Project necesita un **token personal guardado como *secret* del repo**: el token que las Actions traen por defecto no puede editar un Project de una cuenta de usuario. Mientras el *secret* no exista, el workflow avisa y termina sin error.

**Configurarlo, una sola vez:**

1. **Quién:** la persona que cargue el *secret* tiene que ser Admin del repo (Tomás) y colaborador del Project con rol Write. Lo más simple es que **genere su propio token**, así no hay que pasarle un token a nadie.
2. En GitHub: *Settings → Developer settings → Personal access tokens → Tokens (classic) → Generate new token (classic)*.
3. Nombre: `sync-board CEIA_TP_VPC_II`. Vencimiento: unos días después del 7 de diciembre. Permisos (*scopes*): **`repo`** y **`project`**. Hasta donde sabemos, los tokens de acceso granular no sirven para Projects de una cuenta de usuario.
4. Copiar el token (se muestra una sola vez).
5. Guardarlo como *secret* con el nombre exacto **`PROJECT_TOKEN`**:

   ```bash
   gh secret set PROJECT_TOKEN -R tabraham1998/CEIA_TP_VPC_II
   ```

   `gh` pide el valor por la terminal. También se puede desde *Repo → Settings → Secrets and variables → Actions → New repository secret*.
6. Probarlo: pestaña *Actions → Sincronizar tablero → Run workflow*. En el registro tiene que aparecer «El tablero ya está sincronizado» o la lista de cambios aplicados.

**Cuidados con el token:** no lo pegues en chats, issues, PR ni en el `.env` del repo, y revocalo al terminar el TP (*Settings → Developer settings → Tokens*). Da acceso a tus repos y Projects, no solo a este.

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
