# Épica 1 · Fundaciones: repo, datos y proceso

**Fechas:** 2026-11-14 a 2026-11-16
**PRs:** #30, #31, #32, #33, #35, #36, #37, #38, #39, #40, #42, #43, #44

## 1. Backlog comprometido vs. completado

| Ticket | SP | Estado |
|---|---|---|
| T1.1 · Estructura del repo y dependencias (#1) | 3 | ✅ Completado (PR #30, #33) |
| T1.2 · Script de descarga del dataset (#2) | 2 | ✅ Completado (PR #32, #36) |
| T1.3 · Re-split estratificado y reproducible (#3) | 5 | ✅ Completado (PR #38) |
| T1.4 · EDA sobre el split nuevo (#4) | 3 | ✅ Completado (PR #44, con el cierre de esta épica) |
| T1.5 · Lineamientos, plantillas y tablero (#5) | 3 | ✅ Completado (PR #31, #33) |
| T1.6 · Registro de corridas: esquema JSON y helper (#6) | 3 | ✅ Completado (PR #37) |
| T1.7 · CI de consistencia (#7) | 5 | ✅ Completado (PR #39, #43) |
| T1.8 · Sincronización automática del tablero (#34) | 3 | ✅ Completado (PR #35). El secret `PROJECT_TOKEN` ya está configurado, ver sección 8 |
| T1.9 · Regla de merge para PR apilados (#41) | 1 | ✅ Completado (PR #42) |

Total completado: 28/28 story points. El plan original de la épica eran 24 SP (T1.1 a T1.7); durante la épica se agregaron T1.8 y T1.9 (4 SP).

## 2. Objetivos modificados

| # | Objetivo |
|---|---|
| O1 | Detectar residuos en imágenes |
| O2 | Segmentar residuos (máscaras) |
| O3 | Comparar rendimiento: precisión y velocidad |
| O4 | Demo en video |
| O5 | Reproducibilidad (repo, dependencias, datos) |

O5: el repo ahora se puede clonar, instalar y correr. Las dependencias directas están fijadas con versión exacta (`requirements.txt`). El dataset se baja y se verifica con `src/download_dataset.py` (7324 / 2098 / 1042 imágenes originales). El split del proyecto sale de `src/make_splits.py` con semilla 42 y queda versionado en `data/splits.json`, con un `--check` que comprueba que se reproduce exactamente. Cada corrida se registra con `src/utils/log_run.py` en `results/`. El CI (`.github/workflows/ci.yml`) valida siete aspectos de consistencia en cada PR.

## 3. Objetivos no modificados

O1, O2, O3 y O4. La épica prepara los datos y el proceso de trabajo, pero todavía no entrena ningún modelo ni genera ninguna demo.

## 4. Experimentos

### T1.4 · EDA sobre el split nuevo

- **Hipótesis:** con el re-split de T1.3, las seis clases quedan representadas en train, valid y test con proporciones cercanas a 70 / 15 / 15. El split original tenía el test sin ninguna instancia de GLASS y el valid con solo 33 de PAPER.
- **Configuración:** split de `data/splits.json` (semilla 42, hash `sha256:f6772d8d…`), notebook `notebooks/eda_nuevo_split.ipynb`. Corrido en Windows con Python 3.12.
- **Resultado:** 10.464 imágenes y 74.090 anotaciones, sin imágenes sin etiqueta. Reparto de imágenes: train 7.335 (70,1 %), valid 1.552 (14,8 %) y test 1.577 (15,1 %). Las seis clases aparecen en las tres particiones; el mínimo es 549 instancias (CARDBOARD en valid). Registro en `results/E1/eda.json`.
- **Decisión:** el split nuevo es la base de todos los experimentos siguientes. El desbalance de clases se mantiene (ver sección 5) y se ataca en el ticket T2.4.

## 5. Aspectos relevantes

**Decisiones técnicas**
- **El split original no servía para medir por clase.** Roboflow lo armó por carpeta de origen: el test no tenía ninguna instancia de GLASS y casi ninguna de BIODEGRADABLE o CARDBOARD, y el valid tenía solo 33 de PAPER. Se rehízo el split (T1.3) uniendo las 10.464 imágenes y estratificando por las clases presentes en cada una.
- **Casi-duplicados:** se detectaron 141 grupos (292 imágenes), con un pHash que propone candidatos y una correlación de píxeles que los confirma, ambos invariantes a volteos y rotaciones de 90°. Cada grupo va entero a una sola partición, para evitar que una imagen casi igual aparezca en train y en test.
- **El dataset solo trae bounding boxes** (las 74.090 etiquetas son rectángulos), sin máscaras de segmentación. Para la épica de segmentación se decidió generar máscaras con SAM a partir de las cajas, y decirlo en el informe como una limitación.
- **El dataset no se versiona** (254 MB). Se descarga con un script que verifica los conteos, y la clave de Roboflow se lee de una variable de entorno o del `.env`, que git ignora.
- **Un solo tablero Kanban** en lugar de las tres vistas previstas, con la columna «Lista» como lista de tareas para tomar.

**Problemas y cómo se resolvieron**
- **Python x86_64 bajo Rosetta en Mac con Apple Silicon:** pip instalaba `torch 2.2.2`, que falla con `numpy 2` y no usa la GPU. Se fijaron versiones y el README exige un Python 3.11 nativo arm64.
- **PR apilados que no llegaron a `main`, tres veces:** #31 y #32 se mergearon a la rama `T1.1-estructura-repo` cuando #30 ya estaba en `main`, y #39 se mergeó a `T1.6-registro-corridas` después de #37. Se reintegraron con #33 y #43, y se agregó una regla en `AGENTS.md` (T1.9): el PR apilado cambia su base a `main` antes de mergearse, y después se verifica que el cambio llegó.
- **Notebook de 8,6 MB:** `notebooks/eda.ipynb` (agregado en #40) hacía fallar el check `higiene` del CI (máximo 5 MB). Se vaciaron las salidas de tres celdas con imágenes y quedó en 0,29 MB.
- **Un conteo equivocado en un issue:** el ticket de segmentación decía 73.090 cajas; son 74.090. Lo detectó el EDA de T1.4.

**Desviaciones del plan**
- Se agregaron T1.8 (sincronización del tablero) y T1.9 (regla de PR apilados), que no estaban en el plan: +4 SP.
- El repo es privado en plan gratuito, así que GitHub no puede bloquear el merge por un check en rojo. El CI avisa y la regla del equipo es tratar un rojo como bloqueante.

## 6. Métricas clave

| Métrica | Valor | Fuente |
|---|---|---|
| Imágenes del dataset | 10.464 | `results/E1/eda.json` |
| Anotaciones (bounding boxes) | 74.090 | `results/E1/eda.json` |
| Imágenes sin etiqueta | 0 | `results/E1/eda.json` |
| Imágenes por partición (train / valid / test) | 7.335 / 1.552 / 1.577 (70,1 % / 14,8 % / 15,1 %) | `data/splits.json` |
| Grupos de casi-duplicados | 141 (292 imágenes) | PR #38 |
| Mínimo de instancias por clase y partición | 549 (CARDBOARD en valid) | `data/splits.json` |
| Peso de BIODEGRADABLE sobre el total de anotaciones | 61,3 % (45.407 de 74.090) | `results/E1/eda.json` |
| Peso de PAPER y de CARDBOARD | 5,9 % y 6,3 % | `results/E1/eda.json` |
| Duración de cada check del CI | entre 6 y 17 s | PR #43 |

## 7. Insumos para el paper

| Resultado o decisión | Sección del paper |
|---|---|
| Sesgo del split original y re-split estratificado con casi-duplicados agrupados | Metodología |
| Distribución por clase y desbalance (BIODEGRADABLE 61,3 %) | Metodología y Resultados |
| El dataset trae solo cajas; máscaras generadas con SAM | Metodología y Conclusiones (limitación) |
| Versiones fijadas, semilla 42, manifiesto del split y CI | Metodología (reproducibilidad) |

## 8. Pendientes y arrastres

- **Tests en Windows:** en el PR #44 se informó que 3 pruebas fallan en Windows (dos por permisos para crear enlaces simbólicos y una por separadores de ruta). En el CI, que corre en Linux, pasan.
- **Entorno del EDA:** `eda.json` se generó en Windows con Python 3.12, y el README garantiza Python 3.11. Además el registro tiene `git.dirty: true`, o sea que se generó con cambios sin commitear: no garantiza reproducir el análisis con solo el commit registrado.
- **Workflow de sincronización del tablero:** el secret `PROJECT_TOKEN` está configurado. Falta confirmar la primera ejecución con el token, que será la del merge de este PR: en el registro tiene que aparecer «tickets en el Project» y no el aviso «PROJECT_TOKEN no está configurado».
- **Notebooks con salidas pesadas:** nada impide que alguien vuelva a guardar `eda.ipynb` con las imágenes. Conviene vaciar las salidas antes de commitear, o usar `nbstripout`.
