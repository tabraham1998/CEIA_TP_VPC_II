# Paper

Fuentes LaTeX del informe, con la plantilla IEEE de conferencia (`IEEEtran`).

| Archivo | Qué tiene | Ticket |
|---|---|---|
| `main.tex` | Preámbulo, título y orden de las secciones | T5.2 |
| `secciones/metodologia.tex` | Metodología | T5.2 |
| `secciones/resultados.tex` | Resultados y análisis | T5.3 |
| `secciones/resumen.tex`, `introduccion.tex`, `conclusiones.tex` | Resumen, introducción y conclusiones | T5.4 |
| `referencias.bib` | Bibliografía; el campo `annote` de cada entrada dice por qué se cita y no se imprime | T5.1 |
| `generated/datos.tex` | Cifras del texto como macros (`\NumImagenes`, `\Semilla`, …). **Generado: no se edita a mano** | — |

## Compilar

```bash
brew install tectonic   # una sola vez (o cualquier distribución de LaTeX con latexmk)
make paper              # regenera las cifras y deja el PDF en paper/build/main.pdf
```

## Cifras

Ningún número del paper se escribe a mano (AGENTS.md, reglas 2.7 y 9). Para usar una cifra nueva:

1. Agregala en `macros()` de `src/paper_numbers.py`, calculada desde `results/`, `configs/` o `data/splits.json`.
2. Corré `make paper-data` y usá la macro en el texto, con llaves vacías al final: `\NumImagenes{}`.
3. Commiteá `generated/datos.tex`. Un test falla si no está al día.

Lo que todavía falta escribir está marcado con `\pendiente{…}`, que se ve en el PDF. No debería quedar ninguna marca en la versión entregada.
