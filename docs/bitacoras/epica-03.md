<!--
Bitácora de la épica 3 (Segmentación). Creada con el primer ticket con experimentos.
Completar backlog, objetivos y cierre cuando corresponda según AGENTS.md, sección 7.
-->

# Épica 3 · Segmentación

**Fechas:** 2026-11-18 a <fecha de cierre>
**PRs:** <#N>

## 1. Backlog comprometido vs. completado

<!-- Completar al cierre de la épica. -->

## 2. Objetivos modificados

<!-- Completar al cierre de la épica. -->

## 3. Objetivos no modificados

<!-- Completar al cierre de la épica. -->

## 4. Experimentos

### T3.1 · Piloto de generación de máscaras con SAM desde cajas

- **Hipótesis:** SAM-B puede generar polígonos para las cajas YOLO con cobertura similar a SAM-L y menor latencia en el hardware local.
- **Configuración:** `notebooks/prueba_sam_mascaras.ipynb`; semilla 42; 100 imágenes de las particiones del split del proyecto, 936 cajas, `imgsz` 1024; tres corridas por modelo en CPU, Windows, Python 3.12, PyTorch 2.15.0+cpu y Ultralytics 8.4.213. Las máscaras se exportaron fuera del repositorio. Comparación visual disponible en `notebooks/ver_mascaras_sam_desde_txt.ipynb`.
- **Resultado:** en las tres corridas exitosas de cada modelo, ambos produjeron 936 polígonos para 936 cajas (cobertura 1,0). La mediana de latencia fue 12,05 s/imagen para SAM-B y 26,43 s/imagen para SAM-L; SAM-B tardó aproximadamente un 54 % menos por imagen en este equipo y configuración. La cobertura cuenta polígonos devueltos y no mide fidelidad de los contornos. El dataset no tiene máscaras de referencia para calcular IoU o Dice. Corridas: [SAM-B 1](../../results/E3/sam-pilot-sam_b-1794963083866473500.json), [SAM-B 2](../../results/E3/sam-pilot-sam_b-1794968328061617300.json), [SAM-B 3](../../results/E3/sam-pilot-sam_b-1795046363020416900.json), [SAM-L 1](../../results/E3/sam-pilot-sam_l-1794965799077065900.json), [SAM-L 2](../../results/E3/sam-pilot-sam_l-1794970954042253900.json), [SAM-L 3](../../results/E3/sam-pilot-sam_l-1795049011453751100.json). SAM-H no pudo cargarse en las tres corridas registradas: [1](../../results/E3/sam-pilot-sam_h-1794965803710477700.json), [2](../../results/E3/sam-pilot-sam_h-1794970959054208000.json), [3](../../results/E3/sam-pilot-sam_h-1795049016700785600.json).
- **Decisión:** SAM-B es la opción preferida para continuar el piloto por su menor latencia y cobertura observada equivalente a SAM-L en esta muestra. La equivalencia de calidad visual debe asentarse luego de inspeccionar pares de máscaras en el notebook comparativo; estos resultados por sí solos no prueban que los contornos sean igual de precisos.

## 5. Aspectos relevantes

<!-- Completar al cierre a partir de los issues de la épica. -->

## 6. Métricas clave

<!-- Consolidar al cierre de la épica con fuentes en results/. -->

## 7. Insumos para el paper

<!-- Completar al cierre de la épica. -->

## 8. Pendientes y arrastres

- Inspeccionar una muestra de comparaciones SAM-B/SAM-L y registrar en el issue si la calidad visual se considera comparable, indicando los casos revisados.
- Evaluar la fidelidad de máscaras con anotaciones de segmentación de referencia si se consiguen; las cajas YOLO actuales no permiten calcularla.
