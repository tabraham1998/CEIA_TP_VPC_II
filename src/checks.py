#!/usr/bin/env python3
"""Checks de consistencia del repo (T1.7). Los corre el CI y, en local, `make check`.

Uso (desde la raíz del repo):

    python src/checks.py all                 # todos los checks que se pueden correr en local
    python src/checks.py <check> [opciones]  # uno solo: pr-meta, bitacora, results, splits, higiene, calidad, requirements

| Check          | Qué valida |
|----------------|------------|
| `pr-meta`      | Rama `T<n>.<n>-<slug>`, título `T<n>.<n>: …`, `Closes #N` en la primera línea del cuerpo, y que el issue N
|                | exista, sea del mismo ticket y tenga la etiqueta de su épica. |
| `bitacora`     | Si el PR agrega o modifica JSON de `results/<épica>/` o `results/snapshots/`, modifica la bitácora de esa
|                | épica. Con la etiqueta `cierra-epica`, la bitácora está completa. |
| `results`      | Cada JSON de `results/` cumple el esquema de `src/utils/log_run.py`. |
| `splits`       | Si existe `data/splits.json`: ninguna imagen en dos particiones y los conteos coinciden con el manifiesto. |
| `higiene`      | Archivos de hasta 5 MB, sin pesos, `runs/`, imágenes del dataset, `.env` ni claves en el código. |
| `calidad`      | `ruff` y `pytest` sobre `src/` y `tests/`. |
| `requirements` | Todas las dependencias de `requirements*.txt` con versión fijada (`==`). |

En el CI, `pr-meta` y `bitacora` leen los datos del PR de variables de entorno (ver `.github/workflows/ci.yml`).
En local, `pr-meta` solo valida el nombre de la rama, y `bitacora` compara contra `origin/main`.

Todos los checks salvo `calidad` usan solo la biblioteca estándar.
Códigos de salida: 0 todo bien, 1 algún check falló.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]

EPIC_LABELS = {
    1: "epica: fundaciones",
    2: "epica: deteccion",
    3: "epica: segmentacion",
    4: "epica: demo-video",
    5: "epica: informe",
}
CLOSING_LABEL = "cierra-epica"

BRANCH_RE = re.compile(r"^T([1-5])\.(\d+)-[a-z0-9]+(?:-[a-z0-9]+){1,3}$")
TITLE_RE = re.compile(r"^T([1-5])\.(\d+): \S")
CLOSES_RE = re.compile(r"^(?:Closes|Fixes|Resolves) #(\d+)\b", re.IGNORECASE)

BITACORA_SECTIONS = (
    "1. Backlog comprometido vs. completado",
    "2. Objetivos modificados",
    "3. Objetivos no modificados",
    "4. Experimentos",
    "5. Aspectos relevantes",
    "6. Métricas clave",
    "7. Insumos para el paper",
    "8. Pendientes y arrastres",
)
# Etiquetas HTML que pueden aparecer en una bitácora sin ser marcas pendientes de la plantilla.
ALLOWED_TAGS = {"br", "sub", "sup", "b", "i", "em", "strong", "details", "summary", "img", "a", "code", "kbd", "p", "div", "span"}

MAX_FILE_BYTES = 5 * 1024 * 1024
WEIGHT_SUFFIXES = {".pt", ".pth", ".onnx", ".ckpt", ".safetensors"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
ROBOFLOW_NAME_RE = re.compile(r"\.rf\.[0-9a-f]{32}\.")
TEXT_SUFFIXES = {".py", ".ipynb", ".md", ".yml", ".yaml", ".json", ".txt", ".cfg", ".toml", ".ini", ".sh", ".tex"}
# api_key = "…", "token": "…", password='…' con un valor literal largo (en un .ipynb las comillas van escapadas: \\")
SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?i)\b[\w.-]*(?:api[_-]?key|token|secret|password)[\w-]*\\?["']?\s*[:=]\s*\\?["']([A-Za-z0-9_\-./+]{12,})\\?["']""")
SECRET_PATTERNS = (
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),  # tokens de GitHub
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)
# Valores que claramente no son claves: nombres de variables de entorno y datos de prueba.
ENV_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
FAKE_VALUE_RE = re.compile(r"(?i)prueba|secreto|fake|dummy|example|ejemplo|test|placeholder|xxx|changeme|<")
SECRET_ALLOW_MARK = "noqa: secret"
REQUIREMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*(?:\[[A-Za-z0-9_,\-]+\])?==[^=\s;#]+(?:\s*;[^#]*)?$")


# --------------------------------------------------------------------------- utilidades


def git(*args: str, cwd: Path = REPO_ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout


def tracked_files(root: Path = REPO_ROOT) -> list[str]:
    return [line for line in git("ls-files", "-z", cwd=root).split("\0") if line]


def changed_files(base: str, root: Path = REPO_ROOT) -> list[str]:
    """Archivos agregados, modificados o renombrados entre `base` y HEAD (como en el diff de un PR)."""
    out = git("diff", "--name-only", "--diff-filter=AMR", f"{base}...HEAD", cwd=root)
    return [line for line in out.splitlines() if line]


def current_branch(root: Path = REPO_ROOT) -> str:
    return git("rev-parse", "--abbrev-ref", "HEAD", cwd=root).strip()


def ticket_epic(branch: str) -> int | None:
    match = BRANCH_RE.match(branch)
    return int(match.group(1)) if match else None


def bitacora_path(epic: int) -> str:
    return f"docs/bitacoras/epica-{epic:02d}.md"


# --------------------------------------------------------------------------- pr-meta


IssueFetcher = Callable[[int], "Mapping | None"]


def github_issue_fetcher(repo: str, token: str | None) -> IssueFetcher:
    """Lee un issue con la API REST de GitHub. Devuelve None si no existe."""

    def fetch(number: int) -> Mapping | None:
        request = urllib.request.Request(f"https://api.github.com/repos/{repo}/issues/{number}")
        request.add_header("Accept", "application/vnd.github+json")
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code in (404, 410):
                return None
            raise

    return fetch


def check_pr_meta(branch: str, title: str | None = None, body: str | None = None,
                  fetch_issue: IssueFetcher | None = None) -> list[str]:
    """Problemas de la metadata del PR. Sin título/cuerpo (en local) valida solo la rama."""
    problems: list[str] = []
    branch_match = BRANCH_RE.match(branch)
    if not branch_match:
        problems.append(f"la rama '{branch}' no tiene el formato T<épica>.<n>-<slug> (slug de 2 a 4 palabras en minúsculas)")
    ticket = f"T{branch_match.group(1)}.{branch_match.group(2)}" if branch_match else None

    if title is not None:
        title_match = TITLE_RE.match(title)
        if not title_match:
            problems.append(f"el título '{title}' no tiene el formato 'T<épica>.<n>: <qué se hizo>'")
        elif ticket and f"T{title_match.group(1)}.{title_match.group(2)}" != ticket:
            problems.append(f"el título es de T{title_match.group(1)}.{title_match.group(2)} pero la rama es de {ticket}")

    if body is None:
        return problems
    first_line = next((line.strip() for line in body.splitlines() if line.strip()), "")
    closes = CLOSES_RE.match(first_line)
    if not closes:
        problems.append("la primera línea del cuerpo tiene que ser 'Closes #<número del issue>'")
        return problems
    if fetch_issue is None or not ticket:
        return problems

    number = int(closes.group(1))
    issue = fetch_issue(number)
    if issue is None:
        problems.append(f"el issue #{number} no existe")
        return problems
    if issue.get("pull_request"):
        problems.append(f"#{number} es un PR, no un issue")
        return problems
    issue_title = str(issue.get("title", ""))
    if not issue_title.startswith(f"{ticket} "):
        problems.append(f"el issue #{number} es '{issue_title}', no el ticket {ticket}")
    labels = {label["name"] if isinstance(label, Mapping) else str(label) for label in issue.get("labels", [])}
    expected = EPIC_LABELS[int(ticket[1])]
    if expected not in labels:
        problems.append(f"el issue #{number} no tiene la etiqueta '{expected}'")
    return problems


# --------------------------------------------------------------------------- bitacora


def _strip_comments_and_code(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    return re.sub(r"`[^`\n]*`", "", text)


def _placeholders(text: str) -> list[str]:
    found = []
    for match in re.finditer(r"<([^<>\n]+)>", text):
        content = match.group(1).strip()
        if re.match(r"(?i)^(https?://|mailto:)", content):
            continue
        tag = re.match(r"^/?([a-zA-Z][a-zA-Z0-9]*)(\s[^>]*)?/?$", content)
        if tag and tag.group(1).lower() in ALLOWED_TAGS:
            continue
        found.append(match.group(0))
    return found


def check_bitacora_complete(text: str) -> list[str]:
    """Problemas de una bitácora de cierre: secciones en orden, no vacías y sin marcas pendientes."""
    problems: list[str] = []
    clean = _strip_comments_and_code(text)

    title = next((line for line in clean.splitlines() if line.strip()), "")
    if not re.match(r"^# Épica [1-5] · \S", title):
        problems.append("falta el encabezado '# Épica <N> · <Nombre>'")
    for field in ("**Fechas:**", "**PRs:**"):
        if field not in clean:
            problems.append(f"falta {field} en el encabezado")

    headings = [(m.start(), m.end(), m.group(1).strip()) for m in re.finditer(r"^## (.+)$", clean, flags=re.MULTILINE)]
    names = [h[2] for h in headings]
    missing = [s for s in BITACORA_SECTIONS if s not in names]
    for section in missing:
        problems.append(f"falta la sección '## {section}'")
    present = [n for n in names if n in BITACORA_SECTIONS]
    if not missing and present != list(BITACORA_SECTIONS):
        problems.append("las secciones no están en el orden de AGENTS.md, sección 7")
    for k, (_, end, name) in enumerate(headings):
        if name not in BITACORA_SECTIONS:
            continue
        body = clean[end:headings[k + 1][0] if k + 1 < len(headings) else len(clean)]
        if not body.strip():
            problems.append(f"la sección '## {name}' está vacía")

    if re.search(r"\bTODO\b", clean):
        problems.append("quedó un TODO")
    marks = _placeholders(clean)
    if marks:
        problems.append(f"quedaron marcas de la plantilla sin completar: {', '.join(sorted(set(marks))[:5])}")
    return problems


def epics_with_results(files: Iterable[str]) -> set[int]:
    """Épicas cuyos JSON de corridas o snapshot cambian en el PR (lo que define un 'ticket con experimentos')."""
    epics: set[int] = set()
    for path in files:
        run = re.match(r"^results/E([1-5])/[^/]+\.json$", path)
        snap = re.match(r"^results/snapshots/epica-0?([1-5])\.json$", path)
        if run or snap:
            epics.add(int((run or snap).group(1)))
    return epics


def check_bitacora(files: Sequence[str], branch: str, labels: Iterable[str] = (), root: Path = REPO_ROOT) -> list[str]:
    problems: list[str] = []
    changed = set(files)
    for epic in sorted(epics_with_results(files)):
        if bitacora_path(epic) not in changed:
            problems.append(f"el PR registra corridas de E{epic} pero no modifica {bitacora_path(epic)} (AGENTS.md, sección 7)")

    if CLOSING_LABEL in set(labels):
        epic = ticket_epic(branch)
        if epic is None:
            problems.append(f"con la etiqueta '{CLOSING_LABEL}' la rama tiene que indicar la épica (T<épica>.<n>-…)")
            return problems
        path = root / bitacora_path(epic)
        if not path.is_file():
            problems.append(f"con la etiqueta '{CLOSING_LABEL}' tiene que existir {bitacora_path(epic)}")
        else:
            problems.extend(f"{bitacora_path(epic)}: {p}" for p in check_bitacora_complete(path.read_text(encoding="utf-8")))
    return problems


# --------------------------------------------------------------------------- results


def check_results(root: Path = REPO_ROOT) -> list[str]:
    sys.path.insert(0, str(root / "src"))
    try:
        from utils.log_run import iter_result_files, validate_file
    finally:
        sys.path.pop(0)
    results = root / "results"
    if not results.is_dir():
        return []
    problems = []
    for path in iter_result_files([results]):
        problems.extend(f"{path.relative_to(root)}: {p}" for p in validate_file(path))
    return problems


# --------------------------------------------------------------------------- splits


def check_splits(root: Path = REPO_ROOT) -> list[str]:
    path = root / "data" / "splits.json"
    if not path.is_file():
        return []
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        splits: Mapping[str, list] = manifest["splits"]
    except (json.JSONDecodeError, KeyError, TypeError) as exc:
        return [f"data/splits.json no es un manifiesto válido: {exc}"]

    problems: list[str] = []
    seen: dict[str, str] = {}
    for split, names in splits.items():
        if len(set(names)) != len(names):
            problems.append(f"{split}: hay imágenes repetidas dentro de la partición")
        for name in names:
            if name in seen and seen[name] != split:
                problems.append(f"{name} está en {seen[name]} y en {split}")
            seen[name] = split
        expected = manifest.get("stats", {}).get(split, {}).get("images")
        if expected != len(names):
            problems.append(f"{split}: el manifiesto lista {len(names)} imágenes pero sus stats dicen {expected}")
    total = manifest.get("dataset", {}).get("images")
    if total is not None and total != len(seen):
        problems.append(f"el manifiesto tiene {len(seen)} imágenes distintas pero dataset.images dice {total}")
    return problems[:50]


# --------------------------------------------------------------------------- higiene


def looks_like_secret(line: str) -> bool:
    """True si la línea parece tener una clave literal. `# noqa: secret` la exceptúa a propósito."""
    if SECRET_ALLOW_MARK in line:
        return False
    if any(p.search(line) for p in SECRET_PATTERNS):
        return True
    for match in SECRET_ASSIGNMENT_RE.finditer(line):
        value = match.group(1)
        if ENV_NAME_RE.match(value) or FAKE_VALUE_RE.search(value):
            continue
        if re.search(r"[A-Za-z]", value) and re.search(r"\d", value):
            return True
    return False


def check_higiene(files: Sequence[str] | None = None, root: Path = REPO_ROOT) -> list[str]:
    files = tracked_files(root) if files is None else files
    problems: list[str] = []
    for rel in files:
        path = root / rel
        parts = Path(rel).parts
        suffix = path.suffix.lower()
        if not path.is_file():  # borrado en el árbol de trabajo
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            problems.append(f"{rel}: pesa {path.stat().st_size / 1e6:.1f} MB (máximo 5 MB)")
        if suffix in WEIGHT_SUFFIXES:
            problems.append(f"{rel}: los pesos no se versionan")
        if "runs" in parts[:-1]:
            problems.append(f"{rel}: la carpeta runs/ no se versiona")
        if suffix in IMAGE_SUFFIXES and (parts[0] == "data" or ROBOFLOW_NAME_RE.search(path.name)):
            problems.append(f"{rel}: las imágenes del dataset no se versionan")
        if path.name == ".env" or (path.name.startswith(".env.") and path.name != ".env.example"):
            problems.append(f"{rel}: el .env no se versiona")
        if suffix in TEXT_SUFFIXES or path.name.startswith(".env"):
            try:
                text = path.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            for number, line in enumerate(text.splitlines(), 1):
                if looks_like_secret(line):
                    problems.append(f"{rel}:{number}: parece una clave escrita en el archivo")
                    break
    return problems


# --------------------------------------------------------------------------- requirements


def check_requirements(root: Path = REPO_ROOT) -> list[str]:
    problems: list[str] = []
    files = sorted(root.glob("requirements*.txt"))
    if not files:
        return ["no hay requirements.txt"]
    pins: dict[str, dict[str, str]] = {}
    for path in files:
        for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.split(" #")[0].strip()
            if not line or line.startswith("#") or line.startswith("-r "):
                continue
            if not REQUIREMENT_RE.match(line):
                problems.append(f"{path.name}:{number}: '{line}' no tiene la versión fijada con ==")
                continue
            name, version = line.split(";")[0].split("==")
            pins.setdefault(re.sub(r"\[.*\]", "", name).lower().replace("_", "-"), {})[path.name] = version.strip()
    for name, versions in sorted(pins.items()):
        if len(set(versions.values())) > 1:
            problems.append(f"{name} tiene versiones distintas: {versions}")
    return problems


# --------------------------------------------------------------------------- calidad


def check_calidad(root: Path = REPO_ROOT) -> list[str]:
    problems: list[str] = []
    for name, cmd in (("ruff", [sys.executable, "-m", "ruff", "check", "src", "tests"]),
                      ("pytest", [sys.executable, "-m", "pytest", "-q", "tests"])):
        result = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        if result.returncode != 0:
            output = (result.stdout + result.stderr).strip().splitlines()
            problems.append(f"{name} falló:\n      " + "\n      ".join(output[-25:]))
    return problems


# --------------------------------------------------------------------------- CLI


def _env_labels() -> list[str]:
    raw = os.environ.get("PR_LABELS", "")
    if not raw:
        return []
    try:
        return [str(x) for x in json.loads(raw)]
    except json.JSONDecodeError:
        return [x.strip() for x in raw.split(",") if x.strip()]


def run_check(name: str, args: argparse.Namespace) -> list[str]:
    if name == "pr-meta":
        branch = os.environ.get("PR_BRANCH") or current_branch()
        title = os.environ.get("PR_TITLE")
        body = os.environ.get("PR_BODY")
        repo = os.environ.get("GITHUB_REPOSITORY")
        fetcher = github_issue_fetcher(repo, os.environ.get("GH_TOKEN")) if repo and body is not None else None
        return check_pr_meta(branch, title, body, fetcher)
    if name == "bitacora":
        branch = os.environ.get("PR_BRANCH") or current_branch()
        return check_bitacora(changed_files(args.base), branch, _env_labels())
    return {
        "results": check_results,
        "splits": check_splits,
        "higiene": check_higiene,
        "calidad": check_calidad,
        "requirements": check_requirements,
    }[name]()


CHECKS = ("pr-meta", "bitacora", "results", "splits", "higiene", "calidad", "requirements")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Checks de consistencia del repo.")
    parser.add_argument("check", choices=(*CHECKS, "all"))
    parser.add_argument("--base", default=os.environ.get("BASE_REF", "origin/main"),
                        help="contra qué comparar el diff en 'bitacora' (por defecto origin/main)")
    args = parser.parse_args(argv)

    failed = 0
    for name in CHECKS if args.check == "all" else (args.check,):
        try:
            problems = run_check(name, args)
        except (subprocess.CalledProcessError, OSError, urllib.error.URLError) as exc:
            problems = [f"no se pudo correr el check: {exc}"]
        if problems:
            failed += 1
            print(f"✗ {name}")
            for problem in problems:
                print(f"    - {problem}")
        else:
            print(f"✓ {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
