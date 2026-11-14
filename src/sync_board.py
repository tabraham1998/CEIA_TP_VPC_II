#!/usr/bin/env python3
"""Sincroniza el `Status` de los tickets del Project con el estado real de los issues.

Regla (cada ticket es un issue del repo):
  - issue cerrado                                   -> Hecho
  - issue abierto, todos sus bloqueantes cerrados   -> Lista
  - issue abierto, algún bloqueante abierto         -> Bloqueada
Los tickets «En progreso» y «En revisión» no se tocan: los mueve una persona.

Uso (desde la raíz del repo):

    # Solo muestra qué cambiaría:
    GH_TOKEN=$(gh auth token --user <tu-usuario>) python src/sync_board.py
    # Aplica los cambios:
    GH_TOKEN=$(gh auth token --user <tu-usuario>) python src/sync_board.py --apply

El token se toma de PROJECT_TOKEN o, si no está, de GH_TOKEN. Necesita permiso de lectura sobre el repo y de
escritura sobre el Project. Es idempotente: correrlo dos veces seguidas no cambia nada la segunda vez.
Solo usa la biblioteca estándar. La clave nunca se imprime.

Códigos de salida: 0 todo bien, 1 error al hablar con GitHub, 2 error de configuración (por ejemplo, falta el token).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Mapping

GRAPHQL_URL = "https://api.github.com/graphql"
DEFAULT_REPO = "tabraham1998/CEIA_TP_VPC_II"
DEFAULT_OWNER = "fecheromero"  # dueño del Project (cuenta de usuario u organización)
DEFAULT_PROJECT = 3
TOKEN_ENVS = ("PROJECT_TOKEN", "GH_TOKEN")

BLOQUEADA = "Bloqueada"
LISTA = "Lista"
EN_PROGRESO = "En progreso"
EN_REVISION = "En revisión"
HECHO = "Hecho"
# Estados que mueve una persona: la sincronización no los pisa mientras el issue siga abierto.
MANUAL = {EN_PROGRESO, EN_REVISION}


@dataclass(frozen=True)
class Ticket:
    number: int
    state: str  # OPEN | CLOSED
    status: str | None  # Status actual en el Project (None si no tiene)
    open_blockers: tuple[int, ...]
    item_id: str


@dataclass(frozen=True)
class Change:
    ticket: Ticket
    new_status: str
    reason: str


@dataclass(frozen=True)
class ProjectInfo:
    project_id: str
    status_field_id: str
    options: Mapping[str, str]  # nombre del estado -> id de la opción
    tickets: list[Ticket]


def desired_status(state: str, current: str | None, open_blockers: tuple[int, ...] | list[int]) -> str | None:
    """Devuelve el Status que corresponde, o None si no hay que tocar el ticket."""
    if state == "CLOSED":
        return HECHO if current != HECHO else None
    if current in MANUAL:
        return None
    target = BLOQUEADA if open_blockers else LISTA
    return target if target != current else None


def _reason(ticket: Ticket, new_status: str) -> str:
    if new_status == HECHO:
        return "el issue está cerrado"
    if new_status == BLOQUEADA:
        return "bloqueado por " + ", ".join(f"#{n}" for n in ticket.open_blockers)
    if ticket.status == HECHO:
        return "el issue está abierto (reabierto) y no tiene bloqueantes abiertos"
    return "no tiene bloqueantes abiertos"


def plan_changes(tickets: list[Ticket]) -> list[Change]:
    changes = []
    for ticket in sorted(tickets, key=lambda t: t.number):
        new_status = desired_status(ticket.state, ticket.status, ticket.open_blockers)
        if new_status is not None:
            changes.append(Change(ticket, new_status, _reason(ticket, new_status)))
    return changes


def tickets_from_nodes(nodes: list[dict[str, Any]], repo: str) -> list[Ticket]:
    """Convierte los items crudos del Project en tickets. Ignora borradores, PR e issues de otros repos."""
    tickets = []
    for node in nodes:
        content = node.get("content") or {}
        if "number" not in content or content.get("repository", {}).get("nameWithOwner") != repo:
            continue
        status = (node.get("fieldValueByName") or {}).get("name")
        blockers = tuple(
            sorted(b["number"] for b in (content.get("blockedBy") or {}).get("nodes", []) if b.get("state") == "OPEN")
        )
        tickets.append(Ticket(content["number"], content["state"], status, blockers, node["id"]))
    return tickets


QUERY = """
query($owner: String!, $number: Int!, $after: String) {
  repositoryOwner(login: $owner) {
    ... on ProjectV2Owner {
      projectV2(number: $number) {
        id
        field(name: "Status") { ... on ProjectV2SingleSelectField { id options { id name } } }
        items(first: 100, after: $after) {
          pageInfo { hasNextPage endCursor }
          nodes {
            id
            fieldValueByName(name: "Status") { ... on ProjectV2ItemFieldSingleSelectValue { name } }
            content {
              ... on Issue {
                number
                state
                repository { nameWithOwner }
                blockedBy(first: 50) { nodes { number state } }
              }
            }
          }
        }
      }
    }
  }
}
"""

MUTATION = """
mutation($project: ID!, $item: ID!, $field: ID!, $option: String!) {
  updateProjectV2ItemFieldValue(input: {
    projectId: $project, itemId: $item, fieldId: $field, value: { singleSelectOptionId: $option }
  }) { projectV2Item { id } }
}
"""


class GitHubError(Exception):
    pass


def graphql(token: str, query: str, variables: Mapping[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        GRAPHQL_URL,
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as error:
        raise GitHubError(f"GitHub respondió HTTP {error.code} {error.reason}") from None
    except urllib.error.URLError as error:
        raise GitHubError(f"no se pudo conectar con GitHub: {error.reason}") from None
    if payload.get("errors"):
        raise GitHubError("; ".join(e.get("message", "error desconocido") for e in payload["errors"]))
    return payload["data"]


def fetch_project(token: str, owner: str, number: int, repo: str) -> ProjectInfo:
    nodes: list[dict[str, Any]] = []
    after = None
    while True:
        data = graphql(token, QUERY, {"owner": owner, "number": number, "after": after})
        project = (data.get("repositoryOwner") or {}).get("projectV2")
        if not project:
            raise GitHubError(f"no encuentro el Project {number} de {owner} (¿el token tiene acceso?)")
        nodes += project["items"]["nodes"]
        if not project["items"]["pageInfo"]["hasNextPage"]:
            break
        after = project["items"]["pageInfo"]["endCursor"]
    field = project.get("field") or {}
    if not field.get("id"):
        raise GitHubError("el Project no tiene un campo Status de selección única")
    options = {o["name"]: o["id"] for o in field["options"]}
    return ProjectInfo(project["id"], field["id"], options, tickets_from_nodes(nodes, repo))


def apply_change(token: str, info: ProjectInfo, change: Change) -> None:
    option = info.options.get(change.new_status)
    if option is None:
        raise GitHubError(f"el Project no tiene el estado «{change.new_status}»")
    graphql(token, MUTATION, {
        "project": info.project_id, "item": change.ticket.item_id, "field": info.status_field_id, "option": option,
    })


def main(
    argv: list[str] | None = None,
    env: Mapping[str, str] = os.environ,
    fetch: Callable[[str, str, int, str], ProjectInfo] = fetch_project,
    apply: Callable[[str, ProjectInfo, Change], None] = apply_change,
) -> int:
    parser = argparse.ArgumentParser(description="Sincroniza el Status del Project con el estado de los issues.")
    parser.add_argument("--apply", action="store_true", help="aplicar los cambios (sin esto, solo se muestran)")
    parser.add_argument("--repo", default=env.get("GITHUB_REPOSITORY") or DEFAULT_REPO, help="owner/repo de los issues")
    parser.add_argument("--owner", default=DEFAULT_OWNER, help="dueño del Project")
    parser.add_argument("--project", type=int, default=DEFAULT_PROJECT, help="número del Project")
    args = parser.parse_args(argv)

    token = next((env[name] for name in TOKEN_ENVS if env.get(name)), None)
    if not token:
        print(f"Falta el token de GitHub: definí {' o '.join(TOKEN_ENVS)} (ver docs/tablero.md).", file=sys.stderr)
        return 2

    try:
        info = fetch(token, args.owner, args.project, args.repo)
        changes = plan_changes(info.tickets)
        print(f"{len(info.tickets)} tickets en el Project {args.owner}/{args.project}.")
        if not changes:
            print("El tablero ya está sincronizado: no hay cambios.")
            return 0
        verb = "Aplicando" if args.apply else "Cambios pendientes (usá --apply para aplicarlos)"
        print(f"{verb}: {len(changes)}")
        for change in changes:
            t = change.ticket
            print(f"  #{t.number}: {t.status or '(sin estado)'} -> {change.new_status}  ({change.reason})")
            if args.apply:
                apply(token, info, change)
        if args.apply:
            print(f"Listo: {len(changes)} cambios aplicados.")
    except GitHubError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
