"""Pruebas de src/sync_board.py. No usan red: GitHub se reemplaza por datos en memoria.

Correr desde la raíz del repo:  python -m unittest discover -s tests -v
"""
import contextlib
import io
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sync_board as sb  # noqa: E402

REPO = "tabraham1998/CEIA_TP_VPC_II"


def ticket(number, state="OPEN", status=sb.BLOQUEADA, blockers=()):
    return sb.Ticket(number, state, status, tuple(blockers), f"item-{number}")


class DesiredStatusTest(unittest.TestCase):
    def test_tabla_de_casos(self):
        casos = [
            # (estado del issue, status actual, bloqueantes abiertos, resultado esperado)
            ("CLOSED", sb.LISTA, (), sb.HECHO),
            ("CLOSED", sb.BLOQUEADA, (3,), sb.HECHO),
            ("CLOSED", sb.EN_REVISION, (), sb.HECHO),
            ("CLOSED", None, (), sb.HECHO),
            ("CLOSED", sb.HECHO, (), None),
            ("OPEN", sb.BLOQUEADA, (), sb.LISTA),
            ("OPEN", sb.BLOQUEADA, (4,), None),
            ("OPEN", sb.LISTA, (4,), sb.BLOQUEADA),
            ("OPEN", sb.LISTA, (), None),
            ("OPEN", None, (), sb.LISTA),
            ("OPEN", None, (2,), sb.BLOQUEADA),
            ("OPEN", sb.HECHO, (), sb.LISTA),  # reabierto, o movido a Hecho sin cerrarse
            ("OPEN", sb.HECHO, (7,), sb.BLOQUEADA),
            ("OPEN", sb.EN_PROGRESO, (), None),  # lo mueve una persona
            ("OPEN", sb.EN_PROGRESO, (9,), None),
            ("OPEN", sb.EN_REVISION, (), None),
        ]
        for state, current, blockers, esperado in casos:
            with self.subTest(state=state, current=current, blockers=blockers):
                self.assertEqual(sb.desired_status(state, current, blockers), esperado)


class PlanChangesTest(unittest.TestCase):
    def test_cerrar_el_ultimo_bloqueante_desbloquea_a_los_dependientes(self):
        tickets = [
            ticket(1, state="CLOSED", status=sb.EN_REVISION),
            ticket(2, status=sb.BLOQUEADA, blockers=()),  # su bloqueante #1 ya se cerró
            ticket(3, status=sb.BLOQUEADA, blockers=(2,)),  # sigue bloqueado por #2
        ]
        cambios = {c.ticket.number: c.new_status for c in sb.plan_changes(tickets)}
        self.assertEqual(cambios, {1: sb.HECHO, 2: sb.LISTA})

    def test_es_idempotente(self):
        tickets = [
            ticket(1, state="CLOSED", status=sb.LISTA),
            ticket(2, status=sb.BLOQUEADA),
            ticket(3, status=sb.LISTA, blockers=(2,)),
            ticket(4, status=sb.EN_PROGRESO),
        ]
        cambios = sb.plan_changes(tickets)
        self.assertTrue(cambios)
        aplicados = {c.ticket.number: c.new_status for c in cambios}
        despues = [replace(t, status=aplicados.get(t.number, t.status)) for t in tickets]
        self.assertEqual(sb.plan_changes(despues), [], "una segunda pasada no debe cambiar nada")

    def test_no_toca_los_tickets_en_progreso_ni_en_revision(self):
        tickets = [ticket(1, status=sb.EN_PROGRESO, blockers=(9,)), ticket(2, status=sb.EN_REVISION)]
        self.assertEqual(sb.plan_changes(tickets), [])

    def test_ordena_por_numero_y_explica_el_motivo(self):
        cambios = sb.plan_changes([ticket(9, status=sb.LISTA, blockers=(3, 5)), ticket(2, state="CLOSED")])
        self.assertEqual([c.ticket.number for c in cambios], [2, 9])
        self.assertIn("cerrado", cambios[0].reason)
        self.assertIn("#3", cambios[1].reason)
        self.assertIn("#5", cambios[1].reason)


class TicketsFromNodesTest(unittest.TestCase):
    def node(self, number, state="OPEN", status="Lista", repo=REPO, blockers=()):
        return {
            "id": f"item-{number}",
            "fieldValueByName": {"name": status} if status else None,
            "content": {
                "number": number, "state": state, "repository": {"nameWithOwner": repo},
                "blockedBy": {"nodes": [{"number": n, "state": s} for n, s in blockers]},
            },
        }

    def test_solo_cuenta_los_bloqueantes_abiertos(self):
        nodes = [self.node(8, blockers=[(6, "OPEN"), (1, "CLOSED")])]
        (t,) = sb.tickets_from_nodes(nodes, REPO)
        self.assertEqual(t.open_blockers, (6,))
        self.assertEqual((t.number, t.state, t.status, t.item_id), (8, "OPEN", "Lista", "item-8"))

    def test_ignora_borradores_pull_requests_e_issues_de_otros_repos(self):
        nodes = [
            {"id": "borrador", "content": {}},
            {"id": "sin-contenido", "content": None},
            {"id": "pr", "content": {"title": "un PR sin number en este fragmento"}},
            self.node(5, repo="otra-persona/otro-repo"),
            self.node(6),
        ]
        self.assertEqual([t.number for t in sb.tickets_from_nodes(nodes, REPO)], [6])

    def test_ticket_sin_status(self):
        (t,) = sb.tickets_from_nodes([self.node(3, status=None)], REPO)
        self.assertIsNone(t.status)


class MainTest(unittest.TestCase):
    def setUp(self):
        self.info = sb.ProjectInfo(
            "P1", "F1", {sb.LISTA: "o-lista", sb.HECHO: "o-hecho", sb.BLOQUEADA: "o-bloq"},
            [ticket(1, state="CLOSED", status=sb.EN_REVISION), ticket(2, status=sb.BLOQUEADA)],
        )
        self.aplicados = []

    def run_main(self, argv, env):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = sb.main(
                argv, env=env,
                fetch=lambda token, owner, number, repo: self.info,
                apply=lambda token, info, change: self.aplicados.append(change.ticket.number),
            )
        return code, out.getvalue(), err.getvalue()

    def test_sin_token_falla_con_codigo_2(self):
        code, _, err = self.run_main([], {})
        self.assertEqual(code, 2)
        self.assertIn("PROJECT_TOKEN", err)

    def test_sin_apply_solo_muestra_el_plan(self):
        code, out, _ = self.run_main([], {"GH_TOKEN": "t"})
        self.assertEqual(code, 0)
        self.assertEqual(self.aplicados, [])
        self.assertIn("--apply", out)
        self.assertIn("#1", out)

    def test_con_apply_aplica_los_cambios(self):
        code, out, _ = self.run_main(["--apply"], {"GH_TOKEN": "t"})
        self.assertEqual(code, 0)
        self.assertEqual(self.aplicados, [1, 2])
        self.assertIn("2 cambios aplicados", out)

    def test_project_token_tiene_prioridad_sobre_gh_token(self):
        tokens = []
        with contextlib.redirect_stdout(io.StringIO()):
            sb.main([], env={"PROJECT_TOKEN": "del-secret", "GH_TOKEN": "otro"},
                    fetch=lambda token, *a: tokens.append(token) or self.info)
        self.assertEqual(tokens, ["del-secret"])

    def test_tablero_ya_sincronizado(self):
        self.info = sb.ProjectInfo("P1", "F1", {}, [ticket(1, state="CLOSED", status=sb.HECHO)])
        code, out, _ = self.run_main(["--apply"], {"GH_TOKEN": "t"})
        self.assertEqual(code, 0)
        self.assertEqual(self.aplicados, [])
        self.assertIn("ya está sincronizado", out)

    def test_la_clave_nunca_se_imprime(self):
        _, out, err = self.run_main(["--apply"], {"GH_TOKEN": "ghp_secreto-123"})
        self.assertNotIn("ghp_secreto-123", out + err)

    def test_error_de_github_devuelve_1(self):
        def roto(*args):
            raise sb.GitHubError("HTTP 401")

        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = sb.main([], env={"GH_TOKEN": "t"}, fetch=roto)
        self.assertEqual(code, 1)
        self.assertIn("401", err.getvalue())


if __name__ == "__main__":
    unittest.main()
