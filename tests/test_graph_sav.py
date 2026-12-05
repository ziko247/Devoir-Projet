import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from graph_sav import creer_graphe


class GrapheSAVTests(unittest.TestCase):
    def test_documentation_consulte_le_rag_puis_revient_a_l_orchestrateur(self):
        question = "Où se trouve le voyant de défaut du ventilateur sur la figure 3 ?"
        with patch("graph_sav.repondre", return_value="Coin supérieur droit.\n\nSources\npage 15") as rag:
            graphe = creer_graphe(Path("manuel.pdf"))
            etapes = list(graphe.stream({"question": question}, stream_mode="updates"))

        self.assertEqual([next(iter(etape)) for etape in etapes],
                         ["orchestrateur", "agent_documentaire", "orchestrateur"])
        self.assertEqual(etapes[0]["orchestrateur"]["categorie"], "documentation")
        self.assertIn("page 15", etapes[1]["agent_documentaire"]["reponse"])
        rag.assert_called_once_with(question, Path("manuel.pdf"))

    def test_garantie_emprunte_sa_propre_branche(self):
        question = "Est-ce que mon imprimante est encore sous garantie ? Son numéro de série est PX200-0042."
        with patch("graph_sav.repondre") as rag:
            graphe = creer_graphe(Path("manuel.pdf"))
            etapes = list(graphe.stream({"question": question}, stream_mode="updates"))

        self.assertEqual([next(iter(etape)) for etape in etapes],
                         ["orchestrateur", "agent_garantie", "orchestrateur"])
        self.assertEqual(etapes[0]["orchestrateur"]["categorie"], "garantie")
        self.assertTrue(etapes[1]["agent_garantie"]["reponse"])
        rag.assert_not_called()
