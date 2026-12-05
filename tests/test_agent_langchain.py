import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langgraph.types import Command

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from agent_langchain import creer_agent


class ModeleAvecOutils(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class AgentLangChainTests(unittest.TestCase):
    def test_validation_suspend_la_recherche_et_respecte_le_refus(self):
        for decision in ("approve", "reject"):
            with self.subTest(decision=decision), TemporaryDirectory() as dossier:
                modele = ModeleAvecOutils(responses=[
                    AIMessage(content="", tool_calls=[{
                        "name": "rechercher_manuel", "args": {"question": "Voyant ?"}, "id": "appel"
                    }]),
                    AIMessage(content="Recherche refusée."),
                ])
                pdf = Path(dossier) / "manuel.pdf"
                pdf.touch()
                with patch("agent_langchain.repondre_document", return_value="Page 15") as recherche:
                    agent = creer_agent(pdf, modele, validation=True)
                    config = {"configurable": {"thread_id": "validation"}}
                    pause = agent.invoke({"messages": [("user", "Voyant ?")]}, config)
                    self.assertIn("__interrupt__", pause)
                    recherche.assert_not_called()
                    agent.invoke(Command(resume={"decisions": [{"type": decision}]}), config)
                    self.assertEqual(recherche.call_count, int(decision == "approve"))

    def test_erreur_documentaire_devient_un_message_outil(self):
        modele = ModeleAvecOutils(responses=[
            AIMessage(content="", tool_calls=[{
                "name": "rechercher_manuel", "args": {"question": "Voyant ?"}, "id": "appel"
            }]),
            AIMessage(content="Recherche indisponible."),
        ])
        with TemporaryDirectory() as dossier:
            pdf = Path(dossier) / "manuel.pdf"
            pdf.touch()
            with patch("agent_langchain.repondre_document", side_effect=OSError), self.assertLogs():
                resultat = creer_agent(pdf, modele).invoke(
                    {"messages": [("user", "Voyant ?")]},
                    {"configurable": {"thread_id": "erreur"}},
                )
            erreur = next(message for message in resultat["messages"] if message.type == "tool")
            self.assertEqual(erreur.status, "error")
            self.assertIn("Vérifiez PostgreSQL et Ollama", erreur.text)

    def test_reponse_sourcee_et_memoire_par_conversation(self):
        modele = ModeleAvecOutils(responses=[AIMessage(content="", tool_calls=[{
            "name": "rechercher_manuel", "args": {"question": "Où est le voyant ?"}, "id": "appel"
        }])])
        with TemporaryDirectory() as dossier:
            pdf = Path(dossier) / "manuel.pdf"
            pdf.write_bytes(b"PDF de test")
            with patch("agent_langchain.repondre_document", return_value="Page 15") as repondre:
                agent = creer_agent(pdf, modele)
                config = {"configurable": {"thread_id": "test"}}
                resultat = agent.invoke({"messages": [("user", "Où est le voyant ?")]}, config)
                self.assertEqual(resultat["messages"][-1].text, "Page 15")
                repondre.assert_called_once()
                self.assertEqual(agent.get_state(config).values["messages"][-1].text, "Page 15")
                self.assertFalse(agent.get_state({"configurable": {"thread_id": "autre"}}).values)
