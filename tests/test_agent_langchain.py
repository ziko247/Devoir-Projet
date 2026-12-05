import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from agent_langchain import creer_agent


class ModeleAvecOutils(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        return self


class AgentLangChainTests(unittest.TestCase):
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
