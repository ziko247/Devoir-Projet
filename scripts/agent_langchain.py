"""Interroger un PDF indexé dans une conversation LangChain en terminal."""
import argparse
import hashlib
from pathlib import Path

from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver

from agent import GENERATEUR
from figures import OLLAMA
from indexer import ROOT
from question import repondre_document


def creer_agent(pdf, modele=None):
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()

    @tool(return_direct=True)
    def rechercher_manuel(question: str) -> str:
        """Cherche dans le PDF indexé et renvoie la réponse avec ses sources."""
        return repondre_document(question, digest, pdf.name)

    if modele is None:
        modele = ChatOllama(model=GENERATEUR, base_url=OLLAMA.removesuffix("/api"),
                            temperature=0, reasoning=False, num_ctx=8192,
                            client_kwargs={"timeout": 180, "trust_env": False})
    return create_agent(
        modele,
        tools=[rechercher_manuel],
        system_prompt=(
            "Réponds en français. Pour toute nouvelle question sur le manuel, "
            "appelle rechercher_manuel avec une question autonome et conserve les "
            "numéros de figure ou de tableau demandés. Si la relance demande seulement "
            "la page d'une réponse précédente, cite la source déjà présente dans "
            "la conversation. Si la référence est ambiguë, demande une précision."
        ),
        checkpointer=InMemorySaver(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / "data" / "nvidia-dgx-service.pdf")
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF introuvable : {args.pdf}")
    agent = creer_agent(args.pdf)
    config = {"configurable": {"thread_id": "terminal"}}
    print(f"Manuel : {args.pdf.name}. Appuyez sur Entrée sans question pour quitter.")
    while True:
        try:
            question = input("Vous > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        resultat = agent.invoke({"messages": [{"role": "user", "content": question}]}, config)
        print(resultat["messages"][-1].text)


if __name__ == "__main__":
    main()
