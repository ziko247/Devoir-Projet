"""Interroger un PDF indexé dans une conversation LangChain en terminal."""
import argparse
import hashlib
import logging
import re
from pathlib import Path

import httpx
import psycopg
from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    dynamic_prompt,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import GENERATEUR
from figures import OLLAMA
from indexer import ROOT
from question import GenerationError, repondre_document


@wrap_tool_call
def gerer_erreur_documentaire(request, handler):
    question = request.tool_call["args"].get("question")
    if not isinstance(question, str) or not question.strip() or len(question) > 1500:
        return ToolMessage(
            content="Reformulez la recherche en 1 à 1 500 caractères.",
            tool_call_id=request.tool_call["id"],
            status="error",
        )
    try:
        return handler(request)
    except (httpx.HTTPError, psycopg.Error, OSError, RuntimeError, GenerationError):
        logging.exception("Échec de la recherche documentaire")
        return ToolMessage(
            content="Recherche indisponible. Vérifiez PostgreSQL et Ollama, puis réessayez.",
            tool_call_id=request.tool_call["id"],
            status="error",
        )


def modele_ollama(nom):
    return ChatOllama(model=nom, base_url=OLLAMA.removesuffix("/api"),
                      temperature=0, reasoning=False, num_ctx=8192,
                      client_kwargs={"timeout": 180, "trust_env": False})


def creer_agent(pdf, modele=None, validation=False, modele_analyse=None):
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()

    @tool(return_direct=True)
    def rechercher_manuel(question: str) -> str:
        """Cherche dans le PDF indexé et renvoie la réponse avec ses sources."""
        return repondre_document(question, digest, pdf.name)

    if modele is None:
        modele = modele_ollama(GENERATEUR)

    @wrap_model_call
    def choisir_modele(request, handler):
        question = next(message.text for message in reversed(request.messages)
                        if isinstance(message, HumanMessage))
        # shortcut: détecte les comparaisons explicites, étendre si les autres formulations comptent.
        if re.search(r"\b(?:compar\w*|différences?|versus)\b", question, re.IGNORECASE):
            request = request.override(model=modele_analyse)
        return handler(request)

    @dynamic_prompt
    def consigne_documentaire(request):
        consigne = (
            f"Réponds en français au sujet du manuel {pdf.name}. "
            "Pour toute nouvelle question sur le manuel, "
            "appelle rechercher_manuel avec une question autonome et conserve les "
            "numéros de figure ou de tableau demandés. "
            "Si la référence est ambiguë, demande une précision."
        )
        questions = sum(isinstance(message, HumanMessage) for message in request.state["messages"])
        if questions > 1:
            return consigne + (
                "Si la relance demande seulement la page d'une réponse précédente, "
                "cite la source déjà présente dans la conversation."
            )
        return consigne + "Si la question renvoie à une réponse précédente, demande de préciser le sujet."

    middlewares = [consigne_documentaire, gerer_erreur_documentaire]
    if modele_analyse is not None:
        middlewares.append(choisir_modele)
    if validation:
        middlewares.append(HumanInTheLoopMiddleware(interrupt_on={
            "rechercher_manuel": {"allowed_decisions": ["approve", "reject"]},
        }))
    return create_agent(
        modele,
        tools=[rechercher_manuel],
        middleware=middlewares,
        checkpointer=InMemorySaver(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=ROOT / "data" / "nvidia-dgx-service.pdf")
    parser.add_argument("--validation", action="store_true", help="Confirmer chaque recherche documentaire.")
    parser.add_argument("--modele-analyse", help="Modèle Ollama local à utiliser pour les comparaisons.")
    args = parser.parse_args()
    if not args.pdf.is_file():
        parser.error(f"PDF introuvable : {args.pdf}")
    analyse = modele_ollama(args.modele_analyse) if args.modele_analyse else None
    agent = creer_agent(args.pdf, validation=args.validation, modele_analyse=analyse)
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
        while interruptions := resultat.get("__interrupt__"):
            demandes = interruptions[0].value["action_requests"]
            decisions = []
            for demande in demandes:
                try:
                    choix = input(f"Autoriser la recherche « {demande['args']['question']} » ? [o/N] ")
                except (EOFError, KeyboardInterrupt):
                    return
                decisions.append({"type": "approve" if choix.strip().lower() == "o" else "reject"})
            resultat = agent.invoke(Command(resume={"decisions": decisions}), config)
        print(resultat["messages"][-1].text)


if __name__ == "__main__":
    main()
