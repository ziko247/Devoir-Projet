"""Démonstration du routage SAV avec LangGraph."""
import argparse
import re
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from indexer import ROOT
from question import repondre


class EtatSAV(TypedDict):
    question: str
    categorie: NotRequired[Literal["documentation", "garantie"]]
    reponse: NotRequired[str]


def orchestrateur(etat: EtatSAV):
    if "reponse" in etat:
        return {}
    # shortcut: routage par mots-clés pour la démonstration, à revoir pour les demandes ambiguës.
    garantie = re.search(r"\b(?:garantie|numéro de série)\b", etat["question"], re.IGNORECASE)
    return {"categorie": "garantie" if garantie else "documentation"}


def prochaine_etape(etat: EtatSAV):
    return "fin" if "reponse" in etat else etat["categorie"]


def agent_garantie(etat: EtatSAV):
    return {"reponse": "Demande orientée vers la garantie. Le registre sera relié lors de la synthèse SAV."}


def creer_graphe(pdf: Path):
    def agent_documentaire(etat: EtatSAV):
        return {"reponse": repondre(etat["question"], pdf)}

    graphe = StateGraph(EtatSAV)
    graphe.add_node("orchestrateur", orchestrateur)
    graphe.add_node("agent_documentaire", agent_documentaire)
    graphe.add_node("agent_garantie", agent_garantie)
    graphe.add_edge(START, "orchestrateur")
    graphe.add_conditional_edges("orchestrateur", prochaine_etape, {
        "documentation": "agent_documentaire",
        "garantie": "agent_garantie",
        "fin": END,
    })
    graphe.add_edge("agent_documentaire", "orchestrateur")
    graphe.add_edge("agent_garantie", "orchestrateur")
    return graphe.compile()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--pdf", type=Path, default=ROOT / "data" / "nvidia-dgx-service.pdf")
    args = parser.parse_args()
    if not args.question.strip():
        parser.error("Saisissez une question.")

    graphe = creer_graphe(args.pdf)
    for etape in graphe.stream({"question": args.question}, stream_mode="updates"):
        for noeud, mise_a_jour in etape.items():
            print(noeud)
            if mise_a_jour:
                for valeur in mise_a_jour.values():
                    print(valeur)


if __name__ == "__main__":
    main()
