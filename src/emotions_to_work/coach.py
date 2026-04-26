from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class CoachTip:
    title: str
    message: str


class Coach:
    def tip_for(self, state: str) -> CoachTip:
        if state == "cansado":
            return CoachTip("Pausa curta", "Feche os olhos por 20 segundos e faca 2 minutos de pausa.")
        if state == "frustrado":
            return CoachTip("Destrave", "Quebre a tarefa no menor proximo passo executavel.")
        if state == "sobrecarregado":
            return CoachTip("Priorize", "Escolha 1 objetivo de 15 minutos e silencie distrações.")
        if state == "focado":
            return CoachTip("Bom ritmo", "Mantenha o bloco atual. Revise em 25 minutos.")
        return CoachTip("Estado neutro", "Ajuste postura e defina o proximo checkpoint.")
