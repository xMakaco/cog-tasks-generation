from cogtasks.render.base import Prompt, Renderer, UnsupportedFact
from cogtasks.render.conversational import ConversationalRenderer, Perspective
from cogtasks.render.environmental import EnvironmentalRenderer

RENDERERS: dict[str, Renderer] = {
    "environmental": EnvironmentalRenderer(),
    "conversational": ConversationalRenderer(perspective=Perspective.OBSERVER),
    "conversational-participant": ConversationalRenderer(perspective=Perspective.PARTICIPANT),
}

__all__ = [
    "RENDERERS", "ConversationalRenderer", "Perspective", "Prompt", "Renderer", "EnvironmentalRenderer",
    "UnsupportedFact",
]
