"""An independent, plain-text-only batch judge. No SDK, adapters or registry."""

import httpx

from yawn_inference import Answer, Decision, InferenceError, Probability, Question
from yawn_inference.decisions import Evidence


async def vote(
    http: httpx.AsyncClient,
    model: str,
    evidence: Evidence,
    questions: tuple[Question, ...],
) -> Decision:
    if not isinstance(evidence, str) or any(q.images for q in questions):
        raise InferenceError("unsupported_evidence")
    checks = [
        [
            q.name,
            q.instructions,
            "pick" if q.choices else "rate" if q.levels else "test",
            q.choices or q.levels,
        ]
        for q in questions
    ]
    response = await http.post(
        "/ballot", json={"engine": model, "quote": evidence, "checks": checks}
    )
    response.raise_for_status()
    data = response.json()
    answers = []
    for name, kind, value, certainty, weights in data["votes"]:
        if kind == "skip":
            answers.append(Answer(name, "refusal"))
        elif kind == "test":
            answers.append(Answer(name, "predicate", value))
        else:
            probs = tuple(Probability(*item) for item in weights)
            answers.append(
                Answer(
                    name,
                    "choice" if kind == "pick" else "score",
                    value,
                    certainty,
                    probs,
                )
            )
    return Decision(tuple(answers), {"ballot_units": data["units"]})
