import json

import pytest

from recallgraph.embed import HashEmbedder
from recallgraph.ingest import build_sessions


class FakeLLM:
    """Stands in for recallgraph.llm.LLM: answers from a function of the messages, counts calls."""

    def __init__(self, respond, model="fake-model"):
        self.respond = respond
        self.model = model
        self.label = f"fake:{model}"
        self.calls = []

    def complete(self, messages, max_tokens=1024, json_mode=False, temperature=0.0):
        self.calls.append(messages)
        return self.respond(messages)


@pytest.fixture
def embedder():
    return HashEmbedder(None)


RAW_SESSIONS = [
    [
        {"role": "user", "content": "I live in Bengaluru and my best 10K is 58:40."},
        {"role": "assistant", "content": "Nice. Try intervals once a week and an easy long run."},
    ],
    [
        {"role": "user", "content": "We adopted a beagle puppy named Mango."},
        {"role": "assistant", "content": "Congratulations on Mango! Buy a crate and a harness."},
    ],
    [
        {"role": "user", "content": "We moved to Pune last week. New 10K best of 53:12 too."},
        {"role": "assistant", "content": "Pashan Lake is a good running loop in Pune."},
    ],
]
DATES = ["2024-01-14T07:30", "2024-06-09T10:05", "2025-01-10T08:15"]

FACTS = {
    "S01": [
        {
            "turn": "S01.1",
            "subject": "user",
            "relation": "lives_in",
            "object": "Bengaluru",
            "valid_from": "2024-01-14",
            "exclusive": True,
        },
        {
            "turn": "S01.1",
            "subject": "user",
            "relation": "personal_best_10k",
            "object": "58:40",
            "valid_from": "2024-01-14",
            "exclusive": True,
        },
    ],
    "S02": [
        {"turn": "S02.1", "subject": "user", "relation": "has_pet", "object": "Mango", "valid_from": "2024-06-09", "exclusive": False},
        {"turn": "S02.1", "subject": "Mango", "relation": "breed", "object": "beagle", "valid_from": "2024-06-09", "exclusive": True},
    ],
    "S03": [
        {"turn": "S03.1", "subject": "I", "relation": "lives_in", "object": "Pune", "valid_from": "2025-01-03", "exclusive": True},
        {
            "turn": "S03.1",
            "subject": "user",
            "relation": "10k_personal_best",
            "object": "53:12",
            "valid_from": "2025-01-10",
            "exclusive": True,
        },
    ],
}


def extraction_reply(messages):
    """Return the scripted facts for whichever sessions appear in the prompt."""
    prompt = messages[-1]["content"]
    facts = [f for label, fs in FACTS.items() if f"Session {label} " in prompt for f in fs]
    return json.dumps({"facts": facts})


@pytest.fixture
def sessions():
    return build_sessions(RAW_SESSIONS, DATES)[0]
