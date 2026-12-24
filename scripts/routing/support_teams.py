"""Load and validate the 77-intent support-team and operational risk-tier map."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

VALID_RISK_TIERS = ("low", "medium", "high")


@dataclass(frozen=True)
class SupportTeamMap:
    """Validated mapping from BANKING77 intent name to support team and risk tier."""

    intent_to_team: dict[str, str]
    intent_to_risk: dict[str, str]
    team_descriptions: dict[str, str]
    risk_descriptions: dict[str, str]

    def team_for(self, intent: str) -> str:
        return self.intent_to_team[intent]

    def risk_for(self, intent: str) -> str:
        return self.intent_to_risk[intent]


def load_support_team_map(
    map_path: Path,
    *,
    expected_intents: set[str] | None = None,
) -> SupportTeamMap:
    """Load ``support_team_map.json`` and verify complete, valid coverage."""
    payload = json.loads(map_path.read_text(encoding="utf-8"))
    team_desc: dict[str, str] = dict(payload["teams"])
    risk_desc: dict[str, str] = dict(payload["risk_tiers"])
    raw_intents: dict[str, dict[str, str]] = payload["intents"]

    if set(risk_desc.keys()) != set(VALID_RISK_TIERS):
        raise ValueError(f"risk_tiers must match {VALID_RISK_TIERS}, got {set(risk_desc.keys())}")

    intent_to_team: dict[str, str] = {}
    intent_to_risk: dict[str, str] = {}
    for intent, entry in raw_intents.items():
        team = str(entry["team"])
        risk = str(entry["risk_tier"])
        if team not in team_desc:
            raise ValueError(f"Intent '{intent}' references unknown team '{team}'.")
        if risk not in VALID_RISK_TIERS:
            raise ValueError(f"Intent '{intent}' has invalid risk tier '{risk}'.")
        intent_to_team[str(intent)] = team
        intent_to_risk[str(intent)] = risk

    if expected_intents is not None:
        missing = expected_intents - set(intent_to_team.keys())
        extra = set(intent_to_team.keys()) - expected_intents
        if missing or extra:
            raise ValueError(
                f"Support-team map mismatch: missing={sorted(missing)}, extra={sorted(extra)}"
            )

    return SupportTeamMap(
        intent_to_team=intent_to_team,
        intent_to_risk=intent_to_risk,
        team_descriptions=team_desc,
        risk_descriptions=risk_desc,
    )
