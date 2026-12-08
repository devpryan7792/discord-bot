"""Validated Pydantic models and loader for Pac-Man ghost persona rules."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

GhostRole = Literal["herald", "blinky", "pinky", "inky", "clyde"]


class RateLimitRules(BaseModel):
    """Hard caps and human-like pacing controls for the lounge."""

    daily_message_cap: int = Field(default=32, ge=1, le=200)
    per_run_max_messages: int = Field(default=6, ge=1, le=20)
    per_run_max_reactions: int = Field(default=3, ge=0, le=20)
    max_bursts_per_day: int = Field(default=5, ge=1, le=24)
    min_hours_between_bursts: float = Field(default=2.8, ge=0.0, le=24.0)
    pacing_min_seconds: float = Field(default=8.0, ge=0.0)
    pacing_max_seconds: float = Field(default=20.0, ge=0.0)
    scatter_tech_streak: int = Field(default=3, ge=1, le=20)

    @model_validator(mode="after")
    def _check_pacing_range(self) -> "RateLimitRules":
        if self.pacing_max_seconds < self.pacing_min_seconds:
            raise ValueError("pacing_max_seconds must be >= pacing_min_seconds")
        return self


class RelationshipRule(BaseModel):
    """How one persona reacts toward a specific target bot."""

    tone: str
    instruction: str
    reaction_emoji: str | None = None
    reaction_probability: float = Field(default=0.0, ge=0.0, le=1.0)


class PersonaRule(BaseModel):
    """Behavior and targeting configuration for one Discord bot persona."""

    display_name: str
    ghost_role: GhostRole
    active_hours: tuple[int, int] | None = None
    max_messages_per_run: int = Field(default=2, ge=1, le=10)
    cooldown_turns: int = Field(default=1, ge=0, le=20)
    waits_for: str | None = None
    always_responds_to: list[str] = Field(default_factory=list)
    flanks_pair: list[str] = Field(default_factory=list)
    scatter_threshold: int | None = Field(default=None, ge=1)
    is_tech_bias: bool = True
    starter_weight: float = Field(default=0.2, ge=0.0)
    style_hint: str
    attitude_toward: dict[str, RelationshipRule] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_active_hours(self) -> "PersonaRule":
        if self.active_hours is not None:
            start, end = self.active_hours
            if not (0 <= start <= 23 and 0 <= end <= 23):
                raise ValueError("active_hours values must be integers between 0 and 23")
        return self


class LoungeRulesConfig(BaseModel):
    """Top-level configuration parsed from config/personas.yaml."""

    timezone: str = "Asia/Kolkata"
    rate_limits: RateLimitRules = Field(default_factory=RateLimitRules)
    personas: dict[str, PersonaRule]

    @model_validator(mode="after")
    def _validate_references(self) -> "LoungeRulesConfig":
        known = set(self.personas)
        for name, persona in self.personas.items():
            if persona.waits_for and persona.waits_for not in known:
                raise ValueError(f"Persona '{name}' waits_for unknown bot '{persona.waits_for}'")
            for target in persona.always_responds_to:
                if target not in known:
                    raise ValueError(f"Persona '{name}' always_responds_to unknown bot '{target}'")
            for target in persona.flanks_pair:
                if target not in known:
                    raise ValueError(f"Persona '{name}' flanks_pair references unknown bot '{target}'")
            for target in persona.attitude_toward:
                if target not in known:
                    raise ValueError(f"Persona '{name}' attitude_toward references unknown bot '{target}'")
        return self


def load_personas_config(path: str | Path = "config/personas.yaml") -> LoungeRulesConfig:
    """Load and validate persona/relationship rules from YAML."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return LoungeRulesConfig.model_validate(raw)
