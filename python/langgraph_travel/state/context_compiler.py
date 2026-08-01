from __future__ import annotations

from copy import deepcopy
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .contracts import TravelGraphState


class HotelConstraintContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    destination_city: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    nights: int | None = None
    people_count: int = 1
    budget_total: float | None = None
    currency: str = "CNY"


class HotelPreferenceContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hotel_preference: str | None = None
    hotel_requirement: dict[str, Any] = Field(default_factory=dict)


class HotelContext(BaseModel):
    """Read-only execution view compiled for the hotel business agent."""

    model_config = ConfigDict(extra="forbid")

    constraints: HotelConstraintContext
    preferences: HotelPreferenceContext = Field(
        default_factory=HotelPreferenceContext
    )
    preference_provenance: dict[str, Any] = Field(default_factory=dict)
    preference_snapshot_version: str | None = None
    task: dict[str, Any] = Field(default_factory=dict)
    phase: str

    def to_agent_input(self) -> dict[str, Any]:
        return self.model_dump(mode="python", exclude_none=True)


class FlightConstraintContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    departure_city: str | None = None
    destination_city: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    people_count: int = 1
    budget_total: float | None = None
    currency: str = "CNY"


class FlightPreferenceContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    flight_preference: str | None = None
    flight_requirement: dict[str, Any] = Field(default_factory=dict)


class FlightContext(BaseModel):
    """Read-only execution view compiled for the flight business agent."""

    model_config = ConfigDict(extra="forbid")

    constraints: FlightConstraintContext
    preferences: FlightPreferenceContext = Field(
        default_factory=FlightPreferenceContext
    )
    preference_provenance: dict[str, Any] = Field(default_factory=dict)
    preference_snapshot_version: str | None = None
    task: dict[str, Any] = Field(default_factory=dict)
    phase: str

    def to_agent_input(self) -> dict[str, Any]:
        return self.model_dump(mode="python", exclude_none=True)


class ItineraryConstraintContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    destination_city: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    days: int | None = None
    people_count: int = 1
    budget_total: float | None = None
    currency: str = "CNY"
    pace: str | None = None


class ItineraryPreferenceContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    interests: list[str] = Field(default_factory=list)
    itinerary_requirement: dict[str, Any] = Field(default_factory=dict)
    pace: str | None = None
    avoid: list[str] = Field(default_factory=list)
    compact_route: bool = False


class ItineraryFlightDependency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_candidate_id: str | None = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)


class ItineraryHotelDependency(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommended_area: str | None = None
    hotel_anchor: dict[str, Any] | None = None
    selected_hotel_id: str | None = None
    selected_hotel: dict[str, Any] | None = None
    candidates: list[dict[str, Any]] = Field(default_factory=list)


class ItineraryContext(BaseModel):
    """Read-only execution view compiled for itinerary draft/finalize/revision."""

    model_config = ConfigDict(extra="forbid")

    constraints: ItineraryConstraintContext
    preferences: ItineraryPreferenceContext = Field(
        default_factory=ItineraryPreferenceContext
    )
    flight_summary: ItineraryFlightDependency = Field(
        default_factory=ItineraryFlightDependency
    )
    hotel_summary: ItineraryHotelDependency = Field(
        default_factory=ItineraryHotelDependency
    )
    preference_provenance: dict[str, Any] = Field(default_factory=dict)
    preference_snapshot_version: str | None = None
    task: dict[str, Any] = Field(default_factory=dict)
    phase: str

    def to_agent_input(self) -> dict[str, Any]:
        return self.model_dump(mode="python", exclude_none=True)


class ContextCompiler:
    """Build domain-specific execution contexts without mutating graph state."""

    def for_hotel(
        self,
        state: TravelGraphState,
        *,
        phase: str,
        task: dict[str, Any] | None = None,
    ) -> HotelContext:
        requirements = state["requirements"]
        constraints = requirements["constraints"]
        effective = requirements["effective_preferences"]

        hotel_constraints = {
            key: deepcopy(constraints[key])
            for key in HotelConstraintContext.model_fields
            if key in constraints and constraints[key] is not None
        }
        hotel_preferences = {
            key: deepcopy(effective[key])
            for key in HotelPreferenceContext.model_fields
            if key in effective
        }
        provenance = {
            key: deepcopy(value)
            for key, value in requirements["preference_provenance"].items()
            if _is_hotel_preference_path(key)
        }
        return HotelContext(
            constraints=HotelConstraintContext.model_validate(hotel_constraints),
            preferences=HotelPreferenceContext.model_validate(hotel_preferences),
            preference_provenance=provenance,
            preference_snapshot_version=requirements.get(
                "preference_snapshot_version"
            ),
            task=deepcopy(task or {}),
            phase=phase,
        )

    def for_flight(
        self,
        state: TravelGraphState,
        *,
        phase: str,
        task: dict[str, Any] | None = None,
    ) -> FlightContext:
        requirements = state["requirements"]
        constraints = requirements["constraints"]
        effective = requirements["effective_preferences"]

        flight_constraints = {
            key: deepcopy(constraints[key])
            for key in FlightConstraintContext.model_fields
            if key in constraints and constraints[key] is not None
        }
        flight_preferences = {
            key: deepcopy(effective[key])
            for key in FlightPreferenceContext.model_fields
            if key in effective
        }
        provenance = {
            key: deepcopy(value)
            for key, value in requirements["preference_provenance"].items()
            if _is_flight_preference_path(key)
        }
        return FlightContext(
            constraints=FlightConstraintContext.model_validate(flight_constraints),
            preferences=FlightPreferenceContext.model_validate(flight_preferences),
            preference_provenance=provenance,
            preference_snapshot_version=requirements.get(
                "preference_snapshot_version"
            ),
            task=deepcopy(task or {}),
            phase=phase,
        )

    def for_itinerary(
        self,
        state: TravelGraphState,
        *,
        phase: str,
        task: dict[str, Any] | None = None,
    ) -> ItineraryContext:
        requirements = state["requirements"]
        constraints = requirements["constraints"]
        effective = requirements["effective_preferences"]

        itinerary_constraints = {
            key: deepcopy(constraints[key])
            for key in ItineraryConstraintContext.model_fields
            if key in constraints and constraints[key] is not None
        }
        itinerary_preferences = {
            key: deepcopy(effective[key])
            for key in ItineraryPreferenceContext.model_fields
            if key in effective and effective[key] is not None
        }
        provenance = {
            key: deepcopy(value)
            for key, value in requirements["preference_provenance"].items()
            if _is_itinerary_preference_path(key)
        }
        return ItineraryContext(
            constraints=ItineraryConstraintContext.model_validate(
                itinerary_constraints
            ),
            preferences=ItineraryPreferenceContext.model_validate(
                itinerary_preferences
            ),
            flight_summary=ItineraryFlightDependency.model_validate(
                _flight_dependency(state["flight"]["data"])
            ),
            hotel_summary=ItineraryHotelDependency.model_validate(
                _hotel_dependency(state["hotel"]["data"])
            ),
            preference_provenance=provenance,
            preference_snapshot_version=requirements.get(
                "preference_snapshot_version"
            ),
            task=deepcopy(task or {}),
            phase=phase,
        )


def _is_hotel_preference_path(key: str) -> bool:
    return key.startswith("hotel.") or key.startswith("hotel_requirement") or key == "hotel_preference"


def _is_flight_preference_path(key: str) -> bool:
    return key.startswith("flight.") or key.startswith("flight_requirement") or key == "flight_preference"


def _is_itinerary_preference_path(key: str) -> bool:
    return (
        key.startswith("itinerary.")
        or key.startswith("itinerary_requirement")
        or key in {"interests", "pace", "avoid", "compact_route"}
    )


def _flight_dependency(data: dict[str, Any]) -> dict[str, Any]:
    selected = _selected_candidate(
        data.get("candidates"),
        data.get("selected_candidate_id"),
        "candidate_id",
    )
    return {
        "selected_candidate_id": data.get("selected_candidate_id"),
        "candidates": [deepcopy(selected)] if selected else [],
    }


def _hotel_dependency(data: dict[str, Any]) -> dict[str, Any]:
    selected = _selected_candidate(
        data.get("candidates"),
        data.get("selected_hotel_id"),
        "hotel_id",
    )
    return {
        "recommended_area": deepcopy(data.get("recommended_area")),
        "hotel_anchor": deepcopy(data.get("hotel_anchor")),
        "selected_hotel_id": data.get("selected_hotel_id"),
        "selected_hotel": deepcopy(data.get("selected_hotel")),
        "candidates": [deepcopy(selected)] if selected else [],
    }


def _selected_candidate(
    candidates: Any,
    selected_id: Any,
    id_key: str,
) -> dict[str, Any] | None:
    values = [item for item in candidates or [] if isinstance(item, dict)]
    selected = next(
        (item for item in values if item.get(id_key) == selected_id),
        values[0] if values else None,
    )
    return selected
