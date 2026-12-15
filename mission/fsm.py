"""16-state Mission FSM for CleanBot S1 (15 primary states + completed_with_error).

Enforces strict ALLOWED_TRANSITIONS per docs/contracts/API_DB_AND_FSM_CONTRACT.md.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any


class MissionState(str, Enum):
    CREATED = "created"
    AWAITING_MANUAL_START = "awaiting_manual_start"
    PREPARING = "preparing"
    RUNNING = "running"
    SPOT_CLEANING = "spot_cleaning"
    SENSOR_DEICING = "sensor_deicing"
    PAUSED = "paused"
    WAITING_FOR_CLEAR_PATH = "waiting_for_clear_path"
    RETURNING_TO_STATION = "returning_to_station"
    SERVICING = "servicing"
    RESUMING_UNFINISHED = "resuming_unfinished"
    INTERVENTION_REQUIRED = "intervention_required"
    CANCELLED = "cancelled"
    COMPLETED_SUCCESS = "completed_success"
    COMPLETED_WITH_WARNINGS = "completed_with_warnings"
    COMPLETED_WITH_ERROR = "completed_with_error"


TERMINAL_STATES: frozenset[MissionState] = frozenset({
    MissionState.CANCELLED,
    MissionState.COMPLETED_SUCCESS,
    MissionState.COMPLETED_WITH_WARNINGS,
    MissionState.COMPLETED_WITH_ERROR,
})

ACTIVE_STATES: frozenset[MissionState] = frozenset(
    s for s in MissionState if s not in TERMINAL_STATES
)

STATE_LABELS_RU: dict[str, str] = {
    MissionState.CREATED.value: "Создана",
    MissionState.AWAITING_MANUAL_START.value: "Ожидает запуска",
    MissionState.PREPARING.value: "Подготовка и проверка 3 модулей",
    MissionState.RUNNING.value: "Выполняется уборка",
    MissionState.SPOT_CLEANING.value: "Усиленный проход (турбо-шнек / турбо-пылесос)",
    MissionState.SENSOR_DEICING.value: "Обогрев и очистка датчиков от мокрого снега",
    MissionState.PAUSED.value: "Приостановлена",
    MissionState.WAITING_FOR_CLEAR_PATH.value: "Ожидает освобождения пути (пешеход)",
    MissionState.RETURNING_TO_STATION.value: "Возвращается на станцию",
    MissionState.SERVICING.value: "Обслуживание на станции",
    MissionState.RESUMING_UNFINISHED.value: "Возвращается к неубранному участку",
    MissionState.INTERVENTION_REQUIRED.value: "Требуется вмешательство диспетчера",
    MissionState.CANCELLED.value: "Отменена",
    MissionState.COMPLETED_SUCCESS.value: "Уборка завершена успешно",
    MissionState.COMPLETED_WITH_WARNINGS.value: "Завершена с замечаниями",
    MissionState.COMPLETED_WITH_ERROR.value: "Завершена с ошибкой",
}

ALLOWED_TRANSITIONS: dict[MissionState, frozenset[MissionState]] = {
    MissionState.CREATED: frozenset({
        MissionState.AWAITING_MANUAL_START,
        MissionState.PREPARING,
        MissionState.CANCELLED,
    }),
    MissionState.AWAITING_MANUAL_START: frozenset({
        MissionState.PREPARING,
        MissionState.CANCELLED,
    }),
    MissionState.PREPARING: frozenset({
        MissionState.RUNNING,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.RUNNING: frozenset({
        MissionState.SPOT_CLEANING,
        MissionState.SENSOR_DEICING,
        MissionState.PAUSED,
        MissionState.WAITING_FOR_CLEAR_PATH,
        MissionState.RETURNING_TO_STATION,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_SUCCESS,
        MissionState.COMPLETED_WITH_WARNINGS,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.SPOT_CLEANING: frozenset({
        MissionState.RUNNING,
        MissionState.SENSOR_DEICING,
        MissionState.PAUSED,
        MissionState.WAITING_FOR_CLEAR_PATH,
        MissionState.RETURNING_TO_STATION,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.SENSOR_DEICING: frozenset({
        MissionState.RUNNING,
        MissionState.RETURNING_TO_STATION,
        MissionState.PAUSED,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.PAUSED: frozenset({
        MissionState.RUNNING,
        MissionState.RESUMING_UNFINISHED,
        MissionState.RETURNING_TO_STATION,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
    }),
    MissionState.WAITING_FOR_CLEAR_PATH: frozenset({
        MissionState.RUNNING,
        MissionState.PAUSED,
        MissionState.RETURNING_TO_STATION,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
    }),
    MissionState.RETURNING_TO_STATION: frozenset({
        MissionState.SERVICING,
        MissionState.PAUSED,
        MissionState.WAITING_FOR_CLEAR_PATH,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_SUCCESS,
        MissionState.COMPLETED_WITH_WARNINGS,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.SERVICING: frozenset({
        MissionState.RESUMING_UNFINISHED,
        MissionState.RUNNING,
        MissionState.COMPLETED_SUCCESS,
        MissionState.COMPLETED_WITH_WARNINGS,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.RESUMING_UNFINISHED: frozenset({
        MissionState.RUNNING,
        MissionState.PAUSED,
        MissionState.WAITING_FOR_CLEAR_PATH,
        MissionState.SENSOR_DEICING,
        MissionState.RETURNING_TO_STATION,
        MissionState.INTERVENTION_REQUIRED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.INTERVENTION_REQUIRED: frozenset({
        MissionState.RUNNING,
        MissionState.RESUMING_UNFINISHED,
        MissionState.RETURNING_TO_STATION,
        MissionState.PAUSED,
        MissionState.CANCELLED,
        MissionState.COMPLETED_WITH_ERROR,
    }),
    MissionState.CANCELLED: frozenset(),
    MissionState.COMPLETED_SUCCESS: frozenset(),
    MissionState.COMPLETED_WITH_WARNINGS: frozenset(),
    MissionState.COMPLETED_WITH_ERROR: frozenset(),
}


class InvalidTransitionError(ValueError):
    """Raised when attempting an illegal mission FSM transition."""


def get_state_label_ru(state: MissionState | str) -> str:
    key = state.value if isinstance(state, MissionState) else str(state)
    return STATE_LABELS_RU.get(key, key)


def is_terminal_state(state: MissionState | str) -> bool:
    st = state if isinstance(state, MissionState) else MissionState(str(state))
    return st in TERMINAL_STATES


class MissionFSM:
    """Stateful validator tracking CleanBot S1 mission lifecycle and transition history."""

    def __init__(self, initial: MissionState | str = MissionState.CREATED) -> None:
        self._state = initial if isinstance(initial, MissionState) else MissionState(str(initial))
        self.history: list[dict[str, Any]] = [
            {
                "from": None,
                "to": self._state.value,
                "reason": "initialized",
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
            }
        ]

    @property
    def state(self) -> MissionState:
        return self._state

    @property
    def state_value(self) -> str:
        return self._state.value

    @property
    def state_ru(self) -> str:
        return get_state_label_ru(self._state)

    @property
    def is_terminal(self) -> bool:
        return self._state in TERMINAL_STATES

    def can_transition(self, target: MissionState | str) -> bool:
        tgt = target if isinstance(target, MissionState) else MissionState(str(target))
        if tgt == self._state:
            return True
        return tgt in ALLOWED_TRANSITIONS.get(self._state, frozenset())

    def transition(self, target: MissionState | str, reason: str = "") -> MissionState:
        tgt = target if isinstance(target, MissionState) else MissionState(str(target))
        if tgt == self._state:
            return self._state
        allowed = ALLOWED_TRANSITIONS.get(self._state, frozenset())
        if tgt not in allowed:
            raise InvalidTransitionError(
                f"Illegal FSM transition: {self._state.value!r} -> {tgt.value!r} "
                f"(allowed: {sorted(s.value for s in allowed)})"
            )
        prev = self._state
        self._state = tgt
        self.history.append({
            "from": prev.value,
            "to": tgt.value,
            "reason": reason,
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        })
        return self._state
