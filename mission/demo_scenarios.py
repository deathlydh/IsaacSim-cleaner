"""9 1-Click Demo Scenarios for CleanBot S1 (Contract 3 + Stage 5 crowd & deep-snow scenarios)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DemoScenarioSpec:
    scenario_id: str
    title_ru: str
    description_ru: str
    site_id: str | None  # None = runs on currently active site (or street_plaza if unspecified)
    attachment_type: str | None
    cleaning_mode: str
    lighting: str = "day"
    category: str = "winter"
    recommended_zones: tuple[str, ...] = ()
    faults: dict[str, dict[str, Any]] = field(default_factory=dict)
    fast_cell_budget: int = 10

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.scenario_id,
            "scenario_id": self.scenario_id,
            "title_ru": self.title_ru,
            "description_ru": self.description_ru,
            "site_id": self.site_id,
            "attachment_type": self.attachment_type,
            "cleaning_mode": self.cleaning_mode,
            "lighting": self.lighting,
            "category": self.category,
            "recommended_zones": list(self.recommended_zones),
        }


DEMO_SCENARIOS: tuple[DemoScenarioSpec, ...] = (
    DemoScenarioSpec(
        scenario_id="winter_snow_clear",
        title_ru="Штатная снегоуборка (Отвал + Шнек)",
        description_ru=(
            "100% плотная змейка входной группы E1 (шаг полосы 0.74 м, ~15 полос) с динамическим углом "
            "желоба выброса на неубранную сторону/обочину, расчисткой снега до брусчатки и возвратом на базу."
        ),
        site_id="street_plaza",
        attachment_type="snow_plow_auger",
        cleaning_mode="snow_blower",
        lighting="day",
        category="winter",
        recommended_zones=("E1",),
        faults={},
        fast_cell_budget=14,
    ),
    DemoScenarioSpec(
        scenario_id="wet_snow_sensor_fouling",
        title_ru="Налипание мокрого снега на датчики",
        description_ru=(
            "Робот заходит в тяжёлый мокрый снег -> CV фиксирует залепление оптики (>=45%) -> "
            "включается режим обогрева sensor_deicing (или возврат на тёплую станцию) -> продолжение уборки."
        ),
        site_id="street_plaza",
        attachment_type="snow_plow_auger",
        cleaning_mode="turbo",
        lighting="day",
        category="winter",
        recommended_zones=("E1", "G1"),
        faults={"wet_snow_fouling": {"trigger_step": 2, "occlusion_pct": 64.0, "heater_blocked": False}},
        fast_cell_budget=10,
    ),
    DemoScenarioSpec(
        scenario_id="low_battery_return",
        title_ru="Низкий заряд (<=20%) -> Станция -> Доуборка",
        description_ru=(
            "Ускоренный разряд батареи на холоде -> автоматический возврат на станцию при <=20% -> "
            "зарядка до 85% -> точное возобновление (resuming_unfinished) с первой неубранной клетки."
        ),
        site_id=None,
        attachment_type=None,
        cleaning_mode="snow_blower",
        lighting="day",
        category="autonomy",
        recommended_zones=(),
        faults={"low_battery": {"trigger_step": 3, "battery_pct": 18.5}},
        fast_cell_budget=10,
    ),
    DemoScenarioSpec(
        scenario_id="pedestrian_crossing",
        title_ru="Пешеход на маршруте",
        description_ru=(
            "Пешеход выходит перед роботом (<1.2 м) -> мгновенный безопасный стоп и остановка шнека/щёток "
            "по аппаратному interlock -> ожидание 8 с -> безопасный A* объезд."
        ),
        site_id=None,
        attachment_type=None,
        cleaning_mode="snow_plow",
        lighting="day",
        category="safety",
        recommended_zones=(),
        faults={"pedestrian_crossing": {"trigger_step": 2, "distance_m": 0.85, "persistent": True, "hold_s": 10.0}},
        fast_cell_budget=10,
    ),
    DemoScenarioSpec(
        scenario_id="hidden_obstacle_and_ice",
        title_ru="Конус в снегу + Наледь",
        description_ru=(
            "CV распознаёт скрытый дорожный конус в снегу (avoid_contact=true) и участок гололёда (ice_patch) -> "
            "объезд препятствия, отметка наледи на карте для реагентов и сохранение фотоинцидентов."
        ),
        site_id="street_plaza",
        attachment_type="snow_plow_auger",
        cleaning_mode="snow_blower",
        lighting="day",
        category="cv",
        recommended_zones=("S1", "G1"),
        faults={"hidden_obstacle_and_ice": {"trigger_step": 2}},
        fast_cell_budget=10,
    ),
    DemoScenarioSpec(
        scenario_id="campus_vacuum_swap",
        title_ru="Смена модуля -> Пылесос в кампусе + Бункер 95%",
        description_ru=(
            "Переключение на локацию campus_hall со сменным модулем пылесоса: объезд лужи талой воды "
            "(wet_hazard), сбор сухого мусора, заполнение бункера до 95% -> автосброс на базе -> доуборка."
        ),
        site_id="campus_hall",
        attachment_type="indoor_vacuum",
        cleaning_mode="vacuum_turbo",
        lighting="day",
        category="indoor",
        recommended_zones=("V1", "A1"),
        faults={"hopper_full": {"trigger_step": 3, "hopper_fill_pct": 96.0}},
        fast_cell_budget=10,
    ),
    DemoScenarioSpec(
        scenario_id="night_snow_and_estop",
        title_ru="Ночная уборка (фонари) + E-STOP + Teleop",
        description_ru=(
            "Переключение освещения (day -> dusk -> night), проверка срабатывания E-STOP "
            "(мгновенная остановка базы и шнека по interlock), снятие блокировки и ручное управление Teleop."
        ),
        site_id="street_plaza",
        attachment_type="snow_plow_auger",
        cleaning_mode="snow_blower",
        lighting="night",
        category="safety",
        recommended_zones=("E1",),
        faults={"night_lighting": {"trigger_step": 0}, "estop": {"trigger_step": 2, "auto_recover_demo": True}},
        fast_cell_budget=8,
    ),
    DemoScenarioSpec(
        scenario_id="crowd_campus_break",
        title_ru="Толпа студентов на перемене (4–5 чел.)",
        description_ru=(
            "В зоне E1 появляется 4–5 пешеходов: при 2.5–4.0 м робот замедляется до 0.45 м/с и автоматически "
            "отворачивает жёлоб выброса от людей, при <1.4 м останавливается с отключением шнека и частиц, "
            "при блокировке >6 с откладывает зону (zone_deferred), убирает свободную S1 и возвращается в E1."
        ),
        site_id="street_plaza",
        attachment_type="snow_plow_auger",
        cleaning_mode="snow_blower",
        lighting="day",
        category="safety",
        recommended_zones=("E1", "S1"),
        faults={
            "crowd_campus_break": {
                "trigger_step": 1,
                "count": 4,
                "zone_id": "E1",
                "speed_mps": 0.9,
                "hold_s": 2.0,
                "loop": True,
            }
        },
        fast_cell_budget=14,
    ),
    DemoScenarioSpec(
        scenario_id="deep_snow_drift",
        title_ru="Глубокий сугроб (0.5 м) и снежный завал (> 0.85 м)",
        description_ru=(
            "Трёхуровневый алгоритм уборки глубокого снега: сугроб 0.50 м проходится в режиме "
            "«Надкусывание и откат» (0.25 м/с, turbo, +0.45/-0.35 м, разгрузка шнека при >85%); "
            "стена снега 0.95 м НЕ таранится — строится A* объезд, убирается доступный снег вокруг, "
            "фиксируется фотоинцидент."
        ),
        site_id="street_plaza",
        attachment_type="snow_plow_auger",
        cleaning_mode="snow_blower",
        lighting="day",
        category="winter",
        recommended_zones=("E1",),
        faults={
            "deep_snow_drift": {
                "trigger_step": 1,
                "drift_depth_m": 0.50,
                "wall_depth_m": 0.95,
            }
        },
        fast_cell_budget=14,
    ),
)

SCENARIO_BY_ID: dict[str, DemoScenarioSpec] = {s.scenario_id: s for s in DEMO_SCENARIOS}


def list_demo_scenarios() -> list[dict[str, Any]]:
    return [s.to_dict() for s in DEMO_SCENARIOS]


def get_demo_scenario(scenario_id: str) -> DemoScenarioSpec:
    spec = SCENARIO_BY_ID.get(scenario_id)
    if spec is None:
        raise ValueError(f"Unknown demo scenario_id: {scenario_id!r}. Valid: {sorted(SCENARIO_BY_ID)}")
    return spec
