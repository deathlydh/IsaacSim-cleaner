import type {
  AdapterMode,
  AttachmentType,
  CameraRole,
  CleaningMode,
  DeepSnowMode,
  DemoScenario,
  IncidentKind,
  LightingPreset,
  MapData,
  MissionState,
  NavEngine,
  OperatorStatus,
  ServiceName,
  ServicesStatusResponse,
  SiteId,
} from '../types/api';

export const CAMERA_ROLE_ORDER: CameraRole[] = ['front', 'left', 'right', 'floor'];

export const CAMERA_ROLE_META: Record<CameraRole, { short: string; ru: string }> = {
  front: { short: 'Фронт', ru: 'Фронтальная' },
  left: { short: 'Левая', ru: 'Левая бортовая' },
  right: { short: 'Правая', ru: 'Правая бортовая' },
  floor: { short: 'Пол', ru: 'Напольная / Ковш' },
};

export const SERVICE_ORDER: ServiceName[] = ['isaac_sim', 'wsl_nav2', 'rviz2'];

export const INITIAL_SERVICES_STATUS: ServicesStatusResponse = {
  ok: true,
  services: {
    isaac_sim: {
      name: 'isaac_sim',
      label: 'NVIDIA Isaac Sim 6.1',
      state: 'stopped',
      running: false,
      healthy: false,
      pid: null,
      managed_by_orchestrator: false,
      ports: [8227, 8765],
      message: 'Остановлен',
      started_at: null,
      logs: [],
    },
    wsl_nav2: {
      name: 'wsl_nav2',
      label: 'WSL2 ROS 2 Nav2',
      state: 'stopped',
      running: false,
      healthy: false,
      pid: null,
      managed_by_orchestrator: false,
      ports: [19610, 19611],
      message: 'Остановлен',
      started_at: null,
      logs: [],
    },
    rviz2: {
      name: 'rviz2',
      label: 'RViz2 (Domain 47)',
      state: 'stopped',
      running: false,
      healthy: false,
      pid: null,
      managed_by_orchestrator: false,
      ports: [],
      message: 'Остановлен',
      started_at: null,
      logs: [],
    },
  },
  logs: [],
  auto_attach: {
    isaac_active: false,
    nav2_active: false,
  },
};

export const NAV_ENGINE_META: Record<
  NavEngine,
  { ru: string; short: string; desc: string }
> = {
  python_a_star: {
    ru: 'Python A* (встроенный)',
    short: 'Python A*',
    desc: 'Встроенный планировщик змейки + A* объезд препятствий на сетке без внешних зависимостей.',
  },
  ros2_nav2: {
    ru: 'ROS 2 Nav2 (WSL2)',
    short: 'ROS 2 Nav2 (WSL2)',
    desc: 'Внешний стек ROS 2 Nav2 (WSL2 UDP-мост) с автоматическим резервом на Python A*.',
  },
};

export const DEEP_SNOW_MODE_META: Record<
  DeepSnowMode,
  { ru: string; short: string; badgeClass: string }
> = {
  normal: {
    ru: 'Штатный снег (normal)',
    short: 'Норма',
    badgeClass: 'bg-slate-800/80 border-slate-700 text-slate-300',
  },
  deep_snow_bite: {
    ru: 'Надкусывание 0.3-0.65м',
    short: 'Надкусывание 0.3-0.65м',
    badgeClass: 'bg-amber-500/20 border-amber-400/50 text-amber-200',
  },
  deep_snow_wall: {
    ru: 'Снежный завал >0.8м',
    short: 'Снежный завал >0.8м',
    badgeClass: 'bg-red-500/25 border-red-400/60 text-red-200 animate-pulse',
  },
};

export const ADAPTER_MODE_META: Record<
  AdapterMode,
  { ru: string; short: string; desc: string }
> = {
  mock: {
    ru: 'Автономный Mock-стенд',
    short: 'Mock',
    desc: 'Автономная симуляция без GPU: полная физика ресурсов, CV, 9 демо-сценариев.',
  },
  isaac: {
    ru: 'NVIDIA Isaac Sim 6.1 (3D)',
    short: 'Isaac Sim 3D',
    desc: 'Живое подключение к 3D-сцене OpenUSD (:8227) и HD-камерам (:8765).',
  },
  real_cleanbot: {
    ru: 'Физический CleanBot S1 (ROS 2)',
    short: 'Real',
    desc: 'Sim-to-Real мост ROS 2 / CAN (/base/cmd_vel, /perception/scan, /attachment/*).',
  },
};

export const LIGHTING_META: Record<LightingPreset, { ru: string; short: string }> = {
  day: { ru: 'День', short: 'День' },
  dusk: { ru: 'Сумерки', short: 'Сумерки' },
  night: { ru: 'Ночь', short: 'Ночь' },
};

export const CLEANING_MODE_META: Record<
  CleaningMode,
  { ru: string; short: string; attachment: AttachmentType | 'any'; desc: string }
> = {
  idle: {
    ru: 'Выкл (транзит)',
    short: 'Выкл',
    attachment: 'any',
    desc: 'Рабочие органы отключены (переезд по маршруту или ожидание).',
  },
  snow_plow: {
    ru: 'Отвал-лопата',
    short: 'Отвал',
    attachment: 'snow_plow_auger',
    desc: 'Сдвигание свежего снега 0.45 м/с, шнек в резерве.',
  },
  snow_blower: {
    ru: 'Шнекоротор',
    short: 'Шнекоротор',
    attachment: 'snow_plow_auger',
    desc: 'Штатная уборка шнеком (180 об/мин) с выбросом через поворотный желоб.',
  },
  turbo: {
    ru: 'Турбо-шнек',
    short: 'Турбо',
    attachment: 'snow_plow_auger',
    desc: 'Усиленный проход (260 об/мин) для тяжёлого мокрого снега и перемётов.',
  },
  vacuum_eco: {
    ru: 'Эко-пылесос',
    short: 'Эко-пылесос',
    attachment: 'indoor_vacuum',
    desc: 'Тихая уборка кампуса (щётки 95 об/мин, экономия заряда).',
  },
  vacuum_turbo: {
    ru: 'Турбо-пылесос',
    short: 'Турбо-пылесос',
    attachment: 'indoor_vacuum',
    desc: 'Максимальное всасывание и щётки 145 об/мин для входной зоны.',
  },
};

export const WINTER_MODES: CleaningMode[] = ['idle', 'snow_plow', 'snow_blower', 'turbo'];
export const CAMPUS_MODES: CleaningMode[] = ['idle', 'vacuum_eco', 'vacuum_turbo'];

export const MISSION_STATE_META: Record<
  MissionState,
  { ru: string; tone: 'neutral' | 'cyan' | 'emerald' | 'amber' | 'red' | 'violet' }
> = {
  idle: { ru: 'Дежурный режим', tone: 'neutral' },
  created: { ru: 'Создана', tone: 'neutral' },
  awaiting_manual_start: { ru: 'Ожидает запуска', tone: 'cyan' },
  preparing: { ru: 'Проверка 3 модулей', tone: 'cyan' },
  running: { ru: 'Выполняется уборка', tone: 'emerald' },
  spot_cleaning: { ru: 'Усиленный проход (Турбо)', tone: 'violet' },
  sensor_deicing: { ru: 'Обогрев и оттайка оптики', tone: 'amber' },
  paused: { ru: 'Приостановлена', tone: 'amber' },
  waiting_for_clear_path: { ru: 'Ожидает пешехода', tone: 'amber' },
  returning_to_station: { ru: 'Возврат на станцию', tone: 'cyan' },
  servicing: { ru: 'Обслуживание на станции', tone: 'violet' },
  resuming_unfinished: { ru: 'Доуборка с неубранной клетки', tone: 'cyan' },
  intervention_required: { ru: 'Требуется оператор', tone: 'red' },
  cancelled: { ru: 'Отменена', tone: 'neutral' },
  completed_success: { ru: 'Завершена успешно', tone: 'emerald' },
  completed_with_warnings: { ru: 'Завершена с замечаниями', tone: 'amber' },
  completed_with_error: { ru: 'Завершена с ошибкой', tone: 'red' },
};

export const INCIDENT_KIND_META: Record<
  IncidentKind,
  { ru: string; short: string; color: string; bgClass: string; borderClass: string; textClass: string; warning?: string }
> = {
  dry_snow: {
    ru: 'Сухой снег / перемёт',
    short: 'Сухой снег',
    color: '#E2E8F0',
    bgClass: 'bg-slate-200/15',
    borderClass: 'border-slate-300/40',
    textClass: 'text-slate-100',
  },
  wet_snow: {
    ru: 'Тяжёлый мокрый снег',
    short: 'Мокрый снег',
    color: '#60A5FA',
    bgClass: 'bg-blue-500/15',
    borderClass: 'border-blue-400/40',
    textClass: 'text-blue-200',
  },
  ice_patch: {
    ru: 'Наледь / гололёд',
    short: 'Наледь',
    color: '#22D3EE',
    bgClass: 'bg-cyan-500/20',
    borderClass: 'border-cyan-400/50',
    textClass: 'text-cyan-200',
    warning: 'Требуется обработка противогололёдным реагентом!',
  },
  dry_trash: {
    ru: 'Сухой мусор',
    short: 'Сухой мусор',
    color: '#FBBF24',
    bgClass: 'bg-amber-500/15',
    borderClass: 'border-amber-400/40',
    textClass: 'text-amber-200',
  },
  wet_hazard: {
    ru: 'Лужа (не всасывать!)',
    short: 'Лужа',
    color: '#3B82F6',
    bgClass: 'bg-blue-600/20',
    borderClass: 'border-blue-400/55',
    textClass: 'text-blue-200',
    warning: 'Запрет всасывания сухим пылесосом — выполнен объезд.',
  },
  large_obstacle: {
    ru: 'Крупное препятствие',
    short: 'Препятствие',
    color: '#F97316',
    bgClass: 'bg-orange-500/20',
    borderClass: 'border-orange-400/50',
    textClass: 'text-orange-200',
    warning: 'Объект на маршруте (конус/рюкзак) — объезд по A*.',
  },
  sensor_snow_fouled: {
    ru: 'Залепление оптики снегом',
    short: 'Оптика (снег)',
    color: '#F43F5E',
    bgClass: 'bg-rose-500/20',
    borderClass: 'border-rose-400/50',
    textClass: 'text-rose-200',
    warning: 'Активирован обогрев оптики или оттайка на станции.',
  },
  deep_snow_wall: {
    ru: 'Снежный завал > 0.8 м',
    short: 'Завал >0.8м',
    color: '#EF4444',
    bgClass: 'bg-red-500/20',
    borderClass: 'border-red-400/55',
    textClass: 'text-red-200',
    warning: 'Непроходимый сугроб выше ковша (> 0.8 м) — требуется оператор или тяжёлая техника.',
  },
  deferred_crowd: {
    ru: 'Зона отложена из-за толпы',
    short: 'Толпа (отложено)',
    color: '#F59E0B',
    bgClass: 'bg-amber-500/20',
    borderClass: 'border-amber-400/50',
    textClass: 'text-amber-200',
    warning: 'Скопление пешеходов — зона отложена для безопасной доуборки после перемены.',
  },
};

export const ACTION_TAKEN_RU: Record<string, string> = {
  cleared_plow: 'Убрано отвалом',
  cleared_blower: 'Убрано шнекоротором',
  vacuumed: 'Собрано пылесосом',
  heater_cleared: 'Очищено обогревом',
  flagged_ice: 'Отмечена наледь (реагент)',
  bypassed: 'Объезд по A*',
  alerted: 'Уведомление оператору',
  deferred_crowd: 'Зона отложена из-за толпы',
  escalated_wall: 'Эскалация оператору (завал > 0.8 м)',
  deep_snow_bite: 'Пошаговое надкусывание сугроба',
};

export const OPERATOR_STATUS_META: Record<
  OperatorStatus,
  { ru: string; badgeClass: string }
> = {
  pending: {
    ru: 'Ожидает проверки',
    badgeClass: 'bg-amber-500/15 border-amber-400/40 text-amber-200',
  },
  confirmed: {
    ru: 'Подтверждено',
    badgeClass: 'bg-cyan-500/15 border-cyan-400/40 text-cyan-200',
  },
  false_positive: {
    ru: 'Ложное срабатывание',
    badgeClass: 'bg-slate-700/60 border-slate-600 text-slate-300',
  },
  resolved: {
    ru: 'Устранено',
    badgeClass: 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200',
  },
};

export interface AttachmentSpec {
  type: AttachmentType;
  displayName: string;
  shortName: string;
  siteId: SiteId;
  siteLabel: string;
  environmentRu: string;
  clearingWidthM: number;
  coverageCellM: number;
  overlapPct: number;
  usesHopper: boolean;
  keyMetricLabel: string;
  keyMetricValue: string;
  interlockRuleRu: string;
  supportedModes: CleaningMode[];
  rosTopics: string[];
  accentColor: string;
  description: string;
}

export const ATTACHMENT_SPECS: Record<AttachmentType, AttachmentSpec> = {
  snow_plow_auger: {
    type: 'snow_plow_auger',
    displayName: 'Снегоуборочный модуль (Отвал + Шнекоротор)',
    shortName: 'Снегоотвал + Шнек',
    siteId: 'street_plaza',
    siteLabel: 'Улица · Зима (40 × 28 м)',
    environmentRu: 'Улица · Зима (без вакуума)',
    clearingWidthM: 0.92,
    coverageCellM: 0.75,
    overlapPct: 15,
    usesHopper: false,
    keyMetricLabel: 'Шнек и желоб выброса',
    keyMetricValue: '180 / 260 об/мин • Желоб ±75° • Выброс 3.5 м',
    interlockRuleRu:
      'Шнек и отвал активны ТОЛЬКО при движении чёрной базы DriveBase (|vx| > 0.03 м/с), сцепке и снятом E-STOP.',
    supportedModes: WINTER_MODES,
    rosTopics: [
      '/attachment/snow/cmd',
      '/attachment/snow/status',
      '/attachment/snow/chute_angle',
    ],
    accentColor: '#8B5CF6',
    description:
      'Приоритет №1: фиолетовый стальной шнекороторный ковш с зубчатым спиральным шнеком, режущей кромкой, 2 LED-фарами и поворотным желобом выброса на обочину.',
  },
  indoor_vacuum: {
    type: 'indoor_vacuum',
    displayName: 'Модуль пылесоса кампуса (Щётки + Вакуум + Бункер)',
    shortName: 'Пылесос + Бункер 35 л',
    siteId: 'campus_hall',
    siteLabel: 'Кампус · Внутри (32 × 24 м)',
    environmentRu: 'Помещение кампуса (сухой вакуум)',
    clearingWidthM: 0.76,
    coverageCellM: 0.6,
    overlapPct: 15,
    usesHopper: true,
    keyMetricLabel: 'Щётки и бункер сухого мусора',
    keyMetricValue: '95 / 145 об/мин • Бункер 35 л (автосброс ≥95%)',
    interlockRuleRu:
      'Боковые щётки и турбина вакуума активны ТОЛЬКО при движении базы DriveBase; при обнаружении лужи (wet_hazard) выполняется объезд.',
    supportedModes: CAMPUS_MODES,
    rosTopics: [
      '/attachment/vacuum/cmd',
      '/attachment/vacuum/status',
      '/attachment/vacuum/hopper_level',
    ],
    accentColor: '#A855F7',
    description:
      'Модуль №2 на ту же быстросъёмную Г-образную сцепку: две вращающиеся боковые щётки, сопло сухого всасывания и вертикальный бункер 35 л с автосбросом на станции.',
  },
};

export const ROBOT_ROS_TOPICS = {
  driveBase: ['/base/cmd_vel', '/base/odom', '/base/battery_state', '/base/estop'],
  perceptionDeck: [
    '/perception/scan',
    '/perception/camera/front/image_raw',
    '/perception/camera/floor/image_raw',
    '/perception/sensor_health',
  ],
};

export const FALLBACK_DEMO_SCENARIOS: DemoScenario[] = [
  {
    id: 'winter_snow_clear',
    title: 'Штатная снегоуборка (Отвал + Шнек)',
    subtitle: 'Улица · Зима · Снегоуборочный модуль',
    description:
      'Проход зимней площади змейкой, переключение отвал/шнек с автоуглом желоба на зону отвала, расчистка снега до мокрой брусчатки и возврат на базу.',
    site_id: 'street_plaza',
    attachment_type: 'snow_plow_auger',
    priority_order: 1,
    expected_behavior:
      'Снежные клетки сменяются тёмной брусчаткой, шнек активен только при движении базы (Interlock OK).',
  },
  {
    id: 'wet_snow_sensor_fouling',
    title: 'Налипание мокрого снега на датчики',
    subtitle: 'Улица · Зима · CV-детекция оптики + Обогрев',
    description:
      'Робот заходит в тяжёлый мокрый снег, CV фиксирует залепление камеры ≥45% → включается обогрев оптики (sensor_deicing) или оттайка на тёплой станции.',
    site_id: 'street_plaza',
    attachment_type: 'snow_plow_auger',
    priority_order: 2,
    expected_behavior:
      'Залепление датчиков растёт ≥45%, загорается предупреждение PerceptionDeck и запускается обогрев.',
  },
  {
    id: 'hidden_obstacle_and_ice',
    title: 'Конус в снегу + Участок наледи',
    subtitle: 'Улица · Зима · Объезд A* и пометка гололёда',
    description:
      'CV распознаёт дорожный конус в снегу (large_obstacle) и гололёд (ice_patch): выполняется A* объезд препятствия и создаётся фотоинцидент наледи для реагентов.',
    site_id: 'street_plaza',
    attachment_type: 'snow_plow_auger',
    priority_order: 3,
    expected_behavior:
      'На карте появляются маркеры наледи (голубой) и конуса (оранжевый) со снимками До/После.',
  },
  {
    id: 'pedestrian_crossing',
    title: 'Пешеход на маршруте (Interlock стоп)',
    subtitle: 'Обе локации · Безопасность < 1.2 м',
    description:
      'Пешеход выходит перед роботом → безопасный стоп (<1.2 м), шнек/щётки мгновенно блокируются по аппаратному Interlock → ожидание 8 с → обход.',
    site_id: 'any',
    attachment_type: 'any',
    priority_order: 4,
    expected_behavior:
      'DriveBase останавливается, CleaningAttachment мгновенно переходит в INTERLOCK LOCKED.',
  },
  {
    id: 'low_battery_return',
    title: 'Низкий заряд (≤20%) → Станция → Доуборка',
    subtitle: 'Обе локации · Автовозврат и точное продолжение',
    description:
      'Разряд батареи до ≤20% → возврат на станцию зарядки → заряд до 85% → продолжение уборки ровно с первой неубранной клетки.',
    site_id: 'any',
    attachment_type: 'any',
    priority_order: 5,
    expected_behavior:
      'Переход returning_to_station → servicing → resuming_unfinished без потери прогресса покрытия.',
  },
  {
    id: 'campus_vacuum_swap',
    title: 'Смена модуля → Пылесос в кампусе + Бункер 95%',
    subtitle: 'Кампус · Внутри · Модуль пылесоса',
    description:
      'Мгновенная смена на локацию кампуса с модулем пылесоса: объезд лужи талой воды (wet_hazard), заполнение бункера до 95%, автосброс на базе и доуборка.',
    site_id: 'campus_hall',
    attachment_type: 'indoor_vacuum',
    priority_order: 6,
    expected_behavior:
      'Переключается карта кампуса, активен бункер 35 л, лужа объезжается без всасывания.',
  },
  {
    id: 'night_snow_and_estop',
    title: 'Ночная уборка (фонари) + E-STOP + Teleop',
    subtitle: 'Улица · Зима · Освещение и ручное управление',
    description:
      'Переключение освещения День → Сумерки → Ночь, проверка защёлки E-STOP (мгновенная остановка базы и шнека), сброс и ручной Teleop.',
    site_id: 'street_plaza',
    attachment_type: 'snow_plow_auger',
    priority_order: 7,
    expected_behavior:
      'Ночная палитра карты, фонари, проверка срабатывания и снятия защёлки E-STOP.',
  },
  {
    id: 'crowd_campus_break',
    title: 'Толпа студентов на перемене (4–5 чел.)',
    subtitle: 'Улица · Зима · Социальная навигация + Автоотворот жёлоба',
    description:
      'На входную группу выходят 4–5 пешеходов: плавное замедление (2.5–4.0 м), автоотворот жёлоба выброса от людей, безопасный стоп (<1.4 м) и откладывание зоны при плотной толпе.',
    site_id: 'street_plaza',
    attachment_type: 'snow_plow_auger',
    priority_order: 8,
    expected_behavior:
      'На карте отображаются кольца безопасности 1.4 м, автоотворот жёлоба и счётчик толпы.',
  },
  {
    id: 'deep_snow_drift',
    title: 'Глубокий сугроб (0.5 м) и стена (> 0.85 м)',
    subtitle: 'Улица · Зима · Надкусывание сугроба и эскалация завала',
    description:
      'Встреча с глубоким сугробом 0.50 м (пошаговое «надкусывание» с контролем нагрузки шнека >85%) и непроходимой снежной стеной >0.85 м с эскалацией оператору.',
    site_id: 'street_plaza',
    attachment_type: 'snow_plow_auger',
    priority_order: 9,
    expected_behavior:
      'Рост нагрузки шнека, режим Надкусывание 0.3-0.65м, красный маркер Снежный завал >0.8м на карте.',
  },
];

export const SCENARIO_PRIORITY_ORDER = [
  'winter_snow_clear',
  'wet_snow_sensor_fouling',
  'crowd_campus_break',
  'deep_snow_drift',
  'hidden_obstacle_and_ice',
  'pedestrian_crossing',
  'low_battery_return',
  'campus_vacuum_swap',
  'night_snow_and_estop',
];

function rectArea(rect: [number, number, number, number]): number {
  return Math.round(Math.abs((rect[2] - rect[0]) * (rect[3] - rect[1])) * 10) / 10;
}

export const FALLBACK_MAPS: Record<SiteId, MapData> = {
  street_plaza: {
    site: {
      site_id: 'street_plaza',
      name: 'Улица · Зима — Снегоуборка площади и аллеи кампуса',
      environment: 'outdoor_winter',
      attachment_type: 'snow_plow_auger',
      uses_hopper: false,
      default_cleaning_mode: 'snow_blower',
    },
    bounds_m: { x_min: -20, x_max: 20, y_min: -14, y_max: 14, width: 40, height: 28 },
    dock_station: {
      id: 'DOCK_WINTER',
      label: 'Тёплая станция зарядки и оттайки датчиков',
      x: -17.2,
      y: -10.8,
      yaw_deg: 0,
      approach_x: -14.8,
      approach_y: -10.8,
      capabilities: ['charge', 'deice_sensors', 'auger_defrost'],
    },
    snow_dump_zones: [
      { id: 'DUMP_SOUTH', label: 'Зона отвала снега (Юг)', rect_m: [-8.0, -13.5, 8.0, -11.4] },
      { id: 'DUMP_NORTH', label: 'Газон сброса снега (Север)', rect_m: [-16.0, 12.0, 16.0, 13.6] },
    ],
    zones: [
      {
        id: 'E1',
        site_id: 'street_plaza',
        code: 'E1',
        name: 'Входная группа кампуса',
        default_mode: 'snow_plow',
        priority: 1,
        order_index: 0,
        enabled: true,
        area_m2: rectArea([-18.0, -8.0, -7.5, 3.0]),
        color: '#38bdf8',
        rect_m: [-18.0, -8.0, -7.5, 3.0],
      },
      {
        id: 'S1',
        site_id: 'street_plaza',
        code: 'S1',
        name: 'Главная площадь (сугробы)',
        default_mode: 'snow_blower',
        priority: 2,
        order_index: 1,
        enabled: true,
        area_m2: rectArea([-7.0, -10.8, 7.5, 3.5]),
        color: '#818cf8',
        rect_m: [-7.0, -10.8, 7.5, 3.5],
      },
      {
        id: 'G1',
        site_id: 'street_plaza',
        code: 'G1',
        name: 'Сквер со скамейками (мокрый снег)',
        default_mode: 'turbo',
        priority: 3,
        order_index: 2,
        enabled: true,
        area_m2: rectArea([8.0, -10.8, 17.5, 3.5]),
        color: '#f59e0b',
        rect_m: [8.0, -10.8, 17.5, 3.5],
      },
      {
        id: 'P1',
        site_id: 'street_plaza',
        code: 'P1',
        name: 'Центральная пешеходная аллея',
        default_mode: 'snow_blower',
        priority: 4,
        order_index: 3,
        enabled: true,
        area_m2: rectArea([-17.5, 4.5, 17.5, 11.4]),
        color: '#a78bfa',
        rect_m: [-17.5, 4.5, 17.5, 11.4],
      },
    ],
    static_obstacles: [
      { id: 'lamp_1', kind: 'street_lamp', label: 'Фонарь 1', x: -11.0, y: 3.8, w: 0.6, h: 0.6 },
      { id: 'lamp_2', kind: 'street_lamp', label: 'Фонарь 2', x: 0.0, y: 3.8, w: 0.6, h: 0.6 },
      { id: 'lamp_3', kind: 'street_lamp', label: 'Фонарь 3', x: 11.0, y: 3.8, w: 0.6, h: 0.6 },
      { id: 'tree_1', kind: 'tree_planter', label: 'Заснеженная клумба 1', x: -4.0, y: -4.5, w: 2.2, h: 2.2 },
      { id: 'tree_2', kind: 'tree_planter', label: 'Заснеженная клумба 2', x: 12.5, y: -4.5, w: 2.2, h: 2.2 },
      { id: 'bench_s1', kind: 'bench', label: 'Уличная скамейка 1', x: 2.0, y: -9.0, w: 2.6, h: 0.9 },
      { id: 'bench_s2', kind: 'bench', label: 'Уличная скамейка 2', x: 12.5, y: -9.0, w: 2.6, h: 0.9 },
      { id: 'bench_s3', kind: 'bench', label: 'Скамейка аллеи', x: -5.0, y: 11.8, w: 2.6, h: 0.9 },
      { id: 'bin_s1', kind: 'trash_bin', label: 'Уличная урна 1', x: 4.0, y: -9.0, w: 0.7, h: 0.7 },
      { id: 'bin_s2', kind: 'trash_bin', label: 'Уличная урна 2', x: 14.6, y: -9.0, w: 0.7, h: 0.7 },
    ],
    targets: [
      { id: 'snow_01', zone_id: 'E1', kind: 'dry_snow', label: 'Свежий сухой снег у входа', x: -13.0, y: -4.5, radius_m: 1.1, depth_cm: 9 },
      { id: 'snow_02', zone_id: 'E1', kind: 'wet_snow', label: 'Утоптанный мокрый снег', x: -10.0, y: -0.5, radius_m: 0.95, depth_cm: 12 },
      { id: 'snow_03', zone_id: 'S1', kind: 'dry_snow', label: 'Перемёт у клумбы', x: -1.5, y: -6.0, radius_m: 1.35, depth_cm: 14 },
      { id: 'snow_04', zone_id: 'S1', kind: 'ice_patch', label: 'Участок наледи', x: 3.2, y: -2.5, radius_m: 0.85, depth_cm: 2 },
      { id: 'snow_05', zone_id: 'S1', kind: 'dry_snow', label: 'Снежный нанос на площади', x: 4.8, y: 1.0, radius_m: 1.2, depth_cm: 11 },
      { id: 'snow_06', zone_id: 'G1', kind: 'wet_snow', label: 'Тяжёлый мокрый сугроб в сквере', x: 10.2, y: -6.8, radius_m: 1.3, depth_cm: 16 },
      { id: 'snow_07', zone_id: 'G1', kind: 'wet_snow', label: 'Снежная каша у скамеек', x: 15.0, y: -2.0, radius_m: 1.0, depth_cm: 10 },
      { id: 'snow_08', zone_id: 'G1', kind: 'large_obstacle', label: 'Дорожный конус в снегу', x: 11.2, y: 1.2, radius_m: 0.4, depth_cm: 0 },
      { id: 'snow_09', zone_id: 'P1', kind: 'dry_snow', label: 'Сугроб на аллее (запад)', x: -9.5, y: 7.8, radius_m: 1.4, depth_cm: 13 },
      { id: 'snow_10', zone_id: 'P1', kind: 'ice_patch', label: 'Гололёд на аллее', x: 5.5, y: 8.4, radius_m: 0.9, depth_cm: 2.5 },
      { id: 'snow_11', zone_id: 'P1', kind: 'wet_snow', label: 'Мокрый снег у выхода с аллеи', x: 13.8, y: 7.0, radius_m: 1.25, depth_cm: 14 },
    ],
    coverage_cells: [],
    heatmap: [],
  },
  campus_hall: {
    site: {
      site_id: 'campus_hall',
      name: 'Кампус · Внутри — Пылесос-уборка атриума и коридоров',
      environment: 'indoor',
      attachment_type: 'indoor_vacuum',
      uses_hopper: true,
      default_cleaning_mode: 'vacuum_eco',
    },
    bounds_m: { x_min: -16, x_max: 16, y_min: -12, y_max: 12, width: 32, height: 24 },
    dock_station: {
      id: 'DOCK_CAMPUS',
      label: 'База зарядки и автосброса бункера пылесоса',
      x: -13.8,
      y: -9.6,
      yaw_deg: 0,
      approach_x: -11.8,
      approach_y: -9.6,
      capabilities: ['charge', 'hopper_empty'],
    },
    snow_dump_zones: [],
    zones: [
      {
        id: 'V1',
        site_id: 'campus_hall',
        code: 'V1',
        name: 'Входной вестибюль',
        default_mode: 'vacuum_turbo',
        priority: 1,
        order_index: 0,
        enabled: true,
        area_m2: rectArea([-14.5, -7.5, -5.0, 2.0]),
        color: '#38bdf8',
        rect_m: [-14.5, -7.5, -5.0, 2.0],
      },
      {
        id: 'A1',
        site_id: 'campus_hall',
        code: 'A1',
        name: 'Главный атриум',
        default_mode: 'vacuum_eco',
        priority: 2,
        order_index: 1,
        enabled: true,
        area_m2: rectArea([-4.5, -9.5, 6.5, 4.0]),
        color: '#10b981',
        rect_m: [-4.5, -9.5, 6.5, 4.0],
      },
      {
        id: 'K1',
        site_id: 'campus_hall',
        code: 'K1',
        name: 'Коворкинг и кофе-поинт',
        default_mode: 'vacuum_turbo',
        priority: 3,
        order_index: 2,
        enabled: true,
        area_m2: rectArea([7.0, -9.5, 14.5, 2.5]),
        color: '#f59e0b',
        rect_m: [7.0, -9.5, 14.5, 2.5],
      },
      {
        id: 'C1',
        site_id: 'campus_hall',
        code: 'C1',
        name: 'Коридор лекториев',
        default_mode: 'vacuum_eco',
        priority: 4,
        order_index: 3,
        enabled: true,
        area_m2: rectArea([-14.0, 4.5, 14.0, 10.5]),
        color: '#a78bfa',
        rect_m: [-14.0, 4.5, 14.0, 10.5],
      },
    ],
    static_obstacles: [
      { id: 'col_1', kind: 'column', label: 'Колонна A1', x: -3.5, y: -3.5, w: 0.8, h: 0.8 },
      { id: 'col_2', kind: 'column', label: 'Колонна A2', x: 4.5, y: -3.5, w: 0.8, h: 0.8 },
      { id: 'col_3', kind: 'column', label: 'Колонна A3', x: -3.5, y: 2.5, w: 0.8, h: 0.8 },
      { id: 'col_4', kind: 'column', label: 'Колонна A4', x: 4.5, y: 2.5, w: 0.8, h: 0.8 },
      { id: 'bench_1', kind: 'bench', label: 'Скамейка атриума 1', x: 0.5, y: -7.5, w: 2.4, h: 0.8 },
      { id: 'bench_2', kind: 'bench', label: 'Скамейка атриума 2', x: 0.5, y: 1.8, w: 2.4, h: 0.8 },
      { id: 'coffee_kiosk', kind: 'kiosk', label: 'Кофе-поинт', x: 12.6, y: -4.0, w: 2.0, h: 3.4 },
      { id: 'planter_1', kind: 'planter', label: 'Кашпо вход', x: -9.5, y: -2.5, w: 1.4, h: 1.4 },
      { id: 'bin_1', kind: 'trash_bin', label: 'Урна у кофе', x: 11.0, y: -1.6, w: 0.6, h: 0.6 },
      { id: 'bin_2', kind: 'trash_bin', label: 'Урна коридор', x: -6.0, y: 9.8, w: 0.6, h: 0.6 },
    ],
    targets: [
      { id: 'c_deb_01', zone_id: 'V1', kind: 'dry_trash', label: 'Песок и бумага у входа', x: -10.5, y: -5.0, radius_m: 0.35 },
      { id: 'c_deb_02', zone_id: 'V1', kind: 'wet_hazard', label: 'Лужа талой воды у входа (не сосать!)', x: -7.8, y: -1.2, radius_m: 0.45 },
      { id: 'c_deb_03', zone_id: 'A1', kind: 'dry_trash', label: 'Упаковка и крошки', x: -1.2, y: -5.2, radius_m: 0.25 },
      { id: 'c_deb_04', zone_id: 'A1', kind: 'dry_trash', label: 'Сухая пыль и песок', x: 2.2, y: -1.8, radius_m: 0.4 },
      { id: 'c_deb_05', zone_id: 'A1', kind: 'dry_trash', label: 'Смятая бумага', x: 3.5, y: 0.6, radius_m: 0.2 },
      { id: 'c_deb_06', zone_id: 'K1', kind: 'dry_trash', label: 'Рассыпанный кофе/сахар у киоска', x: 9.6, y: -4.2, radius_m: 0.45 },
      { id: 'c_deb_07', zone_id: 'K1', kind: 'dry_trash', label: 'Бумажный стаканчик', x: 8.4, y: -6.8, radius_m: 0.24 },
      { id: 'c_deb_08', zone_id: 'K1', kind: 'large_obstacle', label: 'Забытый рюкзак', x: 10.2, y: 0.5, radius_m: 0.35 },
      { id: 'c_deb_09', zone_id: 'C1', kind: 'dry_trash', label: 'Листовки в коридоре', x: -4.0, y: 7.2, radius_m: 0.28 },
      { id: 'c_deb_10', zone_id: 'C1', kind: 'dry_trash', label: 'Пластиковая бутылка', x: 6.8, y: 8.0, radius_m: 0.22 },
    ],
    coverage_cells: [],
    heatmap: [],
  },
};

export function formatTimestamp(ts?: string | null): string {
  if (!ts) return '—';
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toLocaleTimeString('ru-RU', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

export function formatDateTime(ts?: string | null): string {
  if (!ts) return '—';
  const d = new Date(ts);
  if (Number.isNaN(d.getTime())) return ts;
  return d.toLocaleString('ru-RU', {
    day: '2-digit',
    month: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export function getInterlockExplanation(
  modules: {
    drive_base_moving: boolean;
    drive_base_ok: boolean;
    attachment_coupled: boolean;
    attachment_interlock_ok: boolean;
    attachment_active: boolean;
  },
  estopActive: boolean,
  cleaningMode: CleaningMode
): { ok: boolean; label: string; reason: string } {
  if (estopActive) {
    return {
      ok: false,
      label: 'LOCKED · E-STOP',
      reason: 'Активирована аппаратная защёлка E-STOP — привод и навесной агрегат обесточены.',
    };
  }
  if (!modules.attachment_coupled) {
    return {
      ok: false,
      label: 'LOCKED · НЕТ СЦЕПКИ',
      reason: 'Передний фиолетовый модуль не зафиксирован на сцепке.',
    };
  }
  if (!modules.drive_base_ok) {
    return {
      ok: false,
      label: 'LOCKED · БАЗА НЕ ГОТОВА',
      reason: 'Ошибка ходовой платформы DriveBase.',
    };
  }
  if (cleaningMode === 'idle') {
    return {
      ok: false,
      label: 'LOCKED · РЕЖИМ ВЫКЛ',
      reason: 'Выбран режим «Выкл (транзит)» — рабочий орган в ожидании.',
    };
  }
  if (!modules.drive_base_moving) {
    return {
      ok: false,
      label: 'LOCKED · БАЗА СТОИТ',
      reason: 'Аппаратный interlock: навесной агрегат включается только при движении чёрной базы (|v| > 0.03 м/с).',
    };
  }
  if (modules.attachment_interlock_ok && modules.attachment_active) {
    return {
      ok: true,
      label: 'INTERLOCK OK · АКТИВЕН',
      reason: 'База движется, сцепка подтверждена — рабочий орган в работе.',
    };
  }
  return {
    ok: modules.attachment_interlock_ok,
    label: modules.attachment_interlock_ok ? 'INTERLOCK OK' : 'LOCKED',
    reason: modules.attachment_interlock_ok
      ? 'Условия безопасности выполнены.'
      : 'Блокировка навесного модуля активна.',
  };
}
