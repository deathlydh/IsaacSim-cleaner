export type NavView = 'overview' | 'operation' | 'map' | 'zones' | 'incidents' | 'reports';

export type AdapterMode = 'mock' | 'isaac' | 'real_cleanbot';
export type SiteId = 'street_plaza' | 'campus_hall';
export type AttachmentType = 'snow_plow_auger' | 'indoor_vacuum';
export type LightingPreset = 'day' | 'dusk' | 'night';
export type NavEngine = 'python_a_star' | 'ros2_nav2';
export type DeepSnowMode = 'normal' | 'deep_snow_bite' | 'deep_snow_wall';
export type CameraRole = 'front' | 'left' | 'right' | 'floor';
export type ServiceName = 'isaac_sim' | 'wsl_nav2' | 'rviz2';
export type ServiceState = 'stopped' | 'starting' | 'running' | 'error';

export type CleaningMode =
  | 'idle'
  | 'snow_plow'
  | 'snow_blower'
  | 'turbo'
  | 'vacuum_eco'
  | 'vacuum_turbo';

export type MissionState =
  | 'idle'
  | 'created'
  | 'awaiting_manual_start'
  | 'preparing'
  | 'running'
  | 'spot_cleaning'
  | 'sensor_deicing'
  | 'paused'
  | 'waiting_for_clear_path'
  | 'returning_to_station'
  | 'servicing'
  | 'resuming_unfinished'
  | 'intervention_required'
  | 'cancelled'
  | 'completed_success'
  | 'completed_with_warnings'
  | 'completed_with_error';

export type IncidentKind =
  | 'dry_snow'
  | 'wet_snow'
  | 'ice_patch'
  | 'dry_trash'
  | 'wet_hazard'
  | 'large_obstacle'
  | 'sensor_snow_fouled'
  | 'deep_snow_wall'
  | 'deferred_crowd';

export type ActionTaken =
  | 'cleared_plow'
  | 'cleared_blower'
  | 'vacuumed'
  | 'heater_cleared'
  | 'flagged_ice'
  | 'bypassed'
  | 'alerted';

export type OperatorStatus = 'pending' | 'confirmed' | 'false_positive' | 'resolved';

export interface ActiveUser {
  id?: number;
  username: string;
  display_name: string;
  role: string;
}

export interface PedestrianTelemetry {
  id: string;
  x: number;
  y: number;
  yaw_deg: number;
  distance_m: number | null;
  active: boolean;
}

export interface DeepSnowHazard {
  id: string;
  x: number;
  y: number;
  radius_m: number;
  depth_m: number;
  kind: 'drift' | 'wall';
}

export interface SystemStatus {
  ok: boolean;
  backend_ready: boolean;
  cv_ready: boolean;
  isaac_connected: boolean;
  isaac_starting: boolean;
  auto_isaac_watching: boolean;
  isaac_auto_switched: boolean;
  pedestrian_running: boolean;
  active_mode: AdapterMode;
  active_site_id: SiteId;
  active_attachment_type: AttachmentType;
  lighting: LightingPreset;
  active_user: ActiveUser;
  outbox_pending: number;
  active_mission_id: number | null;
  nav_engine: NavEngine;
  requested_nav_engine: NavEngine;
  nav2_wsl_connected: boolean;
  nav_fallback_active: boolean;
  auger_load_pct: number;
  deep_snow_mode: DeepSnowMode;
  crowd_count: number;
  chute_safety_override: boolean;
  pedestrians: PedestrianTelemetry[];
  deep_snow_hazards: DeepSnowHazard[];
  active_camera: CameraRole;
  camera_live_rtx: boolean;
  watchdog_ok: boolean;
  watchdog_age_ms: number;
  wheel_slip_pct: number;
  blackbox_frames: number;
  cv_backend_active: string;
}

export interface LocalServiceStatus {
  name: ServiceName;
  label: string;
  state: ServiceState;
  running: boolean;
  healthy: boolean;
  pid: number | null;
  managed_by_orchestrator: boolean;
  ports: number[];
  message: string;
  started_at: string | null;
  logs: string[];
}

export interface ServicesStatusResponse {
  ok: boolean;
  services: Record<ServiceName, LocalServiceStatus>;
  logs: string[];
  auto_attach: {
    isaac_active: boolean;
    nav2_active: boolean;
  };
}

export interface ServiceActionResponse {
  ok: boolean;
  service?: LocalServiceStatus;
  services?: Record<ServiceName, LocalServiceStatus>;
  logs?: string[];
  auto_attach?: {
    isaac_active: boolean;
    nav2_active: boolean;
  };
  message?: string;
  error?: string;
}

export interface CameraActiveResponse {
  ok: boolean;
  active_camera: CameraRole;
  cameras: CameraRole[];
  isaac_synced?: boolean;
  message?: string;
}

export interface MissionBlackboxFrame {
  type: 'telemetry' | 'safety_event' | string;
  ts?: string;
  mission_id?: number;
  event_kind?: string;
  severity?: string;
  message?: string;
  [key: string]: unknown;
}

export interface MissionBlackboxSummary {
  ok: boolean;
  mission_id: number;
  file_name: string;
  exists: boolean;
  total_frames: number;
  telemetry_frames: number;
  safety_events_count: number;
  safety_event_counts: Record<string, number>;
  size_bytes: number;
  download_url: string;
  recent_frames: MissionBlackboxFrame[];
}

export interface NavEngineResponse {
  ok: boolean;
  nav_engine: NavEngine;
  requested_nav_engine: NavEngine;
  nav2_wsl_connected: boolean;
  fallback_active: boolean;
  message: string;
}

export interface IsaacCrowdResponse {
  ok: boolean;
  action: 'spawn' | 'clear';
  crowd_count: number;
  pedestrians: PedestrianTelemetry[];
  isaac_synced: boolean;
  message: string;
}

export interface IsaacDeepSnowResponse {
  ok: boolean;
  action: 'spawn' | 'clear';
  kind: 'drift' | 'wall';
  depth_m: number;
  x: number | null;
  y: number | null;
  hazards: DeepSnowHazard[];
  isaac_synced: boolean;
  message: string;
}

export type IsaacSpawnKind =
  | 'dry_snow'
  | 'wet_snow'
  | 'ice_patch'
  | 'large_obstacle'
  | 'wet_hazard';

export interface IsaacPedestrianResponse {
  ok: boolean;
  action: 'start' | 'stop';
  running: boolean;
  isaac_synced: boolean;
  message?: string;
}

export interface IsaacSpawnTargetResponse {
  ok: boolean;
  target_id: string;
  kind: string;
  x: number;
  y: number;
  radius_m: number;
  site_id?: SiteId;
  isaac_synced: boolean;
  message?: string;
}

export interface RobotPose {
  x: number;
  y: number;
  yaw_deg: number;
}

export interface ModuleStatus {
  drive_base_moving: boolean;
  drive_base_ok: boolean;
  perception_analyzing: boolean;
  perception_ok: boolean;
  perception_snow_fouled: boolean;
  attachment_type: AttachmentType;
  attachment_coupled: boolean;
  attachment_interlock_ok: boolean;
  attachment_active: boolean;
}

export interface RobotTelemetry {
  pose: RobotPose;
  vx: number;
  wz: number;
  cleaning_mode: CleaningMode;
  auger_active: boolean;
  plow_down: boolean;
  chute_angle_deg: number;
  brushes_active: boolean;
  led_color: string;
  modules: ModuleStatus;
  docked: boolean;
  servicing: boolean;
  service_stage: string | null;
  estop_active: boolean;
  obstacle_detected: boolean;
  obstacle_distance_m: number | null;
  lidar_points: [number, number][];
  active_path: [number, number][];
  auger_load_pct: number;
  deep_snow_mode: DeepSnowMode;
  crowd_count: number;
  chute_safety_override: boolean;
  nav_engine: NavEngine;
  nav2_wsl_connected: boolean;
  pedestrians: PedestrianTelemetry[];
  deep_snow_hazards: DeepSnowHazard[];
  active_camera: CameraRole;
  camera_live_rtx: boolean;
  watchdog_ok: boolean;
  watchdog_age_ms: number;
  wheel_slip_pct: number;
  blackbox_frames: number;
}

export interface ResourcesTelemetry {
  battery_pct: number;
  voltage_v: number;
  remaining_min: number;
  charging: boolean;
  snow_cleared_m3: number;
  snow_pushed_kg: number;
  blade_snow_load_pct: number;
  sensor_occlusion_pct: number;
  sensor_heater_active: boolean;
  hopper_fill_pct: number;
  hopper_collected_kg: number;
  uses_hopper: boolean;
}

export interface CoverageTelemetry {
  cleaned_area_m2: number;
  total_area_m2: number;
  coverage_pct: number;
  cleaned_cells: number;
  total_cells: number;
  current_zone_id: string | null;
  cleared_targets: number;
  recent_cleaned_xy: [number, number][];
}

export interface CvTelemetry {
  last_cleanliness_score: number;
  sensor_occlusion_pct: number;
  processing_ms: number;
  active_detections: number;
  engine: string;
  backend_active: string;
}

export interface TelemetryFrame {
  ts: string;
  site_id: SiteId;
  attachment_type: AttachmentType;
  lighting: LightingPreset;
  mission_id: number | null;
  mission_state: MissionState;
  mission_state_ru: string;
  robot: RobotTelemetry;
  resources: ResourcesTelemetry;
  coverage: CoverageTelemetry;
  cv: CvTelemetry;
}

export interface SiteBounds {
  x_min: number;
  x_max: number;
  y_min: number;
  y_max: number;
  width: number;
  height: number;
}

export interface DockStation {
  id: string;
  label: string;
  x: number;
  y: number;
  yaw_deg: number;
  approach_x?: number;
  approach_y?: number;
  capabilities: string[];
}

export interface SnowDumpZone {
  id: string;
  label: string;
  rect_m: [number, number, number, number];
}

export interface ZoneConfig {
  id: string;
  site_id: SiteId;
  code: string;
  name: string;
  default_mode: CleaningMode;
  priority: number;
  order_index: number;
  enabled: boolean;
  area_m2: number;
  color: string;
  rect_m: [number, number, number, number];
}

export interface StaticObstacle {
  id: string;
  kind: string;
  label: string;
  x: number;
  y: number;
  w: number;
  h: number;
}

export interface MapTarget {
  id: string;
  zone_id: string;
  kind: IncidentKind;
  label: string;
  x: number;
  y: number;
  radius_m: number;
  depth_cm?: number;
  cleared?: boolean;
}

export interface CoverageCellItem {
  cell_index: number;
  zone_id: string;
  gx: number;
  gy: number;
  x: number;
  y: number;
  status: 'pending' | 'cleaned' | 'skipped_obstacle' | 'ice_flagged' | 'spot_turbo';
  passes: number;
}

export interface HeatmapPoint {
  x: number;
  y: number;
  intensity: number;
  kind?: string;
}

export interface SiteMeta {
  site_id: SiteId;
  name: string;
  environment: string;
  attachment_type: AttachmentType;
  uses_hopper: boolean;
  default_cleaning_mode: CleaningMode;
}

export interface MapData {
  site: SiteMeta;
  bounds_m: SiteBounds;
  dock_station: DockStation;
  snow_dump_zones: SnowDumpZone[];
  zones: ZoneConfig[];
  static_obstacles: StaticObstacle[];
  targets: MapTarget[];
  coverage_cells: CoverageCellItem[];
  heatmap: HeatmapPoint[];
}

export interface MissionRecord {
  id: number;
  site_id: SiteId;
  attachment_type: AttachmentType;
  name: string;
  status: MissionState;
  adapter_mode: AdapterMode;
  scenario_name: string | null;
  seed: number | null;
  cleaning_mode: CleaningMode;
  started_by: string | null;
  created_at: string;
  started_at: string | null;
  finished_at: string | null;
  total_cells: number;
  cleaned_cells: number;
  skipped_cells: number;
  cleaned_area_m2: number;
  coverage_pct: number;
  snow_cleared_m3: number;
  collected_items: number;
  collected_kg: number;
  service_cycles: number;
  incidents_count: number;
  summary: Record<string, unknown>;
}

export interface IncidentRecord {
  id: number;
  mission_id: number | null;
  site_id: SiteId;
  zone_id: string | null;
  target_id: string | null;
  kind: IncidentKind;
  action_taken: ActionTaken | string;
  x: number;
  y: number;
  confidence: number;
  before_score: number | null;
  after_score: number | null;
  before_image_url: string | null;
  after_image_url: string | null;
  annotated_image_url: string | null;
  operator_status: OperatorStatus;
  operator_note: string | null;
  created_at: string;
}

export interface ServiceCycleRecord {
  id: number;
  mission_id: number;
  trigger_reason: string;
  battery_before: number;
  battery_after: number;
  hopper_before: number;
  hopper_after: number;
  occlusion_before: number;
  occlusion_after: number;
  started_at: string;
  finished_at: string | null;
}

export interface MissionReportDetail {
  mission: MissionRecord;
  incidents: IncidentRecord[];
  service_cycles: ServiceCycleRecord[];
  zone_stats: Array<{
    zone_id: string;
    name: string;
    total_cells: number;
    cleaned_cells: number;
    coverage_pct: number;
  }>;
}

export interface SystemEvent {
  id: number | string;
  mission_id: number | null;
  zone_id: string | null;
  category: string;
  severity: 'info' | 'warning' | 'error' | 'critical' | 'success';
  code: string;
  message: string;
  actor: string | null;
  created_at: string;
  payload?: Record<string, unknown>;
}

export interface DemoScenario {
  id: string;
  title: string;
  subtitle?: string;
  description: string;
  site_id: SiteId | 'any';
  attachment_type?: AttachmentType | 'any';
  priority_order?: number;
  expected_behavior?: string;
}

export interface LightboxState {
  title: string;
  subtitle?: string;
  beforeUrl?: string | null;
  afterUrl?: string | null;
  annotatedUrl?: string | null;
  initialTab?: 'before' | 'after' | 'annotated' | 'compare';
  metadata?: Array<{ label: string; value: string }>;
}

export interface ToastMessage {
  id: string;
  type: 'info' | 'success' | 'warning' | 'error';
  title: string;
  detail?: string;
}
