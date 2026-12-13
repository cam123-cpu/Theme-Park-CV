/** Demo coaster geometry (mirrors config/rides/demo_coaster.yaml, sim_overhead camera). */
import type { CameraConfig, GateConfig, Polygon, RideConfig, ZoneConfig } from "../lib/contracts";
import { seatId } from "../lib/contracts";

const rect = (x1: number, y1: number, x2: number, y2: number): Polygon => [
  [x1, y1],
  [x2, y1],
  [x2, y2],
  [x1, y2],
];

export const SEAT_IDS: string[] = [];
export const SEAT_POLYGONS: Record<string, Polygon> = {};
for (let c = 1; c <= 3; c++)
  for (let r = 1; r <= 2; r++)
    for (let s = 1; s <= 2; s++) {
      const id = seatId(c, r, s);
      const x0 = 140 + (c - 1) * 350 + (r - 1) * 150;
      const y0 = s === 1 ? 285 : 375;
      SEAT_IDS.push(id);
      SEAT_POLYGONS[id] = rect(x0, y0, x0 + 130, y0 + 80);
    }

export const ZONES: ZoneConfig[] = [
  { zone_id: "exit_platform", zone_type: "EXIT_PATH", name: "Exit platform", polygon: rect(100, 110, 1160, 255) },
  { zone_id: "train_bay", zone_type: "TRAIN", name: "Train bay", polygon: rect(100, 262, 1160, 470) },
  { zone_id: "load_platform", zone_type: "PLATFORM", name: "Load platform", polygon: rect(100, 498, 1160, 640) },
  {
    zone_id: "storage_bins",
    zone_type: "STORAGE_BIN",
    name: "Approved storage bins",
    polygon: rect(100, 648, 1160, 712),
  },
  {
    zone_id: "dispatch_envelope",
    zone_type: "RESTRICTED",
    name: "Dispatch envelope (track ahead)",
    polygon: rect(1168, 262, 1272, 470),
  },
  {
    zone_id: "operator_panel",
    zone_type: "OPERATOR_STATION",
    name: "Operator panel",
    polygon: rect(1168, 498, 1272, 640),
  },
];

export const GATES: GateConfig[] = [1, 2, 3, 4, 5, 6].map((g) => {
  const car = Math.ceil(g / 2);
  const row = g % 2 === 1 ? 1 : 2;
  const x0 = 155 + (car - 1) * 350 + (row - 1) * 150;
  return { gate_id: `G${g}`, name: `Air gate ${g} (car ${car} row ${row})`, polygon: rect(x0, 478, x0 + 100, 494) };
});

const simCamera: CameraConfig = {
  camera_id: "sim_overhead",
  name: "Simulated overhead station camera",
  kind: "simulated",
  width: 1280,
  height: 720,
  seat_regions: SEAT_POLYGONS,
  zones: ZONES,
  gates: GATES,
};

const videoCamera: CameraConfig = {
  camera_id: "platform_cam_1",
  name: "Platform camera 1 (calibrate before use)",
  kind: "video",
  width: 1280,
  height: 720,
  seat_regions: {
    "C1-R1-S1": rect(40, 200, 330, 620),
    "C1-R1-S2": rect(340, 200, 630, 620),
    "C1-R2-S1": rect(650, 200, 940, 620),
    "C1-R2-S2": rect(950, 200, 1240, 620),
  },
  zones: [
    { zone_id: "restricted_left", zone_type: "RESTRICTED", name: "Restricted (left edge)", polygon: rect(0, 0, 40, 720) },
    { zone_id: "platform_floor", zone_type: "PLATFORM", name: "Platform floor", polygon: rect(0, 630, 1280, 720) },
    { zone_id: "bin_shelf", zone_type: "STORAGE_BIN", name: "Storage bin shelf", polygon: rect(40, 0, 1240, 120) },
  ],
  gates: [],
};

export const DEMO_CONFIG: RideConfig = {
  config_version: "demo_coaster-1.0.0",
  ride_name: "Demo Launch Coaster",
  station_name: "Station A — Load",
  layout: { cars: 3, rows_per_car: 2, seats_per_row: 2 },
  cameras: [simCamera, videoCamera],
  primary_camera_simulator: "sim_overhead",
  primary_camera_video: "platform_cam_1",
  policy_version: "policy-1.0.0",
};
