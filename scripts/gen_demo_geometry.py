"""Generates the simulated-camera geometry block for config/rides/demo_coaster.yaml.

Virtual overhead camera, 1280x720. Train runs left->right (dispatch direction +x).
Exit platform above the train, load platform + air gates below, storage bins at the
bottom, restricted dispatch envelope on the track ahead of the train.

The overhead camera *is* the station plane. The two angled simulated cameras
(multi-camera fusion, ARCHITECTURE §11) see the same station through a 2x3 affine
``station_transform`` (station plane -> camera pixels); their seat regions, zones and gates
are the overhead geometry mapped through it:

* ``sim_platform_oblique``: low angle from the load platform (y compressed, slight shear);
  sees every seat (S1 seats partly behind S2 riders), every gate and the dispatch envelope.
* ``sim_exit_oblique``: from the exit side (rotated 180 degrees, y compressed); sees every
  seat (S2 seats partly behind S1 riders); the gates and the dispatch envelope are hidden
  behind the train, so it has no gates and no restricted zone.

Run: .venv/bin/python scripts/gen_demo_geometry.py  (prints YAML to stdout)
"""
import yaml

CARS, ROWS, SEATS = 3, 2, 2

TRANSFORMS = {
    "sim_platform_oblique": [[0.9, 0.1, 23.0], [0.0, 0.6, 150.0]],
    "sim_exit_oblique": [[-0.9, -0.1, 1300.0], [0.0, -0.6, 680.0]],
}


def rect(x1, y1, x2, y2):
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def geometry():
    seats, gates = {}, []
    for c in range(1, CARS + 1):
        car_x0 = 120 + (c - 1) * 350
        for r in range(1, ROWS + 1):
            x0 = car_x0 + 20 + (r - 1) * 150
            for s in range(1, SEATS + 1):
                y0 = 285 if s == 1 else 375
                seats[f"C{c}-R{r}-S{s}"] = rect(x0, y0, x0 + 130, y0 + 80)
            g = (c - 1) * ROWS + r
            gates.append({"gate_id": f"G{g}", "name": f"Air gate {g} (car {c} row {r})",
                          "polygon": rect(x0 + 15, 478, x0 + 115, 494)})
    zones = [
        {"zone_id": "exit_platform", "zone_type": "EXIT_PATH", "name": "Exit platform", "polygon": rect(100, 110, 1160, 255)},
        {"zone_id": "train_bay", "zone_type": "TRAIN", "name": "Train bay", "polygon": rect(100, 262, 1160, 470)},
        {"zone_id": "load_platform", "zone_type": "PLATFORM", "name": "Load platform", "polygon": rect(100, 498, 1160, 640)},
        {"zone_id": "storage_bins", "zone_type": "STORAGE_BIN", "name": "Approved storage bins", "polygon": rect(100, 648, 1160, 712)},
        {"zone_id": "dispatch_envelope", "zone_type": "RESTRICTED", "name": "Dispatch envelope (track ahead)", "polygon": rect(1168, 262, 1272, 470)},
        {"zone_id": "operator_panel", "zone_type": "OPERATOR_STATION", "name": "Operator panel", "polygon": rect(1168, 498, 1272, 640)},
    ]
    return {"camera_id": "sim_overhead", "name": "Simulated overhead station camera", "kind": "simulated",
            "width": 1280, "height": 720, "seat_regions": seats, "zones": zones, "gates": gates}


def _map(t, poly):
    out = []
    for x, y in poly:
        px = t[0][0] * x + t[0][1] * y + t[0][2]
        py = t[1][0] * x + t[1][1] * y + t[1][2]
        out.append([round(px, 1), round(py, 1)])
    return out


def angled(base, camera_id, name, zone_ids, with_gates):
    t = TRANSFORMS[camera_id]
    return {
        "camera_id": camera_id, "name": name, "kind": "simulated", "width": 1280, "height": 720,
        "seat_regions": {s: _map(t, p) for s, p in base["seat_regions"].items()},
        "zones": [dict(z, polygon=_map(t, z["polygon"])) for z in base["zones"] if z["zone_id"] in zone_ids],
        "gates": [dict(g, polygon=_map(t, g["polygon"])) for g in base["gates"]] if with_gates else [],
        "station_transform": t,
    }


def cameras():
    base = geometry()
    all_zones = [z["zone_id"] for z in base["zones"]]
    platform = angled(base, "sim_platform_oblique", "Simulated platform oblique camera (low angle, load side)",
                      all_zones, with_gates=True)
    exit_cam = angled(base, "sim_exit_oblique", "Simulated exit oblique camera (exit side)",
                      [z for z in all_zones if z != "dispatch_envelope"], with_gates=False)
    return [base, platform, exit_cam]


if __name__ == "__main__":
    print(yaml.safe_dump({"cameras": cameras(),
                          "simulator_cameras": ["sim_overhead", "sim_platform_oblique", "sim_exit_oblique"]},
                         sort_keys=False, default_flow_style=None))
