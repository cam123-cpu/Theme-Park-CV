"""Generates the simulated-camera geometry block for config/rides/demo_coaster.yaml.

Virtual overhead camera, 1280x720. Train runs left->right (dispatch direction +x).
Exit platform above the train, load platform + air gates below, storage bins at the
bottom, restricted dispatch envelope on the track ahead of the train.
Run: python scripts/gen_demo_geometry.py  (prints YAML to stdout)
"""
import yaml

CARS, ROWS, SEATS = 3, 2, 2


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


if __name__ == "__main__":
    print(yaml.safe_dump({"cameras": [geometry()]}, sort_keys=False, default_flow_style=None))
