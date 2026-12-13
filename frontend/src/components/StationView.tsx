import { useMemo, useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import type { CameraConfig, Polygon, StationSnapshot } from "../lib/contracts";
import { formatTime } from "../lib/format";
import { computeHighlight } from "../lib/highlight";
import { CHECK_STATUS_META, simPhaseLabel } from "../lib/status";
import { Icon } from "./Icon";
import { SimScene } from "./SimScene";
import { useHoldPulse } from "./useHoldPulse";

const pts = (p: Polygon) => p.map(([x, y]) => `${x},${y}`).join(" ");

function Legend() {
  const items: { cls: string; label: string }[] = [
    { cls: "lg-pass", label: "PASS" },
    { cls: "lg-warn", label: "VERIFYING / WARN" },
    { cls: "lg-hold", label: "HOLD" },
    { cls: "lg-unknown", label: "UNKNOWN" },
    { cls: "lg-fault", label: "FAULT" },
  ];
  return (
    <div className="legend" aria-label="Seat status legend">
      {items.map((i) => (
        <span key={i.cls} className="legend-item">
          <span className={`legend-swatch ${i.cls}`} aria-hidden />
          {i.label}
        </span>
      ))}
    </div>
  );
}

function VideoView({
  snapshot,
  camera,
  calibration,
}: {
  snapshot: StationSnapshot;
  camera: CameraConfig | null;
  calibration: boolean;
}) {
  const [imgError, setImgError] = useState(false);
  const url = snapshot.video_stream_url;
  const seatById = new Map(snapshot.seats.map((s) => [s.seat_id, s]));
  return (
    <div className="video-view">
      {url && !imgError ? (
        <img
          src={url}
          alt="Annotated camera stream (model inference)"
          className="video-img"
          onError={() => setImgError(true)}
        />
      ) : (
        <div className="video-empty">
          <Icon name="video" size={32} />
          <p>
            {url
              ? "Video stream unavailable — check the backend video source."
              : "No video stream URL in snapshot."}
          </p>
        </div>
      )}
      {calibration && camera && (
        <svg
          className="calib-overlay"
          viewBox={`0 0 ${camera.width} ${camera.height}`}
          preserveAspectRatio="xMidYMid meet"
          aria-label="Calibration overlay"
        >
          {camera.zones.map((z) => (
            <g key={z.zone_id} className={`calib-zone calib-${z.zone_type}`}>
              <polygon points={pts(z.polygon)} />
              <text
                x={Math.min(...z.polygon.map((q) => q[0])) + 6}
                y={Math.max(...z.polygon.map((q) => q[1])) - 8}
              >
                {z.name}
              </text>
            </g>
          ))}
          {camera.gates.map((g) => (
            <polygon key={g.gate_id} points={pts(g.polygon)} className="calib-gate" />
          ))}
          {Object.entries(camera.seat_regions).map(([id, p]) => {
            const s = seatById.get(id);
            const tone = s ? CHECK_STATUS_META[s.status].tone : "muted";
            return (
              <g key={id} className={`calib-seat tone-${tone}`}>
                <polygon points={pts(p)} />
                <text x={Math.min(...p.map((q) => q[0])) + 8} y={Math.max(...p.map((q) => q[1])) - 12}>
                  {id}
                  {s ? ` · ${CHECK_STATUS_META[s.status].label}` : ""}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

export function StationView() {
  const { catalog, select } = useApp();
  const live = useAppState((s) => s.live);
  const replay = useAppState((s) => s.replay);
  const selection = useAppState((s) => s.selection);
  const stream = useAppState((s) => s.stream.status);
  const snapshot = replay?.snapshot ?? live;
  const [calibration, setCalibration] = useState(true);
  const highlight = useMemo(() => computeHighlight(selection, snapshot), [selection, snapshot]);
  const pulse = useHoldPulse(snapshot, !replay && stream === "live");

  const videoCamera = useMemo(() => {
    const cfg = catalog.config?.config;
    if (!cfg) return null;
    return cfg.cameras.find((c) => c.camera_id === cfg.primary_camera_video) ?? null;
  }, [catalog.config]);

  const notLive = !replay && stream !== "live";
  const isVideo = snapshot?.mode === "VIDEO";

  return (
    <section
      className={`panel station-view ${notLive ? "is-stale" : ""} ${replay ? "is-replay" : ""}`}
      aria-label="Station view"
    >
      <header className="panel-head">
        <h2>Station view</h2>
        <div className="panel-head-right">
          {isVideo ? (
            <button
              type="button"
              className={`btn btn-xs ${calibration ? "btn-on" : ""}`}
              aria-pressed={calibration}
              onClick={() => setCalibration((v) => !v)}
              disabled={!videoCamera}
              title={videoCamera ? "Show seat/zone calibration polygons" : "Config not loaded"}
            >
              Calibration overlay
            </button>
          ) : (
            <Legend />
          )}
        </div>
      </header>
      <div className="station-canvas">
        {!snapshot ? (
          <div className="video-empty">
            <Icon name="signal" size={28} />
            <p>Waiting for the first snapshot…</p>
          </div>
        ) : isVideo ? (
          <VideoView snapshot={snapshot} camera={videoCamera} calibration={calibration} />
        ) : snapshot.scene ? (
          <SimScene snapshot={snapshot} highlight={highlight} pulse={pulse} onSelect={(s) => select(s)} />
        ) : (
          <div className="video-empty">
            <p>Snapshot has no scene render.</p>
          </div>
        )}
        {snapshot && (
          <>
            <div
              className={`hud hud-tl ${isVideo ? "hud-model" : "hud-sim"}`}
              title={
                isVideo
                  ? "Model inference on camera frames"
                  : "Simulator ground truth with simulated confidence — not a model output"
              }
            >
              <Icon name={isVideo ? "cpu" : "sim"} size={13} />
              {isVideo
                ? `MODEL INFERENCE · ${snapshot.source_version}`
                : `SIMULATED GROUND TRUTH · ${snapshot.source_version}`}
            </div>
            <div className="hud hud-tr tnum">
              {snapshot.scene?.phase ? (
                <span className="hud-phase" title={`Simulator phase ${snapshot.scene.phase}`}>
                  <span className="hud-k">Sim phase</span> {simPhaseLabel(snapshot.scene.phase)}
                </span>
              ) : null}
              <span>Frame {snapshot.frame_id}</span>
              <span className="hud-time">{formatTime(snapshot.timestamp)}</span>
            </div>
          </>
        )}
        {notLive && snapshot && (
          <div className="stale-veil" role="presentation">
            <span>LAST KNOWN STATE — NOT LIVE</span>
          </div>
        )}
      </div>
    </section>
  );
}
