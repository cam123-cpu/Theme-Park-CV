import { useMemo, useState } from "react";
import { useApp, useAppState } from "../lib/AppContext";
import type { CameraConfig, Polygon, StationSnapshot } from "../lib/contracts";
import { formatTime } from "../lib/format";
import { computeHighlight } from "../lib/highlight";
import { CHECK_STATUS_META, simPhaseLabel } from "../lib/status";
import { useVideoStream } from "../lib/useVideoStream";
import { BenchView } from "./bench/BenchView";
import { Icon } from "./Icon";
import { LiveCvView } from "./livecv/LiveCvView";
import { RideDataBar } from "./RideDataBar";
import { RideWatchBar } from "./RideWatchBar";
import { SimScene } from "./SimScene";
import { useHoldPulse } from "./useHoldPulse";

const pts = (p: Polygon) => p.map(([x, y]) => `${x},${y}`).join(" ");

function VideoView({
  snapshot,
  camera,
  calibration,
}: {
  snapshot: StationSnapshot;
  camera: CameraConfig | null;
  calibration: boolean;
}) {
  const video = useVideoStream(snapshot);
  const seatById = new Map(snapshot.seats.map((s) => [s.seat_id, s]));
  return (
    <div className="video-view">
      {video.url && !video.failed ? (
        <img
          key={video.url}
          ref={video.ref}
          src={video.url}
          alt="Annotated camera stream (model inference)"
          className="video-img"
          onError={video.onError}
        />
      ) : (
        <div className="video-empty">
          <Icon name="video" size={32} />
          <p>
            {video.url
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

type ViewTab = "scene" | "cv" | "bench";

function initialTab(): ViewTab {
  try {
    const v = new URLSearchParams(window.location.search).get("view");
    return v === "cv" || v === "bench" ? v : "scene";
  } catch {
    return "scene";
  }
}

export function StationView() {
  const { catalog, select, vision } = useApp();
  const [tab, setTab] = useState<ViewTab>(initialTab);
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

  const cameras = snapshot?.camera_ids ?? [];
  // Live CV: real overlay in VIDEO mode; a clearly labelled synthetic one in mock / preview.
  const synthetic = vision.synthetic;
  const showBench = !!snapshot && !replay && isVideo && tab === "bench";
  const showLiveCv = !!snapshot && !replay && (isVideo || (synthetic && tab === "cv"));

  return (
    <section
      className={`station-view ${notLive ? "is-stale" : ""} ${replay ? "is-replay" : ""}`}
      aria-label="Station view"
    >
      <div className="station-canvas">
        {!snapshot ? (
          <div className="video-empty">
            <Icon name="signal" size={28} />
            <p>Waiting for the first snapshot…</p>
          </div>
        ) : showBench ? (
          <BenchView snapshot={snapshot} />
        ) : showLiveCv ? (
          <LiveCvView snapshot={snapshot} camera={videoCamera} />
        ) : isVideo ? (
          <VideoView snapshot={snapshot} camera={videoCamera} calibration={calibration} />
        ) : snapshot.scene ? (
          <SimScene snapshot={snapshot} highlight={highlight} pulse={pulse} onSelect={(s) => select(s)} />
        ) : (
          <div className="video-empty">
            <p>Snapshot has no scene render.</p>
          </div>
        )}
        {notLive && snapshot && (
          <div className="stale-veil" role="presentation">
            <span>LAST KNOWN STATE — NOT LIVE</span>
          </div>
        )}
      </div>
      {snapshot?.ride_data && !replay && !notLive && <RideDataBar data={snapshot.ride_data} />}
      {!replay && <RideWatchBar />}
      {snapshot && (
        <div className="sv-caption">
          {isVideo && !replay && (
            <span className="sv-tabs" role="group" aria-label="Video view mode">
              <button
                type="button"
                className={`btn btn-xs btn-quiet ${showBench ? "" : "btn-on"}`}
                aria-pressed={!showBench}
                onClick={() => setTab("cv")}
              >
                Live CV
              </button>
              <button
                type="button"
                className={`btn btn-xs btn-quiet ${showBench ? "btn-on" : ""}`}
                aria-pressed={showBench}
                onClick={() => setTab("bench")}
                title="Raw lap bar, belt and phone readings per seat. Not a safety decision."
              >
                Bench demo
              </button>
            </span>
          )}
          {synthetic && !isVideo && (
            <span className="sv-tabs" role="group" aria-label="Station view mode">
              <button
                type="button"
                className={`btn btn-xs btn-quiet ${tab === "scene" ? "btn-on" : ""}`}
                aria-pressed={tab === "scene"}
                onClick={() => setTab("scene")}
              >
                Scene
              </button>
              <button
                type="button"
                className={`btn btn-xs btn-quiet ${tab === "cv" ? "btn-on" : ""}`}
                aria-pressed={tab === "cv"}
                onClick={() => setTab("cv")}
                disabled={!!replay}
                title={replay ? "Live CV is not available in replay" : "Synthetic Live CV overlay (no camera, no model)"}
              >
                Live CV (synthetic)
              </button>
            </span>
          )}
          {showLiveCv && !isVideo ? (
            <span
              className="sv-source src-syn"
              title="Generated in the browser from a scripted scene. Not camera footage, not model output, and not linked to the station decision shown above."
            >
              <Icon name="sim" size={12} />
              SYNTHETIC CV OVERLAY · NOT LINKED TO THE DECISION
            </span>
          ) : (
          <span
            className={`sv-source ${isVideo ? "src-model" : "src-sim"}`}
            title={
              isVideo
                ? "Model inference on camera frames"
                : "Simulator ground truth with simulated confidence — not a model output"
            }
          >
            <Icon name={isVideo ? "cpu" : "sim"} size={12} />
            {isVideo
              ? `MODEL INFERENCE · ${snapshot.source_version}`
              : `SIMULATED GROUND TRUTH · ${snapshot.source_version}`}
          </span>
          )}
          {cameras.length > 1 && (
            <span className="sv-cams" title={cameras.join(", ")}>
              <Icon name="camera" size={12} /> {cameras.length} cameras
            </span>
          )}
          <span className="sv-spacer" />
          {snapshot.scene?.phase ? (
            <span title={`Simulator phase ${snapshot.scene.phase}`}>{simPhaseLabel(snapshot.scene.phase)}</span>
          ) : null}
          <span className="tnum">Frame {snapshot.frame_id}</span>
          <span className="tnum sv-time">{formatTime(snapshot.timestamp)}</span>
          {isVideo && !showLiveCv && (
            <button
              type="button"
              className={`btn btn-xs btn-quiet ${calibration ? "btn-on" : ""}`}
              aria-pressed={calibration}
              onClick={() => setCalibration((v) => !v)}
              disabled={!videoCamera}
              title={videoCamera ? "Show seat/zone calibration polygons" : "Config not loaded"}
            >
              Calibration overlay
            </button>
          )}
        </div>
      )}
    </section>
  );
}
