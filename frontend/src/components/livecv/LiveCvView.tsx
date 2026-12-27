/**
 * Live CV view (VIDEO mode, or SYNTHETIC in mock/preview): a video layer plus a high-DPI canvas
 * overlay drawn at requestAnimationFrame rate from the imperative VisionStore. React renders
 * the chrome (toolbar, track list, editor); per-frame drawing never goes through React.
 */
import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useApp } from "../../lib/AppContext";
import type { CameraConfig, Polygon, StationSnapshot, VisionOverlay } from "../../lib/contracts";
import { attributionText, nowMs } from "../../lib/vision";
import { useVideoStream } from "../../lib/useVideoStream";
import { SyntheticVisionFeed } from "../../fixtures/syntheticVision";
import { clipAttribution } from "../../fixtures/clipAttribution";
import type { FootageAttribution } from "../../lib/contracts";
import { RECORDED, RECORDED_LABEL } from "../bench/readings";
import { Icon } from "../Icon";
import { CalibrationLayer, YamlDialog } from "./CalibrationLayer";
import { BENCH_CAMERA, benchSeatProblem, clonePolygons, seatRegionsYaml, seatsJson } from "./calibration";
import { DEFAULT_LAYERS, drawOverlay, type Layers } from "./draw";
import { Heatmap } from "./heatmap";
import { TrackAnimator } from "./interp";
import { SeatEditBar } from "./SeatEditBar";
import { TrackList } from "./TrackList";

const LAYER_LABELS: [keyof Layers, string][] = [
  ["boxes", "Boxes"],
  ["skeletons", "Skeletons"],
  ["trails", "Trails"],
  ["seats", "Seats"],
  ["labels", "Labels"],
  ["heatmap", "Heatmap"],
];

function prefersReducedMotion(): boolean {
  return typeof window !== "undefined" && typeof window.matchMedia === "function"
    ? window.matchMedia("(prefers-reduced-motion: reduce)").matches
    : false;
}

interface Hud {
  cam: HTMLSpanElement | null;
  frame: HTMLSpanElement | null;
  rate: HTMLSpanElement | null;
  model: HTMLSpanElement | null;
  counts: HTMLSpanElement | null;
  footage: HTMLDivElement | null;
  stale: HTMLSpanElement | null;
}

export function LiveCvView({ snapshot, camera }: { snapshot: StationSnapshot; camera: CameraConfig | null }) {
  const { vision, api } = useApp();
  const synthetic = vision.synthetic;
  const feed = vision.onDemand instanceof SyntheticVisionFeed ? vision.onDemand : null;

  const [layers, setLayers] = useState<Layers>(DEFAULT_LAYERS);
  const [selected, setSelected] = useState<string | null>(null);
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState<Record<string, Polygon> | null>(null);
  /** The run and the picture size the draft was drawn for: on another picture its corners are somewhere else. */
  const [draftFor, setDraftFor] = useState("");
  /** Download was pressed for a drawing of another run or picture: nothing was saved, and the bar says so. */
  const [startedOver, setStartedOver] = useState(false);
  const [yaml, setYaml] = useState<string | null>(null);
  /** The seats that were downloaded last: any later change makes a new object, so the "next step" note goes away. */
  const [downloadedDraft, setDownloadedDraft] = useState<Record<string, Polygon> | null>(null);
  const [copied, setCopied] = useState<string | null>(null);
  const [hasBackendOverlay, setHasBackendOverlay] = useState(vision.backendCount > 0);
  // Drawn again only when the answer changes, not for every overlay.
  const recorded = useSyncExternalStore(
    useCallback((changed: () => void) => vision.subscribe(changed), [vision]),
    () => vision.latest?.notes.includes(RECORDED) ?? false,
  );

  const layersRef = useRef(layers);
  const selectedRef = useRef(selected);
  const editingRef = useRef(editing);
  useEffect(() => {
    layersRef.current = layers;
    selectedRef.current = selected;
    editingRef.current = editing;
  }, [layers, selected, editing]);

  const viewportRef = useRef<HTMLDivElement>(null);
  const frameRef = useRef<HTMLDivElement>(null);
  const videoCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayRef = useRef<HTMLCanvasElement>(null);
  const hud = useRef<Hud>({
    cam: null,
    frame: null,
    rate: null,
    model: null,
    counts: null,
    footage: null,
    stale: null,
  });
  const animRef = useRef<TrackAnimator | null>(null);
  const hoverRef = useRef<string | null>(null);
  const dimsRef = useRef({ w: camera?.width ?? 1280, h: camera?.height ?? 720 });

  // Clip attribution for the run's video source (overlay attribution, if any, wins).
  const clipRef = useRef<FootageAttribution | null>(null);
  const runId = snapshot.run_id;
  useEffect(() => {
    if (synthetic) return;
    let cancelled = false;
    api
      .runs()
      .then((runs) => {
        if (!cancelled) clipRef.current = clipAttribution(runs.find((r) => r.run_id === runId)?.video_source);
      })
      .catch(() => {
        /* attribution is optional */
      });
    return () => {
      cancelled = true;
    };
  }, [api, runId, synthetic]);

  // Hold the vision source (starts the synthetic feed in mock mode).
  useEffect(() => vision.acquire(), [vision]);

  useEffect(() => {
    if (hasBackendOverlay) return;
    return vision.subscribe((o) => {
      if (!o.synthetic) setHasBackendOverlay(true);
    });
  }, [vision, hasBackendOverlay]);

  // ------------------------------------------------------------ render loop (imperative)
  useEffect(() => {
    const anim = new TrackAnimator();
    animRef.current = anim;
    const heat = new Heatmap();
    let reduced = prefersReducedMotion();
    anim.reduced = reduced;
    const mq =
      typeof window.matchMedia === "function" ? window.matchMedia("(prefers-reduced-motion: reduce)") : null;
    const onMq = () => {
      reduced = mq?.matches ?? false;
      anim.reduced = reduced;
    };
    mq?.addEventListener?.("change", onMq);

    const ingest = (o: VisionOverlay, at: number) => {
      anim.ingest(o, at);
      for (const t of o.tracks) {
        if (t.kind !== "person") continue;
        const k = t.keypoints;
        if (k && k.length >= 13 && k[11][2] > 0.3 && k[12][2] > 0.3)
          heat.add((k[11][0] + k[12][0]) / 2, (k[11][1] + k[12][1]) / 2, o.width, o.height);
        else heat.add((t.bbox[0] + t.bbox[2]) / 2, t.bbox[1] * 0.4 + t.bbox[3] * 0.6, o.width, o.height);
      }
    };
    if (vision.latest) ingest(vision.latest, vision.recvAt);
    const unsub = vision.subscribe(ingest);

    let vpW = 0;
    let vpH = 0;
    let laid = "";
    const ro =
      typeof ResizeObserver !== "undefined"
        ? new ResizeObserver(() => {
            const vp = viewportRef.current;
            if (!vp) return;
            vpW = vp.clientWidth;
            vpH = vp.clientHeight;
          })
        : null;
    if (viewportRef.current) {
      ro?.observe(viewportRef.current);
      vpW = viewportRef.current.clientWidth;
      vpH = viewportRef.current.clientHeight;
    }

    let k = 1; // css px per frame px
    const layout = () => {
      const { w, h } = dimsRef.current;
      const dpr = Math.min(2.5, window.devicePixelRatio || 1);
      const key = `${vpW}x${vpH}:${w}x${h}:${dpr}`;
      if (key === laid || vpW <= 0 || vpH <= 0) return;
      laid = key;
      k = Math.min(vpW / w, vpH / h);
      const cw = Math.floor(w * k);
      const ch = Math.floor(h * k);
      const fr = frameRef.current;
      if (fr) {
        fr.style.width = `${cw}px`;
        fr.style.height = `${ch}px`;
        fr.style.left = `${Math.floor((vpW - cw) / 2)}px`;
        fr.style.top = `${Math.floor((vpH - ch) / 2)}px`;
      }
      for (const c of [overlayRef.current, videoCanvasRef.current]) {
        if (!c) continue;
        c.width = Math.round(cw * dpr);
        c.height = Math.round(ch * dpr);
      }
    };

    let raf = 0;
    let last = nowMs();
    let fpsEma = 60;
    let lastHud = 0;
    const frame = () => {
      raf = requestAnimationFrame(frame);
      const now = nowMs();
      const dt = now - last;
      last = now;
      if (dt > 0) fpsEma = fpsEma * 0.92 + (1000 / dt) * 0.08;
      const o = vision.latest;
      if (o) dimsRef.current = { w: o.width, h: o.height };
      layout();
      const { w, h } = dimsRef.current;
      const dpr = overlayRef.current ? overlayRef.current.width / Math.max(1, w * k) : 1;
      anim.step(now);
      heat.decay(dt / 1000);

      const vc = videoCanvasRef.current;
      if (vc && feed) {
        const vctx = vc.getContext("2d");
        if (vctx) {
          vctx.setTransform(dpr * k, 0, 0, dpr * k, 0, 0);
          feed.paintFrame(vctx, now);
        }
      }
      const oc = overlayRef.current;
      const ctx = oc?.getContext("2d");
      const stale = vision.isStale(now);
      if (ctx) {
        ctx.setTransform(dpr * k, 0, 0, dpr * k, 0, 0);
        drawOverlay(
          ctx,
          {
            anim,
            seats: o?.seats ?? [],
            editing: editingRef.current,
            selected: selectedRef.current,
            hovered: hoverRef.current,
            reduced,
            stale,
            now,
            u: 1 / k,
            width: w,
            height: h,
            heatmap: heat,
          },
          layersRef.current,
        );
      }
      if (now - lastHud > 250) {
        lastHud = now;
        const H = hud.current;
        if (o) {
          if (H.cam) H.cam.textContent = o.camera_id;
          if (H.frame) H.frame.textContent = `#${o.frame_id}`;
          if (H.rate)
            H.rate.textContent = `SRC ${o.fps.toFixed(1)} fps · LAT ${Math.round(o.latency_ms)} ms · DRAW ${Math.round(fpsEma)} fps`;
          if (H.model)
            H.model.textContent = `DET ${o.model.detector} · POSE ${o.model.pose ?? "none"} · TRK ${o.model.tracker}`;
          const people = o.tracks.filter((t) => t.kind === "person").length;
          if (H.counts) H.counts.textContent = `TRACKS ${people} people · ${o.tracks.length - people} obj`;
          const foot = attributionText(o) ?? attributionText({ attribution: clipRef.current, notes: [] });
          if (H.footage) {
            H.footage.textContent = foot ?? "";
            H.footage.hidden = !foot;
          }
        }
        if (H.stale) H.stale.hidden = !stale || !o;
        frameRef.current?.classList.toggle("is-stale", stale && !!o); // the last picture must not look live
      }
    };
    raf = requestAnimationFrame(frame);
    return () => {
      cancelAnimationFrame(raf);
      unsub();
      ro?.disconnect();
      mq?.removeEventListener?.("change", onMq);
      animRef.current = null;
    };
  }, [vision, feed]);

  // ------------------------------------------------------------ canvas pointer (select / hover)
  const toFrame = (e: React.PointerEvent | React.MouseEvent): [number, number] | null => {
    const c = overlayRef.current;
    if (!c) return null;
    const r = c.getBoundingClientRect();
    const { w, h } = dimsRef.current;
    return [((e.clientX - r.left) / r.width) * w, ((e.clientY - r.top) / r.height) * h];
  };

  // ------------------------------------------------------------ calibration
  const sourcePolygons = useCallback((): Record<string, Polygon> => {
    const o = vision.latest;
    if (o && o.seats.length) return Object.fromEntries(o.seats.map((s) => [s.seat_id, s.polygon]));
    return camera?.seat_regions ?? {};
  }, [vision, camera]);

  const pictureSize = () =>
    vision.latest
      ? `${vision.latest.width}x${vision.latest.height}`
      : `${dimsRef.current.w}x${dimsRef.current.h}`;
  const freshDraft = () => {
    setStartedOver(false);
    setDraft(clonePolygons(sourcePolygons()));
    setDraftFor(`${runId} ${pictureSize()}`);
  };
  const changeDraft = (next: Record<string, Polygon>) => {
    setStartedOver(false);
    setDraft(next);
  };
  const startEdit = () => {
    if (!draft || draftFor !== `${runId} ${pictureSize()}`) freshDraft();
    setEditing(true);
    setSelected(null);
  };
  const cameraId = vision.latest?.camera_id ?? camera?.camera_id ?? "camera";
  const copyYaml = async () => {
    if (!draft) return;
    const text = seatRegionsYaml(cameraId, draft, { width: dimsRef.current.w, height: dimsRef.current.h });
    setYaml(text);
    try {
      await navigator.clipboard.writeText(text);
      setCopied("Copied to clipboard.");
    } catch {
      setCopied("Clipboard unavailable — select the text and copy it manually.");
    }
  };

  const downloadSeats = () => {
    if (!draft) return;
    if (draftFor !== `${runId} ${pictureSize()}`) {
      freshDraft(); // the demo was started again, or it is another camera, since the drawing began
      setStartedOver(true);
      return;
    }
    const text = seatsJson(draft, { width: dimsRef.current.w, height: dimsRef.current.h });
    const url = URL.createObjectURL(new Blob([text], { type: "application/json" }));
    const a = document.createElement("a");
    a.href = url;
    a.download = "seats.json";
    a.click();
    // Not at once: a browser may still have to pick the file up, and then nothing would be downloaded.
    setTimeout(() => URL.revokeObjectURL(url), 60_000);
    setDownloadedDraft(draft);
  };

  const video = useVideoStream(snapshot, hasBackendOverlay);
  const fw = vision.latest?.width ?? camera?.width ?? 1280;
  const fh = vision.latest?.height ?? camera?.height ?? 720;
  const onBench = cameraId === BENCH_CAMERA;
  const problem = editing && draft ? benchSeatProblem(cameraId, draft, { width: fw, height: fh }) : null;
  /** The seats on screen are the ones that were downloaded last. */
  const downloaded = editing && onBench && draft !== null && draft === downloadedDraft;

  return (
    <div
      className="livecv"
      onKeyDown={(e) => {
        if (e.key === "Escape" && selected !== null && !yaml) setSelected(null);
      }}
    >
      <div className="lcv-main">
        <div
          className={`lcv-toolbar${editing && onBench ? " lcv-toolbar-note" : ""}`}
          role="toolbar"
          aria-label="Live CV layers"
        >
          {!editing ? (
            <>
              {LAYER_LABELS.map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  className={`lcv-toggle ${layers[key] ? "is-on" : ""}`}
                  aria-pressed={layers[key]}
                  onClick={() => setLayers((l) => ({ ...l, [key]: !l[key] }))}
                >
                  <span className="lcv-toggle-dot" aria-hidden="true" />
                  {label}
                </button>
              ))}
              <span className="sv-spacer" />
              <button type="button" className="btn btn-xs btn-quiet" onClick={startEdit} disabled={!feed && !vision.latest}>
                <Icon name="zone" size={13} /> Edit seat zones
              </button>
            </>
          ) : (
            <SeatEditBar
              problem={problem}
              downloaded={downloaded}
              startedOver={startedOver}
              onCopyYaml={onBench ? undefined : () => void copyYaml()}
              onDownload={downloadSeats}
              onReset={freshDraft}
              onDone={() => setEditing(false)}
            />
          )}
        </div>
        <div className="lcv-viewport" ref={viewportRef}>
          <div className="lcv-frame" ref={frameRef}>
            {feed ? (
              <canvas ref={videoCanvasRef} className="lcv-video" aria-hidden="true" />
            ) : video.url && !video.failed ? (
              <img
                key={video.url}
                ref={video.ref}
                src={video.url}
                className="lcv-video"
                alt={
                  hasBackendOverlay
                    ? "Camera stream (face-blurred, no burned-in graphics)"
                    : "Annotated camera stream (model inference)"
                }
                onError={video.onError}
              />
            ) : (
              <div className="lcv-video lcv-novideo">
                <Icon name="video" size={28} />
                <span>
                  {video.url
                    ? "Video stream unavailable — check the backend video source."
                    : "No video stream URL in snapshot."}
                </span>
              </div>
            )}
            <canvas
              ref={overlayRef}
              className={`lcv-overlay ${editing ? "is-editing" : ""}`}
              data-testid="livecv-canvas"
              role="img"
              aria-label="Live CV overlay: tracked people, skeletons, trails and seat zones. The track list beside it has the same data as text."
              onPointerMove={(e) => {
                const p = toFrame(e);
                const hit = p && animRef.current ? animRef.current.hitTest(p[0], p[1]) : null;
                hoverRef.current = hit?.id ?? null;
                e.currentTarget.style.cursor = hit ? "pointer" : "default";
              }}
              onPointerLeave={() => (hoverRef.current = null)}
              onClick={(e) => {
                const p = toFrame(e);
                const hit = p && animRef.current ? animRef.current.hitTest(p[0], p[1]) : null;
                setSelected(hit && hit.id !== selected ? hit.id : null);
              }}
            />
            {editing && draft && (
              <CalibrationLayer width={fw} height={fh} polygons={draft} onChange={changeDraft} />
            )}
          </div>
          <div className="lcv-hud lcv-hud-tl" aria-label="Live CV status">
            {recorded && <p className="lcv-recorded">{RECORDED_LABEL}</p>}
            <div className="lcv-hud-title">
              {!recorded && <span className="lcv-live-dot" aria-hidden="true" />}
              {recorded ? "CV" : "LIVE CV"}
              <span className="lcv-hud-cam mono" ref={(el) => void (hud.current.cam = el)}>
                {camera?.camera_id ?? "—"}
              </span>
              <span className="lcv-hud-frame mono tnum" ref={(el) => void (hud.current.frame = el)} />
            </div>
            <span className="mono tnum" ref={(el) => void (hud.current.rate = el)}>
              waiting for overlay…
            </span>
            <span className="mono tnum" ref={(el) => void (hud.current.counts = el)} />
          </div>
          <div className="lcv-hud lcv-hud-tr">
            <div className="lcv-badges">
              {synthetic && (
                <span
                  className="lcv-badge lcv-badge-syn"
                  title="Generated in the browser from a scripted scene. Not camera footage, not model output, not linked to the station decision."
                >
                  <Icon name="sim" size={12} /> SYNTHETIC
                </span>
              )}
              {!synthetic && !hasBackendOverlay && (
                <span
                  className="lcv-badge"
                  title="The backend has not sent structured overlay data yet; the video shows its burned-in annotations."
                >
                  <Icon name="question" size={12} /> NO STRUCTURED OVERLAY
                </span>
              )}
              <span className="lcv-badge lcv-badge-stale" hidden ref={(el) => void (hud.current.stale = el)}>
                <Icon name="hourglass" size={12} /> OVERLAY STALE
              </span>
            </div>
            <div className="lcv-hud-model mono" ref={(el) => void (hud.current.model = el)} />
          </div>
          <div
            className="lcv-hud lcv-hud-bl lcv-footage"
            hidden
            ref={(el) => void (hud.current.footage = el)}
          />
        </div>
      </div>
      <TrackList vision={vision} selected={selected} onSelect={setSelected} />
      {yaml !== null && (
        <YamlDialog
          yaml={yaml}
          copied={copied}
          onCopy={() => void copyYaml()}
          onClose={() => {
            setYaml(null);
            setCopied(null);
          }}
        />
      )}
    </div>
  );
}
