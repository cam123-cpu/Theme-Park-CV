import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { FaultPreset, ScenarioSummary, VerifyResult, VisionStatus } from "../lib/api";
import { errorText, exportJsonUrl, reportHtmlUrl } from "../lib/api";
import { useApp, useAppState } from "../lib/AppContext";
import { DECISION_META, humanize } from "../lib/status";
import { Icon } from "./Icon";
import { Popover } from "./Popover";
import { beginSwitch, noteSnapshot, resolveSwitch, useSwitching } from "./switching";

const SPEEDS = [0.5, 1, 2, 4];

function groupBy<T>(items: T[], key: (t: T) => string): [string, T[]][] {
  const m = new Map<string, T[]>();
  for (const i of items) {
    const k = key(i);
    if (!m.has(k)) m.set(k, []);
    m.get(k)!.push(i);
  }
  return [...m.entries()];
}

function ScenarioPicker({ scenarios, current }: { scenarios: ScenarioSummary[]; current: string | null }) {
  const { api, run } = useApp();
  const runId = useAppState((s) => s.runId);
  const currentTitle = scenarios.find((s) => s.scenario_id === current)?.title ?? current ?? "No scenario";
  return (
    <Popover
      label={
        <>
          <span className="lbl">Scenario</span> <span className="val">{currentTitle}</span>
        </>
      }
      buttonClass="btn-scenario"
      width={460}
      disabled={scenarios.length === 0}
      title={scenarios.length === 0 ? "Scenario list unavailable (backend offline)" : undefined}
    >
      {(close) => (
        <div className="scn-list" role="list">
          {groupBy(scenarios, (s) => s.category).map(([cat, list]) => (
            <div key={cat} className="scn-group">
              <div className="pop-h">{humanize(cat).toUpperCase()}</div>
              {list.map((s) => {
                const exp = s.expected_decision ? DECISION_META[s.expected_decision] : null;
                return (
                  <button
                    key={s.scenario_id}
                    type="button"
                    className={`scn-item ${s.scenario_id === current ? "is-current" : ""}`}
                    onClick={async () => {
                      close();
                      beginSwitch("scenario", s.title, runId);
                      const ok = await run(`Start scenario ${s.title}`, () =>
                        api.startRun({ mode: "SIMULATOR", scenario_id: s.scenario_id }),
                      );
                      resolveSwitch(ok);
                    }}
                  >
                    <span className="scn-title">
                      {s.title}
                      {exp && (
                        <span className={`scn-exp tone-${exp.tone}`} title="Expected decision">
                          expect {exp.label}
                        </span>
                      )}
                    </span>
                    <span className="scn-desc">{s.description}</span>
                    <span className="scn-id mono">{s.scenario_id}</span>
                  </button>
                );
              })}
            </div>
          ))}
        </div>
      )}
    </Popover>
  );
}

function FaultMenu({
  faults,
  active,
  disabledReason,
}: {
  faults: FaultPreset[];
  active: string[];
  disabledReason: string | null;
}) {
  const { api, run } = useApp();
  return (
    <Popover
      label={
        <>
          <Icon name="bolt" size={14} /> Inject fault
          {active.length > 0 && <span className="badge-count">{active.length}</span>}
        </>
      }
      width={360}
      disabled={faults.length === 0 || !!disabledReason}
      title={faults.length === 0 ? "Fault catalogue unavailable" : (disabledReason ?? undefined)}
    >
      {(close) => (
        <div className="fault-list">
          {groupBy(faults, (f) => f.category).map(([cat, list]) => (
            <div key={cat}>
              <div className="pop-h">{humanize(cat).toUpperCase()}</div>
              {list.map((f) => (
                <button
                  key={f.id}
                  type="button"
                  className={`fault-item ${active.includes(f.id) ? "is-active" : ""}`}
                  onClick={async () => {
                    close();
                    await run(`Inject ${f.label}`, () => api.injectFault({ preset_id: f.id }));
                  }}
                >
                  <span className="fault-label">
                    {f.label}
                    {active.includes(f.id) && <span className="mini-status tone-crit">ACTIVE</span>}
                  </span>
                  <span className="scn-desc">{f.description}</span>
                </button>
              ))}
            </div>
          ))}
        </div>
      )}
    </Popover>
  );
}

interface DemoStep {
  key: string;
  label: string;
  /** Fault presets (from /api/faults) injected in order for this step. */
  presetIds: string[];
}

/** Loose-article quick sequence, built on the backend's fault presets. */
export const LOOSE_DEMO_STEPS: DemoStep[] = [
  { key: "phone", label: "1 · Phone in hand C2-R1-S2", presetIds: ["phone_in_hand_C2-R1-S2"] },
  { key: "bin", label: "2 · Move phone to bin", presetIds: ["move_phone_to_bin_C2-R1-S2"] },
  {
    key: "hatbag",
    label: "3 · Hat C1-R2-S1 + bag lap C3-R1-S2",
    presetIds: ["hat_on_C1-R2-S1", "bag_on_lap_C3-R1-S2"],
  },
];

export function missingPresets(step: DemoStep, faults: FaultPreset[]): string[] {
  const ids = new Set(faults.map((f) => f.id));
  return step.presetIds.filter((id) => !ids.has(id));
}

function LooseDemo({ faults, disabledReason }: { faults: FaultPreset[]; disabledReason: string | null }) {
  const { api, run } = useApp();
  return (
    <Popover
      label={
        <>
          <Icon name="box" size={14} /> Loose-article demo
        </>
      }
      width={340}
      disabled={!!disabledReason}
      title={disabledReason ?? undefined}
    >
      {(close) => (
        <div className="demo-steps">
          <div className="pop-h">QUICK SEQUENCE (IN ORDER)</div>
          {LOOSE_DEMO_STEPS.map((s) => {
            const missing = missingPresets(s, faults);
            return (
              <button
                key={s.key}
                type="button"
                className="btn demo-step"
                disabled={missing.length > 0}
                title={
                  missing.length
                    ? `Backend does not offer preset(s): ${missing.join(", ")}`
                    : s.presetIds.join(" + ")
                }
                onClick={() => {
                  close();
                  void run(s.label, async () => {
                    for (const id of s.presetIds) await api.injectFault({ preset_id: id });
                  });
                }}
              >
                {s.label}
                <span className="muted demo-src">
                  {missing.length
                    ? "unavailable"
                    : `${s.presetIds.length} preset${s.presetIds.length > 1 ? "s" : ""}`}
                </span>
              </button>
            );
          })}
          <p className="muted small">Resolve items with the loose-article actions in the decision panel.</p>
        </div>
      )}
    </Popover>
  );
}

function VideoMode({ inVideo, lastScenario }: { inVideo: boolean; lastScenario: string | null }) {
  const { api, run } = useApp();
  const [vision, setVision] = useState<VisionStatus | null>(null);
  const [visionErr, setVisionErr] = useState<string | null>(null);
  const [sample, setSample] = useState("");
  const [webcam, setWebcam] = useState("0");
  const [uploading, setUploading] = useState(false);
  const fileRef = useRef<HTMLInputElement>(null);

  const load = useCallback(async () => {
    try {
      const v = await api.visionStatus();
      setVision(v);
      setVisionErr(null);
      setSample((s) => s || v.samples[0] || "synthetic_station");
    } catch (e) {
      setVisionErr(errorText(e));
    }
  }, [api]);

  if (inVideo) {
    return (
      <button
        type="button"
        className="btn"
        onClick={() =>
          void run("Switch to simulator", () =>
            api.startRun({ mode: "SIMULATOR", ...(lastScenario ? { scenario_id: lastScenario } : {}) }),
          )
        }
      >
        <Icon name="sim" size={14} /> Simulator mode
      </button>
    );
  }
  const start = (source: string) =>
    run(`Start video ${source}`, () => api.startRun({ mode: "VIDEO", video_source: source }));

  return (
    <Popover
      label={
        <>
          <Icon name="video" size={14} /> Video mode
        </>
      }
      width={400}
      align="right"
    >
      {(close) => (
        <VideoModeBody
          onOpen={load}
          vision={vision}
          visionErr={visionErr}
          sample={sample}
          setSample={setSample}
          webcam={webcam}
          setWebcam={setWebcam}
          uploading={uploading}
          fileRef={fileRef}
          onStartSample={async () => {
            close();
            await start(sample.startsWith("sample:") ? sample : `sample:${sample}`);
          }}
          onStartWebcam={async () => {
            close();
            await start(`webcam:${webcam}`);
          }}
          onUpload={async (file) => {
            setUploading(true);
            try {
              const ok = await run(`Upload ${file.name}`, async () => {
                const { video_source } = await api.uploadVideo(file);
                await api.startRun({ mode: "VIDEO", video_source });
              });
              if (ok) close();
            } finally {
              setUploading(false);
            }
          }}
        />
      )}
    </Popover>
  );
}

function VideoModeBody(p: {
  onOpen(): void;
  vision: VisionStatus | null;
  visionErr: string | null;
  sample: string;
  setSample(s: string): void;
  webcam: string;
  setWebcam(s: string): void;
  uploading: boolean;
  fileRef: React.RefObject<HTMLInputElement | null>;
  onStartSample(): void;
  onStartWebcam(): void;
  onUpload(f: File): void;
}) {
  const { onOpen } = p;
  useEffect(() => {
    onOpen();
  }, [onOpen]);
  const v = p.vision;
  return (
    <div className="video-mode">
      <div className="pop-h">MODEL STATUS</div>
      {p.visionErr ? (
        <div className="fb-bad small">Vision status unavailable: {p.visionErr}</div>
      ) : !v ? (
        <div className="muted small">Checking…</div>
      ) : (
        <div className={`vision-status ${v.model_available ? "ok" : "bad"}`}>
          <strong>{v.model_available ? "Model available" : "Model NOT available"}</strong> — {v.model_name}{" "}
          {v.model_version} · pose {v.pose_available ? "available" : "unavailable (bbox fallback)"}
          {v.error && <div className="small">{v.error}</div>}
          {!v.model_available && v.setup_instructions && <pre className="setup">{v.setup_instructions}</pre>}
          {!v.model_available && (
            <div className="small">Without a model, video runs report model.health FAULT (by design).</div>
          )}
        </div>
      )}
      <div className="pop-h">SAMPLE CLIP</div>
      <div className="row">
        {v && v.samples.length > 0 ? (
          <select
            className="select"
            aria-label="Sample clip"
            value={p.sample}
            onChange={(e) => p.setSample(e.target.value)}
          >
            {v.samples.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
        ) : (
          <input
            className="input"
            aria-label="Sample name"
            placeholder="sample name (e.g. station_demo)"
            value={p.sample}
            onChange={(e) => p.setSample(e.target.value)}
          />
        )}
        <button type="button" className="btn btn-sm" disabled={!p.sample.trim()} onClick={p.onStartSample}>
          Start
        </button>
      </div>
      <div className="pop-h">UPLOAD FILE</div>
      <div className="row">
        <input
          ref={p.fileRef}
          type="file"
          accept="video/*"
          className="input-file"
          aria-label="Video file to upload"
          disabled={p.uploading}
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) p.onUpload(f);
          }}
        />
        {p.uploading && <span className="muted small">Uploading…</span>}
      </div>
      <div className="pop-h">WEBCAM</div>
      <div className="row">
        <input
          className="input input-narrow"
          aria-label="Webcam index"
          inputMode="numeric"
          value={p.webcam}
          onChange={(e) => p.setWebcam(e.target.value.replace(/\D/g, ""))}
        />
        <button type="button" className="btn btn-sm" disabled={!p.webcam} onClick={p.onStartWebcam}>
          Start webcam
        </button>
      </div>
    </div>
  );
}

export function ExportArea({ runId }: { runId: string | null }) {
  const { api } = useApp();
  const [verify, setVerify] = useState<VerifyResult | null>(null);
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    if (!runId) return;
    let cancelled = false;
    const go = async () => {
      try {
        const r = await api.verify(runId);
        if (!cancelled) {
          setVerify(r);
          setErr(null);
        }
      } catch (e) {
        if (!cancelled) setErr(errorText(e));
      }
    };
    void go();
    const t = setInterval(go, 10_000);
    return () => {
      cancelled = true;
      clearInterval(t);
    };
  }, [api, runId]);

  const badge = err ? (
    <span className="chain-badge chain-unk" title={err}>
      <Icon name="chain" size={13} /> CHAIN ?
    </span>
  ) : verify?.valid === true ? (
    <span className="chain-badge chain-ok" title={verify.message || "Hash chain verified"}>
      <Icon name="chain" size={13} /> CHAIN VERIFIED{verify.events != null ? ` · ${verify.events}` : ""}
    </span>
  ) : verify?.valid === false ? (
    <span className="chain-badge chain-bad" title={verify.message || verify.problems.join(" ")}>
      <Icon name="chain" size={13} /> CHAIN {verify.gaps.length > 0 ? "INCOMPLETE" : "BROKEN"}
    </span>
  ) : verify && verify.status === "disabled" ? (
    <span
      className="chain-badge chain-unk"
      title={verify.message || "Hash chaining is disabled in this configuration"}
    >
      <Icon name="chain" size={13} /> CHAIN NOT VERIFIED (disabled)
    </span>
  ) : verify ? (
    <span className="chain-badge chain-unk" title={verify.message || "Chain not verified"}>
      <Icon name="chain" size={13} /> CHAIN NOT VERIFIED
    </span>
  ) : (
    <span className="chain-badge chain-unk">
      <Icon name="chain" size={13} /> CHAIN …
    </span>
  );

  if (!runId) {
    return (
      <div className="export">
        <button type="button" className="btn btn-sm" disabled title="No run">
          JSON
        </button>
        <button type="button" className="btn btn-sm" disabled title="No run">
          Report
        </button>
      </div>
    );
  }
  return (
    <div className="export">
      <a className="btn btn-sm" href={exportJsonUrl(runId)} target="_blank" rel="noreferrer" download>
        <Icon name="download" size={13} /> JSON
      </a>
      <a className="btn btn-sm" href={reportHtmlUrl(runId)} target="_blank" rel="noreferrer">
        <Icon name="file" size={13} /> Report
      </a>
      {badge}
    </div>
  );
}

/** Presenter-only controls (scenario, playback, fault injection, video). Not operator controls. */
export function DemoBar() {
  const { api, catalog, run } = useApp();
  const live = useAppState((s) => s.live);
  const runId = useAppState((s) => s.runId);
  const [lastScenario, setLastScenario] = useState<string | null>(null);
  const switching = useSwitching();
  useEffect(() => {
    if (live?.scenario_id) setLastScenario(live.scenario_id);
  }, [live?.scenario_id]);

  const noRun = !live ? "No active run" : null;
  const isSim = live?.mode === "SIMULATOR";
  const simOnly = noRun ?? (isSim ? null : "Simulator mode only");
  const paused = live?.paused ?? false;
  const speed = live?.speed ?? 1;
  const active = useMemo(() => live?.active_faults ?? [], [live?.active_faults]);

  return (
    <div className="demo-bar" id="demo-bar" role="toolbar" aria-label="Demo controls">
      <span className="demo-tag" aria-hidden>
        Demo
      </span>
      <ScenarioPicker scenarios={catalog.scenarios} current={live?.scenario_id ?? null} />
      <div className="cb-group" role="group" aria-label="Playback">
        <button
          type="button"
          className="btn"
          disabled={!!noRun}
          title={noRun ?? undefined}
          onClick={() => void run(paused ? "Play" : "Pause", () => api.control(paused ? "play" : "pause"))}
          aria-label={paused ? "Play" : "Pause"}
        >
          <Icon name={paused ? "play" : "pause"} size={14} /> {paused ? "Play" : "Pause"}
        </button>
        <div className="seg" role="radiogroup" aria-label="Speed">
          {SPEEDS.map((s) => (
            <button
              key={s}
              type="button"
              role="radio"
              aria-checked={speed === s}
              className={`seg-btn ${speed === s ? "seg-on" : ""}`}
              disabled={!!noRun}
              onClick={() => void run(`Speed ${s}×`, () => api.control("speed", s))}
            >
              {s}×
            </button>
          ))}
        </div>
        <button
          type="button"
          className="btn"
          disabled={!!noRun}
          onClick={async () => {
            beginSwitch("reset", "Reset", runId);
            resolveSwitch(await run("Reset", () => api.control("reset")));
          }}
          aria-label="Reset scenario"
        >
          <Icon name="reset" size={14} /> Reset
        </button>
      </div>
      <div className="cb-group" role="group" aria-label="Faults">
        <FaultMenu faults={catalog.faults} active={active} disabledReason={simOnly} />
        <button
          type="button"
          className="btn"
          disabled={!!noRun || active.length === 0}
          title={active.length === 0 ? "No active faults" : undefined}
          onClick={() => void run("Clear faults", () => api.clearFaults())}
        >
          Clear faults
        </button>
      </div>
      <LooseDemo faults={catalog.faults} disabledReason={simOnly} />
      <VideoMode inVideo={live?.mode === "VIDEO"} lastScenario={lastScenario} />
      <div className="cb-spacer" />
      {switching && (
        <span className="cb-switching" role="status" aria-live="polite">
          <Icon name="hourglass" size={13} /> {switching.kind === "reset" ? "Resetting…" : "Switching scenario…"}
        </span>
      )}
    </div>
  );
}

/** Feeds every live snapshot to the scenario-switch latch (must run even when the demo bar is closed). */
export function useSwitchLatch() {
  const live = useAppState((s) => s.live);
  useEffect(() => {
    if (live) noteSnapshot(live.run_id);
  }, [live]);
}
