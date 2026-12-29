import { Icon } from "../Icon";
import type { SeatProblem } from "./calibration";

/** What to do after a download. The launcher reads the newest seats.json in the Downloads folder. */
export const NEXT_STEP =
  "seats.json was downloaded. Press Ctrl+C where you started the app, then run: " +
  "scripts/run_bench.sh --seats (Windows: run_bench.ps1 with --seats)";

export const STARTED_OVER =
  "Not saved: the demo or its camera was started again. These are the seats in use now. Draw them again.";

/**
 * The seat editor's buttons. While a seat has a shape the launcher would refuse, it says which and why, and
 * the download is switched off: otherwise the refusal only comes after stopping and starting the app.
 * Without onCopyYaml there is no Copy YAML button: the bench launcher writes its own config, so there the
 * YAML is of no use and its advice to paste it is wrong.
 */
export function SeatEditBar({
  problem,
  downloaded,
  startedOver = false,
  onCopyYaml,
  onDownload,
  onReset,
  onDone,
}: {
  problem: SeatProblem | null;
  /** The seats on screen are the ones that were downloaded last. */
  downloaded: boolean;
  /** The drawing was for another start or picture, so it was not saved and begins again. */
  startedOver?: boolean;
  onCopyYaml?: () => void;
  onDownload(): void;
  onReset(): void;
  onDone(): void;
}) {
  return (
    <>
      {problem ? (
        <span className="lcv-edit-hint lcv-edit-problem" role="alert" id="lcv-seat-problem" title={problem.text}>
          <Icon name="warn" size={13} /> {problem.text}
        </span>
      ) : startedOver ? (
        <span className="lcv-edit-hint lcv-edit-problem" role="alert" title={STARTED_OVER}>
          <Icon name="warn" size={13} /> {STARTED_OVER}
        </span>
      ) : downloaded ? (
        <span className="lcv-edit-hint lcv-edit-next" role="status" title={NEXT_STEP}>
          <Icon name="check" size={13} /> {NEXT_STEP}
        </span>
      ) : (
        <span className="lcv-edit-hint">
          <Icon name="zone" size={13} /> Editing seat zones — drag a vertex, or focus one and use the arrow keys.
          Not saved to the backend.
        </span>
      )}
      <span className="sv-spacer" />
      {onCopyYaml && (
        <button type="button" className="btn btn-xs" onClick={onCopyYaml}>
          <Icon name="file" size={13} /> Copy YAML
        </button>
      )}
      <button
        type="button"
        className="btn btn-xs"
        onClick={onDownload}
        disabled={problem !== null}
        aria-describedby={problem ? "lcv-seat-problem" : undefined}
        title={problem ? "Fix the seat first" : "Then start the bench again with --seats"}
      >
        <Icon name="file" size={13} /> Download seats.json
      </button>
      <button type="button" className="btn btn-xs btn-quiet" onClick={onReset}>
        Reset
      </button>
      <button type="button" className="btn btn-xs btn-on" onClick={onDone}>
        Done
      </button>
    </>
  );
}
