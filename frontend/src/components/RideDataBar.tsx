/** Counts under the picture: who sits there now, how often the ride ran. Display only, nothing about one person. */
import type { RideData } from "../lib/contracts";

/** "3", or "3 to 5" when the app is not sure about two seats: never quietly the low number. */
export const upTo = (sure: number, unsure: number) => (unsure > 0 ? `${sure} to ${sure + unsure}` : `${sure}`);

export function RideDataBar({ data }: { data: RideData }) {
  const last =
    data.last_people === null
      ? null
      : `${data.last_people} on the last ride${data.last_seconds === null ? "" : `, ${Math.round(data.last_seconds)} s`}`;
  return (
    <section className="ride-data" aria-label="Ride data">
      <span>
        People seated now{" "}
        <b className="tnum">
          {data.people_now === null ? "can't tell" : `${upTo(data.people_now, data.seats_unsure)} of ${data.seats}`}
        </b>
      </span>
      <span>
        Rides sent off <b className="tnum">{data.rides}</b>
      </span>
      <span>
        People carried <b className="tnum">{upTo(data.people_total, data.unsure_total)}</b>
      </span>
      {last && <span>{last}</span>}
      {data.source !== "camera" && <span className="ride-practice">Practice: {data.source}</span>}
      {data.not_saved > 0 && (
        <span className="ride-lost" role="alert">
          {data.not_saved === 1 ? "1 ride is" : `${data.not_saved} rides are`} missing in the file
        </span>
      )}
      <span className="ride-links">
        <a href="api/rides/report.html" target="_blank" rel="noreferrer">
          Ride report
        </a>
        <a href="api/rides.csv" download>
          Download ride data
        </a>
      </span>
    </section>
  );
}
