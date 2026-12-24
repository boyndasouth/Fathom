import type { ColumnProfile, ColumnType } from "../data/profile";
import { useStore } from "../state/store";
import InfoTip from "./InfoTip";
import RunDetails from "./RunDetails";

const TYPE_LABEL: Record<ColumnType, string> = {
  number: "Number",
  text: "Text",
  boolean: "Yes/No",
  date: "Date",
};

function fmt(v: string | number | null): string {
  if (v === null) return "—";
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString("en-US") : v.toPrecision(4);
  return v;
}

function fmtPct(p: number): string {
  if (p === 0) return "0%";
  if (p < 0.1) return "<0.1%";
  return `${p.toFixed(1)}%`;
}

function Row({ c, isTarget }: { c: ColumnProfile; isTarget: boolean }) {
  return (
    <tr className={isTarget ? "is-target" : undefined}>
      <th scope="row">
        {c.name}
        {isTarget && <span className="badge">target</span>}
      </th>
      <td>{TYPE_LABEL[c.type]}</td>
      <td className={c.missingPct > 0 ? "num warn" : "num"}>{fmtPct(c.missingPct)}</td>
      <td className="num">{c.unique.toLocaleString("en-US")}</td>
      <td className="num">{fmt(c.min)}</td>
      <td className="num">{fmt(c.max)}</td>
      <td className="samples">{c.samples.join(", ") || "—"}</td>
    </tr>
  );
}

export default function ColumnTable() {
  const profile = useStore((s) => s.profile);
  const file = useStore((s) => s.file);
  const target = useStore((s) => s.targetColumn);
  if (!profile || !file) return null;

  return (
    <section>
      <h2>
        {profile.sampled ? (
          <>Sample of {profile.rows.toLocaleString("en-US")} rows</>
        ) : (
          <>{profile.rows.toLocaleString("en-US")} rows</>
        )}{" "}
        × {profile.columns.length} columns <span className="filename">{file.name}</span>
      </h2>
      <div className="table-wrap">
        <table className="columns">
          <thead>
            <tr>
              <th scope="col">Column</th>
              <th scope="col">Type</th>
              <th scope="col">
                Missing <InfoTip label="About Missing">The share of rows with no value in this column.</InfoTip>
              </th>
              <th scope="col">Distinct values</th>
              <th scope="col">
                Min <InfoTip label="About Min">The smallest value (numbers and dates only).</InfoTip>
              </th>
              <th scope="col">
                Max <InfoTip label="About Max">The largest value (numbers and dates only).</InfoTip>
              </th>
              <th scope="col">Examples</th>
            </tr>
          </thead>
          <tbody>
            {profile.columns.map((c) => (
              <Row key={c.name} c={c} isTarget={c.name === target} />
            ))}
          </tbody>
        </table>
      </div>
      <RunDetails>
        Opened and profiled in {(file.loadMs / 1000).toFixed(2)} s · last profile took {(profile.ms / 1000).toFixed(2)} s
      </RunDetails>
    </section>
  );
}
