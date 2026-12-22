// M10a: shown instead of a stage that doesn't support regression yet (Explore, Take it home).
import type { HoldingStage } from "../data/task";
import { holdingFor } from "../data/task";

export default function RegressionHolding({ stage }: { stage: HoldingStage }) {
  const hold = holdingFor(stage, "regression")!;
  return (
    <div className="notice regression-holding" role="note">
      <p>
        <strong>{hold.message}</strong>
      </p>
      <p>What already works for a number target:</p>
      <ul>
        {hold.works.map((w) => (
          <li key={w}>{w}</li>
        ))}
      </ul>
    </div>
  );
}
