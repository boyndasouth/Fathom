// M12: "Trained in TensorFlow.js; shown via an identical scikit-learn copy (matches within …)", shown wherever
// the neural network's boundaries, explanations, export or test-a-row results appear. Nothing for other models.
import { engineNoteFor } from "../data/leaderboard";
import { useStore } from "../state/store";

export default function EngineNote({ modelId }: { modelId: string | null | undefined }) {
  const note = useStore((s) => (s.search.kind === "done" ? engineNoteFor(modelId, s.search.payload.results) : null));
  return note ? <p className="hint engine-note">{note}</p> : null;
}
