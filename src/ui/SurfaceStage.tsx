// M13b: the first stage. Everything while a file and target are being chosen; one line once the user moves on.
import { useEffect, useRef } from "react";
import { useStore } from "../state/store";
import ColumnTable from "./ColumnTable";
import Dropzone from "./Dropzone";
import SizeWarning from "./SizeWarning";
import { changeWarning, surfaceLine } from "./stageLines";
import { useStages, useSurfaceCollapsed } from "./stageState";
import TargetPicker from "./TargetPicker";
import TargetWarnings from "./TargetWarnings";

export default function SurfaceStage() {
  const collapsed = useSurfaceCollapsed();
  const editing = useStages((s) => s.editing);
  const setEditing = useStages((s) => s.setEditing);
  const file = useStore((s) => s.file);
  const profile = useStore((s) => s.profile);
  const target = useStore((s) => s.targetColumn);
  const task = useStore((s) => s.taskType);
  const seed = useStore((s) => s.seed);
  const busy = useStore((s) => s.busy);
  const error = useStore((s) => s.error);
  const checks = useStore((s) => s.preflight.kind !== "idle");
  const models = useStore((s) => s.search.kind !== "idle");
  const changeBtn = useRef<HTMLButtonElement>(null);
  const closeBtn = useRef<HTMLButtonElement>(null);
  // "Change" and "Close" replace each other: keep the keyboard where the user was.
  const moved = useRef(false);
  useEffect(() => {
    if (moved.current) (collapsed ? changeBtn : closeBtn).current?.focus();
    moved.current = false;
  }, [collapsed]);
  const toggle = (on: boolean) => {
    moved.current = true;
    setEditing(on);
  };

  const messages = (
    <>
      {busy && (
        <p className="busy" role="status">
          {busy}
        </p>
      )}
      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}
    </>
  );

  if (collapsed && file && profile && target && task) {
    return (
      <>
        <p className="surface-line">
          <span>
            {surfaceLine({ fileName: file.name, rows: file.rows, target, task, sample: profile.sampled ? { rows: profile.rows, seed } : undefined })}
          </span>
          <button type="button" ref={changeBtn} onClick={() => toggle(true)}>
            Change
          </button>
        </p>
        {messages}
        {/* The "this file is large" warning stays; the sample's own note is in the line above. */}
        {!profile.sampled && <SizeWarning />}
        <TargetWarnings />
      </>
    );
  }
  const warning = changeWarning({ checks, models });
  return (
    <>
      {editing && file && (
        <p className="notice notice-warn change-note">
          {warning}{" "}
          <button type="button" ref={closeBtn} onClick={() => toggle(false)}>
            Keep as is
          </button>
        </p>
      )}
      <Dropzone />
      {messages}
      <SizeWarning />
      <TargetPicker />
      <ColumnTable />
    </>
  );
}
