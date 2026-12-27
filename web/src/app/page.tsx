"use client";

import dynamic from "next/dynamic";
import React from "react";

const RerunWorkerShell = dynamic(
  () => import("@/components/RerunWorkerShell").then((m) => m.RerunWorkerShell),
  {
    ssr: false,
    loading: () => (
      <div className="rerun-boot" role="status" aria-live="polite">
        <span className="rerun-spinner" aria-hidden="true" />
        <span>Loading Rerun Worker Mode…</span>
      </div>
    ),
  },
);

export default function HomePage() {
  return <RerunWorkerShell />;
}
