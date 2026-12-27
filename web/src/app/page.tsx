"use client";

import dynamic from "next/dynamic";
import React from "react";

const RerunWorkerShell = dynamic(
  () => import("@/components/RerunWorkerShell").then((m) => m.RerunWorkerShell),
  {
    ssr: false,
    loading: () => (
      <div className="rerun-boot">
        <span>Loading Rerun Worker Mode…</span>
      </div>
    ),
  },
);

export default function HomePage() {
  return <RerunWorkerShell />;
}
