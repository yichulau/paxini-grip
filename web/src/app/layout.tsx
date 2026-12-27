import type { Metadata } from "next";
import React from "react";

export const metadata: Metadata = {
  title: "Paxini Grip · Web Worker Collector",
  description:
    "Browser-based Web Serial data collector for PaXini GEN4 tactile gloves.",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body style={{ margin: 0, background: "#ffffff", color: "#0f172a" }}>
        {children}
      </body>
    </html>
  );
}
