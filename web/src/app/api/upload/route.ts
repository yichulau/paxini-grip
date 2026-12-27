import { NextResponse } from "next/server";
import { handleUploadRequest } from "@/lib/server/uploadHandler";

export const runtime = "nodejs";
export const maxDuration = 60;

export async function POST(request: Request) {
  const result = await handleUploadRequest(request);
  return NextResponse.json(result.body, {
    status: result.status,
    headers: {
      "Cache-Control": "no-store",
    },
  });
}
