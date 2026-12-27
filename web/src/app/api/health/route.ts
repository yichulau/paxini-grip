import { NextResponse } from "next/server";
import { handleHealthRequest } from "@/lib/server/uploadHandler";

export const runtime = "nodejs";

export async function GET() {
  const result = handleHealthRequest();
  return NextResponse.json(result.body, {
    status: result.status,
    headers: {
      "Cache-Control": "no-store",
    },
  });
}
