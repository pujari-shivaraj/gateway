import { check, fail } from "k6";
import http from "k6/http";
import { Trend } from "k6/metrics";

const GATEWAY_URL = (__ENV.GATEWAY_URL || "http://localhost:8000").replace(/\/+$/, "");
const API_KEY = (__ENV.TOMATO_API_KEY || "").trim();
const VUS = Number(__ENV.VUS || 50);
const DURATION = __ENV.DURATION || "2m";
const CACHE_MODE = __ENV.CACHE_MODE || "off";

const ttfbMs = new Trend("tomato_ttfb_ms", true);
const totalMs = new Trend("tomato_total_ms", true);

export const options = {
  vus: VUS,
  duration: DURATION,
  thresholds: {
    http_req_failed: ["rate<0.01"],
    checks: ["rate>0.99"],
  },
};

export function setup() {
  if (!API_KEY) {
    fail("TOMATO_API_KEY env var is required (e.g. k6 run -e TOMATO_API_KEY=tmt_... loadtest/stream.js)");
  }
  return { endpoint: `${GATEWAY_URL}/v1/chat/completions` };
}

export default function (data) {
  const headers = {
    Authorization: `Bearer ${API_KEY}`,
    "Content-Type": "application/json",
  };
  if (CACHE_MODE === "off") {
    headers["X-Tomato-Cache"] = "off";
  }

  const payload = JSON.stringify({
    model: "auto",
    stream: true,
    stream_options: { include_usage: true },
    messages: [
      {
        role: "user",
        content: `Load test stream ping vu=${__VU} iter=${__ITER}`,
      },
    ],
  });

  const res = http.post(data.endpoint, payload, { headers, timeout: "60s" });

  ttfbMs.add(res.timings.waiting);
  totalMs.add(res.timings.duration);

  check(res, {
    "status is 200": (r) => r.status === 200,
    "stream ends with [DONE]": (r) => typeof r.body === "string" && r.body.includes("data: [DONE]"),
  });
}
