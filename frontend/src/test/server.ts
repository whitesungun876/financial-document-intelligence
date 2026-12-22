import { vi } from "vitest";

export interface Call {
  method: string;
  path: string;
  body: unknown;
}

type Reply = object | ((call: Call) => object);

/** Answers fetch from a table such as {"GET /api/cases": []}. A Response is passed on as it is. */
export function mockServer(routes: Record<string, Reply>): Call[] {
  const calls: Call[] = [];
  vi.stubGlobal("fetch", (path: string, init: RequestInit = {}) => {
    const method = init.method ?? "GET";
    const body: unknown = typeof init.body === "string" ? JSON.parse(init.body) : init.body;
    const call = { method, path, body };
    calls.push(call);
    const route = routes[`${method} ${path}`];
    if (!route) return Promise.reject(new Error(`Unexpected request: ${method} ${path}`));
    const reply = typeof route === "function" ? (route as (call: Call) => object)(call) : route;
    return Promise.resolve(reply instanceof Response ? reply : Response.json(reply));
  });
  return calls;
}

export function failure(status: number, detail: unknown): Response {
  return Response.json({ detail }, { status });
}
