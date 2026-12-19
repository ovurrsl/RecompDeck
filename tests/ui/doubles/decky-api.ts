// SPDX-License-Identifier: MIT
// Test double for @decky/api. Every backend call is recorded and answered from a
// per-test script, so UI tests can assert which RPCs ran and with which arguments.

export interface RecordedCall {
  method: string;
  args: unknown[];
}

type Responder = (...args: any[]) => unknown;

const recordedCalls: RecordedCall[] = [];
const responders = new Map<string, Responder>();

/** Answer `method` with a fixed value, or compute the answer from the call arguments. */
export function scriptCall(method: string, result: unknown): void {
  responders.set(method, typeof result === "function" ? (result as Responder) : () => result);
}

/** All calls recorded since the last reset, optionally only those for one method. */
export function recordedCallsFor(method?: string): RecordedCall[] {
  return method === undefined ? [...recordedCalls] : recordedCalls.filter((c) => c.method === method);
}

export const toasts: unknown[] = [];
export const routes = new Map<string, unknown>();

export function resetDeckyApi(): void {
  recordedCalls.length = 0;
  responders.clear();
  toasts.length = 0;
  routes.clear();
}

/** Unscripted methods resolve to undefined, which the UI treats as "no data". */
export async function call<Args extends unknown[] = [], Result = unknown>(
  method: string,
  ...args: Args
): Promise<Result> {
  recordedCalls.push({ method, args });
  const responder = responders.get(method);
  return (responder ? await responder(...args) : undefined) as Result;
}

export const toaster = {
  toast(toast: unknown): void {
    toasts.push(toast);
  },
};

export const routerHook = {
  addRoute(path: string, component: unknown): void {
    routes.set(path, component);
  },
  removeRoute(path: string): void {
    routes.delete(path);
  },
};

export function definePlugin<T>(factory: () => T): () => T {
  return factory;
}
