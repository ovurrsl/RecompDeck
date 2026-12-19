// SPDX-License-Identifier: MIT
import React from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { SimpleGameDrawer, RunnerStatus } from "../../src/SimpleGameDrawer";
import { STUDIO_ROUTE } from "../../src/StudioPage";
import { recordedCallsFor, scriptCall } from "./doubles/decky-api";
import { navigatedTo } from "./doubles/decky-ui";

const IDLE_STATUS: RunnerStatus = {
  running: false,
  title_id: null,
  fps: 0,
  refresh_hz: 60,
  docked: false,
  split_joycon: false,
  audio_latency_ms: 15,
  developer_mode: false,
  telemetry_mode: 0,
};

const RUNNING_STATUS: RunnerStatus = {
  ...IDLE_STATUS,
  running: true,
  title_id: "TEST-TITLE-0001",
  fps: 59.9,
};

/** Let the mount-time RPC promises resolve and their state updates render. */
async function settle(): Promise<void> {
  await act(() => new Promise<void>((resolve) => setTimeout(resolve, 0)));
}

async function renderDrawer(): Promise<void> {
  render(<SimpleGameDrawer />);
  await settle();
}

describe("SimpleGameDrawer", () => {
  it("loads runner status and plugin settings on mount", async () => {
    scriptCall("get_runner_status", IDLE_STATUS);
    scriptCall("get_plugin_settings", {});

    await renderDrawer();

    expect(recordedCallsFor("get_runner_status")).toEqual([{ method: "get_runner_status", args: [] }]);
    expect(recordedCallsFor("get_plugin_settings")).toEqual([{ method: "get_plugin_settings", args: [] }]);
  });

  it("shows only the simple view and the Developer Mode toggle when idle with developer mode off", async () => {
    scriptCall("get_runner_status", IDLE_STATUS);
    scriptCall("get_plugin_settings", {});

    await renderDrawer();

    expect(screen.getByRole("region", { name: "RecompDeck" })).toBeTruthy();
    expect(screen.getByText("No RecompDeck game currently running.")).toBeTruthy();

    const switches = screen.getAllByRole("switch");
    expect(switches).toHaveLength(1);
    const devToggle = screen.getByRole("switch", { name: "Developer Mode" });
    expect((devToggle as HTMLInputElement).checked).toBe(false);

    expect(screen.queryAllByRole("button")).toHaveLength(0);
    expect(screen.queryAllByRole("combobox")).toHaveLength(0);
    expect(screen.getAllByRole("region").map((r) => r.getAttribute("aria-label"))).toEqual(["RecompDeck"]);

    // Developer-only panels are not mounted, so they issue no RPCs either.
    expect(recordedCallsFor("get_pipeline_cache_info")).toHaveLength(0);
  });

  it("toggling Developer Mode calls set_developer_mode and reveals the developer panels", async () => {
    scriptCall("get_runner_status", IDLE_STATUS);
    scriptCall("get_plugin_settings", {});
    scriptCall("set_developer_mode", true);

    await renderDrawer();

    fireEvent.click(screen.getByRole("switch", { name: "Developer Mode" }));
    await settle();

    expect(recordedCallsFor("set_developer_mode")).toEqual([{ method: "set_developer_mode", args: [true] }]);
    expect((screen.getByRole("switch", { name: "Developer Mode" }) as HTMLInputElement).checked).toBe(true);
    expect(screen.getByRole("region", { name: "Developer Tools" })).toBeTruthy();
    expect(screen.getByRole("region", { name: "Developer Telemetry" })).toBeTruthy();

    fireEvent.click(screen.getByRole("button", { name: "Open RecompDeck Studio" }));
    expect(navigatedTo).toEqual([STUDIO_ROUTE]);

    fireEvent.click(screen.getByRole("switch", { name: "Developer Mode" }));
    await settle();

    expect(recordedCallsFor("set_developer_mode").map((c) => c.args)).toEqual([[true], [false]]);
    expect(screen.queryByRole("region", { name: "Developer Tools" })).toBeNull();
    expect(screen.queryByRole("region", { name: "Developer Telemetry" })).toBeNull();
  });

  it("shows the Stop Game control for a running game and calls stop_game", async () => {
    let running = true;
    scriptCall("get_runner_status", () => (running ? RUNNING_STATUS : IDLE_STATUS));
    scriptCall("get_plugin_settings", {});
    scriptCall("stop_game", () => {
      running = false;
      return true;
    });

    await renderDrawer();

    expect(screen.getByText("TEST-TITLE-0001")).toBeTruthy();
    expect(screen.queryByText("No RecompDeck game currently running.")).toBeNull();

    fireEvent.click(screen.getByRole("button", { name: "Stop Game" }));
    await settle();

    expect(recordedCallsFor("stop_game")).toEqual([{ method: "stop_game", args: [] }]);
    // The drawer refreshes the runner status after stopping and falls back to the idle view.
    expect(recordedCallsFor("get_runner_status")).toHaveLength(2);
    expect(screen.queryByRole("button", { name: "Stop Game" })).toBeNull();
    expect(screen.getByText("No RecompDeck game currently running.")).toBeTruthy();
  });
});
