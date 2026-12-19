// SPDX-License-Identifier: MIT
import { ButtonItem, DropdownItem, Navigation, PanelSection, PanelSectionRow, ToggleField } from "@decky/ui";
import { call } from "@decky/api";
import React, { useCallback, useEffect, useState } from "react";
import { DevTelemetryDrawer, isFlagEnabled, PluginSettings } from "./DevTelemetryDrawer";
import { STUDIO_ROUTE } from "./StudioPage";

const FPS_CAP_OPTIONS = [0, 30, 40, 45, 60, 90, 120].map((cap) => ({
  data: cap,
  label: cap === 0 ? "Uncapped (0)" : `${cap} FPS`,
}));

const DISPLAY_MODE_OPTIONS = [
  { data: "auto", label: "Auto" },
  { data: "handheld", label: "Handheld (800p)" },
  { data: "docked", label: "Docked (1080p)" },
];

export interface RunnerStatus {
  running: boolean;
  title_id: string | null;
  fps: number;
  refresh_hz: number;
  docked: boolean;
  split_joycon: boolean;
  audio_latency_ms: number;
  swap_ab_glyphs?: boolean;
  drs_locked?: boolean;
  fsr31_fg?: boolean;
  r5_turbo?: number;
  developer_mode?: boolean;
  telemetry_mode?: number;
  device_profile?: string;
  max_refresh_hz?: number;
  target_fps_cap?: number;
  vrr_supported?: boolean;
  dynamic_fps_limiter?: boolean;
  hdr_supported?: boolean;
  apu_watts?: number;
  temp_c?: number;
  battery_pct?: number;
  battery_charging?: boolean;
  gpu_mhz?: number;
  cpu_mhz?: number;
  haptics_enabled?: boolean;
}

export const SimpleGameDrawer: React.FC = () => {
  const [status, setStatus] = useState<RunnerStatus>({
    running: false,
    title_id: null,
    fps: 0,
    refresh_hz: 60,
    docked: false,
    split_joycon: false,
    audio_latency_ms: 15,
    swap_ab_glyphs: false,
    drs_locked: true,
    fsr31_fg: false,
    r5_turbo: 1,
    developer_mode: false,
    telemetry_mode: 0,
    device_profile: "SteamOS / Linux",
    max_refresh_hz: 60,
    target_fps_cap: 60,
    vrr_supported: false,
    dynamic_fps_limiter: false,
    hdr_supported: false,
    apu_watts: 0,
    temp_c: 0,
    battery_pct: -1,
    battery_charging: false,
    gpu_mhz: 0,
    cpu_mhz: 0,
    haptics_enabled: true,
  });

  const [settings, setSettings] = useState<PluginSettings>({
    enable_compute: false,
    zero_copy: false,
    crash_trace: false,
    force_docked: "auto",
  });

  const refreshStatus = useCallback(() => {
    call<[], RunnerStatus>("get_runner_status")
      .then((res) => {
        if (res) setStatus(res);
      })
      .catch(() => {});
  }, []);

  const refreshSettings = useCallback(() => {
    call<[], PluginSettings>("get_plugin_settings")
      .then((res) => {
        if (res) setSettings((prev) => ({ ...prev, ...res }));
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    refreshStatus();
    refreshSettings();
  }, [refreshStatus, refreshSettings]);

  // Poll live telemetry at 1 Hz only while mounted and Developer Mode is enabled.
  useEffect(() => {
    if (!status.developer_mode) return;
    const id = window.setInterval(() => {
      refreshStatus();
    }, 1000);
    return () => {
      window.clearInterval(id);
    };
  }, [status.developer_mode, refreshStatus]);

  const setRuntimeFlag = (key: "enable_compute" | "zero_copy" | "crash_trace" | "force_docked", value: boolean | string) => {
    setSettings((prev) => ({ ...prev, [key]: value }));
    call<[string, boolean | string], boolean>("set_runtime_flag", key, value)
      .then(refreshStatus)
      .catch(() => {});
  };

  const profileLabel = status.device_profile ?? "SteamOS / Linux";
  const maxRefreshHz = status.max_refresh_hz ?? 60;
  const targetFpsCap = status.target_fps_cap ?? 60;
  const fpsCapLabel = targetFpsCap === 0 ? "Uncapped" : `${targetFpsCap} FPS`;
  const forceDocked =
    settings.force_docked === "1"
      ? "docked"
      : settings.force_docked === "0"
        ? "handheld"
        : settings.force_docked ?? "auto";
  const displayModeLabel =
    DISPLAY_MODE_OPTIONS.find((opt) => opt.data === forceDocked)?.label ?? "Auto";

  return (
    <>
      <PanelSection title="RecompDeck">
        {status.running ? (
          <>
            <PanelSectionRow>
              <div>
                Active: <strong>{status.title_id}</strong> ({status.fps.toFixed(1)} FPS @ {status.refresh_hz}Hz
                {status.docked ? ", 1080p Docked" : ", 800p Handheld"})
              </div>
            </PanelSectionRow>
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                onClick={() => {
                  call<[], boolean>("stop_game")
                    .then(refreshStatus)
                    .catch(() => {});
                }}
              >
                Stop Game
              </ButtonItem>
            </PanelSectionRow>
            {status.refresh_hz < 60 && (
              <PanelSectionRow>
                <div style={{ color: "#f5b041", fontSize: "12px" }}>
                  Warning: {status.refresh_hz}Hz Gamescope refresh may slow fixed-60FPS physics titles.
                </div>
              </PanelSectionRow>
            )}
            <PanelSectionRow>
              <div style={{ fontSize: "12px", opacity: 0.9 }}>
                <strong>{profileLabel}</strong> - {status.refresh_hz}Hz / {maxRefreshHz}Hz - FPS Cap:{" "}
                {fpsCapLabel} - VRR: {status.vrr_supported ? "On" : "Off"} - HDR:{" "}
                {status.hdr_supported ? "On" : "Off"}
                {status.dynamic_fps_limiter ? " - Dyn" : ""}
              </div>
            </PanelSectionRow>
            <PanelSectionRow>
              <div style={{ fontSize: "12px", opacity: 0.85 }}>
                Haptics: {status.haptics_enabled === false ? "Off" : "Dual-LRA Ready"} - Audio:{" "}
                {status.audio_latency_ms}ms
              </div>
            </PanelSectionRow>
            <PanelSectionRow>
              <DropdownItem
                label="FPS Cap"
                rgOptions={FPS_CAP_OPTIONS}
                selectedOption={targetFpsCap}
                strDefaultLabel={fpsCapLabel}
                onChange={(opt) => {
                  const nextCap = Number(opt.data);
                  setStatus((s) => ({ ...s, target_fps_cap: nextCap }));
                  call<[number], boolean>("set_fps_cap", nextCap)
                    .then(refreshStatus)
                    .catch(() => {});
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <DropdownItem
                label="Display Mode"
                rgOptions={DISPLAY_MODE_OPTIONS}
                selectedOption={forceDocked}
                strDefaultLabel={displayModeLabel}
                onChange={(opt) => {
                  setRuntimeFlag("force_docked", String(opt.data));
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ButtonItem
                layout="below"
                onClick={() => {
                  call<[], boolean>("sync_gamescope_perf")
                    .then(refreshStatus)
                    .catch(() => {});
                }}
              >
                Sync Gamescope
              </ButtonItem>
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Split Joy-Con Mode"
                checked={status.split_joycon}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, split_joycon: val }));
                  call<[boolean], boolean>("set_split_joycon", val).catch(() => {});
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Swap A/B Button Glyphs"
                checked={Boolean(status.swap_ab_glyphs)}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, swap_ab_glyphs: val }));
                  call<[boolean], boolean>("set_swap_ab_glyphs", val).catch(() => {});
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Low-Latency Audio (15ms)"
                checked={status.audio_latency_ms <= 15}
                onChange={(val) => {
                  const ms = val ? 15 : 40;
                  setStatus((s) => ({ ...s, audio_latency_ms: ms }));
                  call<[number], boolean>("set_audio_latency", ms).catch(() => {});
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Lock Internal DRS (100%)"
                checked={status.drs_locked !== false}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, drs_locked: val }));
                  call<[boolean], boolean>("set_drs_lock", val).catch(() => {});
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Vulkan FSR 3.1 Frame Gen"
                checked={Boolean(status.fsr31_fg)}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, fsr31_fg: val }));
                  call<[boolean], boolean>("set_fsr31_fg", val).catch(() => {});
                }}
              />
            </PanelSectionRow>
          </>
        ) : (
          <PanelSectionRow>
            <div style={{ opacity: 0.75 }}>No RecompDeck game currently running.</div>
          </PanelSectionRow>
        )}

        <PanelSectionRow>
          <ToggleField
            label="Developer Mode"
            checked={Boolean(status.developer_mode)}
            onChange={(val) => {
              setStatus((s) => ({ ...s, developer_mode: val, telemetry_mode: val ? s.telemetry_mode : 0 }));
              call<[boolean], boolean>("set_developer_mode", val).catch(() => {});
            }}
          />
        </PanelSectionRow>
      </PanelSection>

      {status.developer_mode && (
        <>
          <PanelSection title="Developer Tools">
            <PanelSectionRow>
              <ButtonItem layout="below" onClick={() => Navigation.Navigate(STUDIO_ROUTE)}>
                Open RecompDeck Studio
              </ButtonItem>
            </PanelSectionRow>
          </PanelSection>

          {status.running && (
            <PanelSection title="Performance Telemetry">
              <PanelSectionRow>
                <div style={{ fontSize: "12px", fontFamily: "monospace", opacity: 0.9 }}>
                  {`${status.fps.toFixed(1)} FPS | ${(status.apu_watts ?? 0).toFixed(1)} W | ${(status.temp_c ?? 0).toFixed(0)} °C | ${
                    (status.battery_pct ?? -1) >= 0
                      ? `${status.battery_pct}%${status.battery_charging ? "+" : ""}`
                      : "AC"
                  }`}
                </div>
              </PanelSectionRow>
              {((status.gpu_mhz ?? 0) > 0 || (status.cpu_mhz ?? 0) > 0) && (
                <PanelSectionRow>
                  <div style={{ fontSize: "11px", opacity: 0.75 }}>
                    {`GPU ${status.gpu_mhz ?? 0} MHz - CPU ${status.cpu_mhz ?? 0} MHz`}
                  </div>
                </PanelSectionRow>
              )}
            </PanelSection>
          )}
          <DevTelemetryDrawer
            telemetryMode={status.telemetry_mode ?? 0}
            onChangeMode={(nextMode) => setStatus((s) => ({ ...s, telemetry_mode: nextMode }))}
            enableCompute={isFlagEnabled(settings.enable_compute)}
            zeroCopy={isFlagEnabled(settings.zero_copy)}
            crashTrace={isFlagEnabled(settings.crash_trace)}
            onToggleFlag={(key, val) => setRuntimeFlag(key, val)}
          />
        </>
      )}
    </>
  );
};
