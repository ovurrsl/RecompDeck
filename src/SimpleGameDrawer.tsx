// SPDX-License-Identifier: MIT
import { ButtonItem, Navigation, PanelSection, PanelSectionRow, ToggleField } from "@decky/ui";
import { call } from "@decky/api";
import React, { useEffect, useState } from "react";
import { DevTelemetryDrawer } from "./DevTelemetryDrawer";
import { STUDIO_ROUTE } from "./StudioPage";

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
  });

  useEffect(() => {
    call<[], RunnerStatus>("get_runner_status")
      .then(setStatus)
      .catch(() => {});
  }, []);

  return (
    <>
      <PanelSection title="RecompDeck">
        <PanelSectionRow>
          <ButtonItem layout="below" onClick={() => Navigation.Navigate(STUDIO_ROUTE)}>
            Open RecompDeck Studio
          </ButtonItem>
        </PanelSectionRow>

        {status.running ? (
          <>
            <PanelSectionRow>
              <div>
                Active: <strong>{status.title_id}</strong> ({status.fps.toFixed(1)} FPS @ {status.refresh_hz}Hz
                {status.docked ? ", 1080p Docked" : ", 800p Handheld"})
              </div>
            </PanelSectionRow>
            {status.refresh_hz < 60 && (
              <PanelSectionRow>
                <div style={{ color: "#f5b041", fontSize: "12px" }}>
                  Warning: {status.refresh_hz}Hz Gamescope refresh may slow fixed-60FPS physics titles.
                </div>
              </PanelSectionRow>
            )}
            {/* Clean 5-item default console menu */}
            <PanelSectionRow>
              <ToggleField
                label="Split Joy-Con Mode"
                checked={status.split_joycon}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, split_joycon: val }));
                  call<[boolean], boolean>("set_split_joycon", val);
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Swap A/B Button Glyphs"
                checked={Boolean(status.swap_ab_glyphs)}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, swap_ab_glyphs: val }));
                  call<[boolean], boolean>("set_swap_ab_glyphs", val);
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
                  call<[number], boolean>("set_audio_latency", ms);
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Lock Internal DRS (100%)"
                checked={status.drs_locked !== false}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, drs_locked: val }));
                  call<[boolean], boolean>("set_drs_lock", val);
                }}
              />
            </PanelSectionRow>
            <PanelSectionRow>
              <ToggleField
                label="Vulkan FSR 3.1 Frame Gen"
                checked={Boolean(status.fsr31_fg)}
                onChange={(val) => {
                  setStatus((s) => ({ ...s, fsr31_fg: val }));
                  call<[boolean], boolean>("set_fsr31_fg", val);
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
              call<[boolean], boolean>("set_developer_mode", val);
            }}
          />
        </PanelSectionRow>
      </PanelSection>

      {status.developer_mode && (
        <DevTelemetryDrawer
          telemetryMode={status.telemetry_mode ?? 0}
          onChangeMode={(nextMode) => setStatus((s) => ({ ...s, telemetry_mode: nextMode }))}
        />
      )}
    </>
  );
};
