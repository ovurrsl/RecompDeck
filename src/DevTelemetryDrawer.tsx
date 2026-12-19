// SPDX-License-Identifier: MIT
import { ButtonItem, PanelSection, PanelSectionRow, ToggleField } from "@decky/ui";
import { call } from "@decky/api";
import React, { useEffect, useState } from "react";

const MODE_LABELS: Record<number, string> = {
  0: "Mode 0: Console Silent (/dev/shm Blackbox)",
  1: "Mode 1: Frame-Budget HUD & nn::* Stub Ranking",
  2: "Mode 2: Local Live Console & HLE Spoofer",
  3: "Mode 3: Full .jsonl.zst + RADV Fault + RenderDoc",
};

export interface PluginSettings {
  enable_compute?: string | boolean;
  zero_copy?: string | boolean;
  crash_trace?: string | boolean;
  force_docked?: string;
  fps_cap?: number;
  developer_mode?: boolean;
  telemetry_mode?: number;
}

export function isFlagEnabled(value: string | boolean | undefined): boolean {
  return value === true || value === "1";
}

interface PipelineCacheInfo {
  size_mb: number;
  file_count?: number;
}

interface LiveConsoleInfo {
  active: boolean;
  url: string;
}

interface ClearCacheResponse {
  ok: boolean;
  cleared_mb?: number;
}

interface DevTelemetryProps {
  telemetryMode: number;
  onChangeMode: (nextMode: number) => void;
  enableCompute: boolean;
  zeroCopy: boolean;
  crashTrace: boolean;
  onToggleFlag: (key: "enable_compute" | "zero_copy" | "crash_trace", value: boolean) => void;
}

export const DevTelemetryDrawer: React.FC<DevTelemetryProps> = ({
  telemetryMode,
  onChangeMode,
  enableCompute,
  zeroCopy,
  crashTrace,
  onToggleFlag,
}) => {
  const [cacheMb, setCacheMb] = useState<number>(0);
  const [clearing, setClearing] = useState<boolean>(false);
  const [consoleInfo, setConsoleInfo] = useState<LiveConsoleInfo>({ active: false, url: "" });

  const refreshCacheInfo = () => {
    call<[], PipelineCacheInfo>("get_pipeline_cache_info")
      .then((info) => {
        if (info && typeof info.size_mb === "number") {
          setCacheMb(info.size_mb);
        }
      })
      .catch(() => {});
  };

  useEffect(() => {
    refreshCacheInfo();
  }, []);

  // The console starts only after an explicit mode choice; fetch its tokenized
  // loopback URL shortly after the mode changes so the backend has started it.
  useEffect(() => {
    if (telemetryMode < 2) {
      setConsoleInfo({ active: false, url: "" });
      return;
    }
    const id = window.setTimeout(() => {
      call<[], LiveConsoleInfo>("get_live_console_info")
        .then((info) => setConsoleInfo(info ?? { active: false, url: "" }))
        .catch(() => {});
    }, 500);
    return () => window.clearTimeout(id);
  }, [telemetryMode]);

  const handleClearCache = () => {
    setClearing(true);
    call<[], ClearCacheResponse>("clear_pipeline_cache")
      .then((res) => {
        if (res?.ok) {
          setCacheMb(0);
        } else {
          refreshCacheInfo();
        }
      })
      .catch(() => {})
      .finally(() => setClearing(false));
  };

  return (
    <PanelSection title="Developer Telemetry">
      <PanelSectionRow>
        <ButtonItem
          layout="below"
          onClick={() => {
            const next = (telemetryMode + 1) % 4;
            onChangeMode(next);
            call<[number], number>("set_telemetry_mode", next).catch(() => {});
          }}
        >
          {MODE_LABELS[telemetryMode] || MODE_LABELS[0]}
        </ButtonItem>
      </PanelSectionRow>
      {telemetryMode >= 2 && (
        <PanelSectionRow>
          <div style={{ fontSize: "12px", opacity: 0.85 }}>
            {consoleInfo.active ? (
              <>
                Live Console (this device only): <code>{consoleInfo.url}</code>
              </>
            ) : (
              "Live Console is off. Cycle the telemetry mode back to this mode to start it."
            )}
          </div>
        </PanelSectionRow>
      )}
      <PanelSectionRow>
        <ToggleField
          label="Enable Compute Shaders"
          checked={enableCompute}
          onChange={(val) => onToggleFlag("enable_compute", val)}
        />
      </PanelSectionRow>
      <PanelSectionRow>
        <ToggleField
          label="Host Zero-Copy"
          checked={zeroCopy}
          onChange={(val) => onToggleFlag("zero_copy", val)}
        />
      </PanelSectionRow>
      <PanelSectionRow>
        <ToggleField
          label="Crash Trace"
          checked={crashTrace}
          onChange={(val) => onToggleFlag("crash_trace", val)}
        />
      </PanelSectionRow>
      <PanelSectionRow>
        <ButtonItem layout="below" disabled={clearing} onClick={handleClearCache}>
          {clearing
            ? "Clearing Pipeline Cache..."
            : `Clear Pipeline Cache (${cacheMb.toFixed(1)} MB)`}
        </ButtonItem>
      </PanelSectionRow>
    </PanelSection>
  );
};
