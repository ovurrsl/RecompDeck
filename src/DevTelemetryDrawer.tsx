// SPDX-License-Identifier: MIT
import { ButtonItem, PanelSection, PanelSectionRow } from "@decky/ui";
import { call } from "@decky/api";
import React from "react";

const MODE_LABELS: Record<number, string> = {
  0: "Mode 0: Console Silent (/dev/shm Blackbox)",
  1: "Mode 1: Frame-Budget HUD & nn::* Stub Ranking",
  2: "Mode 2: Live LAN Console & HLE Spoofer (:8485)",
  3: "Mode 3: Full .jsonl.zst + RADV Fault + RenderDoc",
};

interface DevTelemetryProps {
  telemetryMode: number;
  onChangeMode: (nextMode: number) => void;
}

export const DevTelemetryDrawer: React.FC<DevTelemetryProps> = ({ telemetryMode, onChangeMode }) => {
  return (
    <PanelSection title="Developer Telemetry">
      <PanelSectionRow>
        <ButtonItem
          layout="below"
          onClick={() => {
            const next = (telemetryMode + 1) % 4;
            onChangeMode(next);
            call<[number], number>("set_telemetry_mode", next);
          }}
        >
          {MODE_LABELS[telemetryMode] || MODE_LABELS[0]}
        </ButtonItem>
      </PanelSectionRow>
      {telemetryMode >= 2 && (
        <PanelSectionRow>
          <div style={{ fontSize: "12px", opacity: 0.85 }}>
            Live Console active at <code>http://steamdeck.local:8485</code>
          </div>
        </PanelSectionRow>
      )}
    </PanelSection>
  );
};
