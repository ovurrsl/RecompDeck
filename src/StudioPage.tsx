// SPDX-License-Identifier: MIT
import { ButtonItem, PanelSection, PanelSectionRow } from "@decky/ui";
import { call } from "@decky/api";
import React, { useEffect, useState } from "react";

export const STUDIO_ROUTE = "/recomp-studio";
export const RUNNER_PATH = "/home/deck/homebrew/data/RecompDeck/bin/deck-recomp-runner";

declare const SteamClient: {
  Apps?: {
    AddShortcut?: (name: string, exe: string, dir: string, args: string) => Promise<number>;
  };
};

const SHORTCUT_MAP_KEY = "recompdeck.shortcuts";

function loadShortcutMap(): Record<string, number> {
  try {
    return JSON.parse(localStorage.getItem(SHORTCUT_MAP_KEY) || "{}");
  } catch {
    return {};
  }
}

/** Adds a Steam shortcut once per TitleID (no duplicates); re-registers only if missing. */
export async function registerSteamShortcut(titleId: string, name: string, coverBase64Png?: string): Promise<number | null> {
  const apps: any = (SteamClient as any)?.Apps;
  if (!apps?.AddShortcut) return null;
  const map = loadShortcutMap();
  let appId: number | undefined = map[titleId];
  if (appId === undefined) {
    appId = await apps.AddShortcut(name, RUNNER_PATH, "/home/deck/homebrew/data/RecompDeck/bin", `--run ${titleId}`);
    map[titleId] = appId as number;
    localStorage.setItem(SHORTCUT_MAP_KEY, JSON.stringify(map));
  } else {
    apps.SetShortcutName?.(appId, name);
    apps.SetShortcutLaunchOptions?.(appId, `--run ${titleId}`);
  }
  if (coverBase64Png && apps.SetCustomArtworkForApp) {
    await apps.SetCustomArtworkForApp(appId, coverBase64Png, "png", 1); // 1 = vertical capsule
  }
  return appId ?? null;
}

interface GameEntry {
  title_id: string;
  name: string;
  status: string;
  parked?: boolean;
  has_rollback?: boolean;
}

interface StudioStateResponse {
  games: GameEntry[];
  developer_mode: boolean;
  build_active_title: string | null;
  build_progress_pct: number;
  build_chunk_detail: string;
}

export const StudioPage: React.FC = () => {
  const [games, setGames] = useState<GameEntry[]>([]);
  const [devMode, setDevMode] = useState<boolean>(false);
  const [buildTitle, setBuildTitle] = useState<string | null>(null);
  const [buildPct, setBuildPct] = useState<number>(0);
  const [buildDetail, setBuildDetail] = useState<string>("");
  const [qrSvg, setQrSvg] = useState<string>("");

  const refreshState = () => {
    call<[], StudioStateResponse>("get_studio_state")
      .then((res) => {
        setGames(res.games || []);
        setDevMode(Boolean(res.developer_mode));
        setBuildTitle(res.build_active_title);
        setBuildPct(res.build_progress_pct || 0);
        setBuildDetail(res.build_chunk_detail || "");
      })
      .catch(() => {});
  };

  useEffect(() => {
    refreshState();
  }, []);

  return (
    <div style={{ padding: "48px 32px", color: "#fff" }}>
      <h1>RecompDeck Studio</h1>
      <p style={{ opacity: 0.8 }}>
        100% Native Linux ELF Static Recompilation (RADV Vulkan, -Wl,-Bsymbolic, Direct SteamOS Execution, Firmware-Free Boot).
      </p>
      <div style={{ padding: "12px", background: "#1f2a38", borderRadius: "6px", marginBottom: "16px" }}>
        RecompDeck builds only from a game folder you have already extracted. Building from an extracted folder
        arrives with the upcoming title-preparation work.
      </div>

      {buildTitle && (
        <PanelSection title={`Building ${buildTitle}`}>
          <PanelSectionRow>
            <div>Progress: <strong>{buildPct}%</strong></div>
          </PanelSectionRow>
          {devMode && buildDetail && (
            <PanelSectionRow>
              <div style={{ fontSize: "12px", fontFamily: "monospace", opacity: 0.85 }}>{buildDetail}</div>
            </PanelSectionRow>
          )}
        </PanelSection>
      )}

      <PanelSection title="Cloud Sync">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            onClick={() => {
              call<[], { status: string; qr_svg: string }>("get_gdrive_qr_prompt").then((res) => {
                if (res.qr_svg) setQrSvg(res.qr_svg);
              });
            }}
          >
            Link Google Drive Cloud Sync (QR Code)
          </ButtonItem>
        </PanelSectionRow>
        {qrSvg && (
          <PanelSectionRow>
            <div style={{ marginTop: "8px" }} dangerouslySetInnerHTML={{ __html: qrSvg }} />
          </PanelSectionRow>
        )}
      </PanelSection>

      <PanelSection title="Compiled Library">
        {games.length === 0 ? (
          <PanelSectionRow>
            <div>No compiled games yet.</div>
          </PanelSectionRow>
        ) : (
          games.map((g) => (
            <React.Fragment key={g.title_id}>
              <PanelSectionRow>
                {g.parked ? (
                  // LAN park/restore is parked as a feature: no Park or Restore controls are shown.
                  <div>{`${g.name} (${g.title_id}) — ${g.status}`}</div>
                ) : (
                  <ButtonItem layout="below" onClick={() => call<[string], boolean>("launch_game", g.title_id)}>
                    {`Launch ${g.name} (${g.title_id}) — ${g.status}`}
                  </ButtonItem>
                )}
              </PanelSectionRow>
              {!g.parked && (
                <PanelSectionRow>
                  <ButtonItem
                    layout="below"
                    onClick={() => registerSteamShortcut(g.title_id, g.name)}
                  >
                    Add {g.name} to Steam Library
                  </ButtonItem>
                </PanelSectionRow>
              )}
              {g.has_rollback && (
                <PanelSectionRow>
                  <ButtonItem
                    layout="below"
                    onClick={() => call<[string], boolean>("rollback_game_version", g.title_id).then(refreshState)}
                  >
                    Rollback {g.name} to libgame.prev.so
                  </ButtonItem>
                </PanelSectionRow>
              )}
            </React.Fragment>
          ))
        )}
      </PanelSection>
    </div>
  );
};
