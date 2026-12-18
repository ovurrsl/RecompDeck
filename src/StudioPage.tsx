// SPDX-License-Identifier: MIT
import { ButtonItem, PanelSection, PanelSectionRow, ToggleField } from "@decky/ui";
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

interface UploadEntry {
  name: string;
  path: string;
}

interface StudioStateResponse {
  games: GameEntry[];
  uploads?: UploadEntry[];
  keys_present: boolean;
  developer_mode: boolean;
  dropzone_active: boolean;
  build_active_title: string | null;
  build_progress_pct: number;
  build_chunk_detail: string;
}

export const StudioPage: React.FC = () => {
  const [games, setGames] = useState<GameEntry[]>([]);
  const [uploads, setUploads] = useState<UploadEntry[]>([]);
  const [keysPresent, setKeysPresent] = useState<boolean>(false);
  const [devMode, setDevMode] = useState<boolean>(false);
  const [dropzoneActive, setDropzoneActive] = useState<boolean>(false);
  const [buildTitle, setBuildTitle] = useState<string | null>(null);
  const [buildPct, setBuildPct] = useState<number>(0);
  const [buildDetail, setBuildDetail] = useState<string>("");
  const [importNote, setImportNote] = useState<string>("");
  const [qrSvg, setQrSvg] = useState<string>("");

  const refreshState = () => {
    call<[], StudioStateResponse>("get_studio_state")
      .then((res) => {
        setGames(res.games || []);
        setUploads(res.uploads || []);
        setKeysPresent(Boolean(res.keys_present));
        setDevMode(Boolean(res.developer_mode));
        setDropzoneActive(Boolean(res.dropzone_active));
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
      {!keysPresent && (
        <div style={{ padding: "12px", background: "#3a2518", borderRadius: "6px", marginBottom: "16px" }}>
          <strong>First-Run Setup:</strong> Place user-provided <code>prod.keys</code> in{" "}
          <code>/home/deck/homebrew/data/RecompDeck/keys/prod.keys</code> or use 1-Click Local Import below.
        </div>
      )}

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

      <PanelSection title="Zero-Setup Migration, Cloud Sync & LAN Dropzone">
        <PanelSectionRow>
          <ButtonItem
            layout="below"
            onClick={() => {
              call<[], { status: string; keys_imported: boolean; roms_found: number; saves_copied: number }>(
                "run_auto_discovery_import"
              ).then((r) => {
                setImportNote(
                  `Import (${r.status}): keys=${r.keys_imported ? "yes" : "no"}, ROMs=${r.roms_found}, saves=${r.saves_copied}`
                );
                refreshState();
              });
            }}
          >
            1-Click Import from Local Emulator Folders
          </ButtonItem>
        </PanelSectionRow>
        {importNote && (
          <PanelSectionRow>
            <div style={{ fontSize: "12px", opacity: 0.85 }}>{importNote}</div>
          </PanelSectionRow>
        )}
        <PanelSectionRow>
          <ToggleField
            label="LAN Web Dropzone (http://steamdeck.local:8484)"
            checked={dropzoneActive}
            onChange={(val) => {
              call<[boolean], boolean>("toggle_web_dropzone", val).then((active) => setDropzoneActive(active));
            }}
          />
        </PanelSectionRow>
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

      {uploads.length > 0 && (
        <PanelSection title="Uploaded NSP / XCI Ready to Build">
          {uploads.map((u) => {
            const stem = u.name.replace(/\.(nsp|xci)$/i, "");
            return (
              <PanelSectionRow key={u.path}>
                <ButtonItem
                  layout="below"
                  onClick={() => {
                    call<[string, string], { status: string }>("start_title_build", stem, u.path).then(refreshState);
                  }}
                >
                  Build {u.name} → libgame.so
                </ButtonItem>
              </PanelSectionRow>
            );
          })}
        </PanelSection>
      )}

      <PanelSection title="Compiled Library">
        {games.length === 0 ? (
          <PanelSectionRow>
            <div>No compiled games yet. Enable LAN Web Drop (:8484) or import local NSP/XCI to build.</div>
          </PanelSectionRow>
        ) : (
          games.map((g) => (
            <React.Fragment key={g.title_id}>
              <PanelSectionRow>
                <ButtonItem
                  layout="below"
                  onClick={() => {
                    if (g.parked) {
                      call<[string], boolean>("restore_parked_game", g.title_id).then(refreshState);
                    } else {
                      call<[string], boolean>("launch_game", g.title_id);
                    }
                  }}
                >
                  {g.parked
                    ? `Restore ${g.name} (${g.title_id}) from LAN`
                    : `Launch ${g.name} (${g.title_id}) — ${g.status}`}
                </ButtonItem>
              </PanelSectionRow>
              {!g.parked && (
                <>
                  <PanelSectionRow>
                    <ButtonItem
                      layout="below"
                      onClick={() => registerSteamShortcut(g.title_id, g.name)}
                    >
                      Add {g.name} to Steam Library
                    </ButtonItem>
                  </PanelSectionRow>
                  <PanelSectionRow>
                    <ButtonItem
                      layout="below"
                      onClick={() => call<[string], boolean>("park_game_on_lan", g.title_id).then(refreshState)}
                    >
                      Park {g.name} to LAN Cold Storage (.tar.zst)
                    </ButtonItem>
                  </PanelSectionRow>
                </>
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
