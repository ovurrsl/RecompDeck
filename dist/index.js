(function (ui, React) {
  'use strict';

  var _manifest = {
    "name": "RecompDeck",
    "author": "RecompDeck Contributors",
    "flags": ["debug"],
    "api_version": 1,
    "publish": {
      "tags": ["emulation", "recompilation", "arm64", "vulkan"],
      "description": "Native ARM64-to-x86_64 static recompilation engine and Decky Loader plugin for SteamOS (Steam Deck LCD, Steam Deck OLED, and Steam Machine 2026) - native Linux ELF with RADV Vulkan.",
      "image": ""
    }
  }
  ;

  const manifest = _manifest;
  const API_VERSION = 3;
  const internalAPIConnection = window.__DECKY_SECRET_INTERNALS_DO_NOT_USE_OR_YOU_WILL_BE_FIRED_deckyLoaderAPIInit;
  if (!internalAPIConnection) {
      throw new Error('[@decky/api]: Failed to connect to the loader as as the loader API was not initialized. This is likely a bug in Decky Loader.');
  }
  let api;
  try {
      api = internalAPIConnection.connect(API_VERSION, manifest.name);
  }
  catch {
      api = internalAPIConnection.connect(1, manifest.name);
      console.warn(`[@decky/api] Requested API version ${API_VERSION} but the running loader only supports version 1. Some features may not work.`);
  }
  if (api._version != API_VERSION) {
      console.warn(`[@decky/api] Requested API version ${API_VERSION} but the running loader only supports version ${api._version}. Some features may not work.`);
  }
  const call = api.call;
  api.callable;
  api.addEventListener;
  api.removeEventListener;
  api.tabsHook;
  const routerHook = api.routerHook;
  api.toaster;
  api.openFilePicker;
  api.executeInTab;
  api.injectCssIntoTab;
  api.removeCssFromTab;
  api.fetchNoCors;
  api.getExternalResourceURL;
  api.useQuickAccessVisible;
  const definePlugin = (fn) => {
      return (...args) => {
          return fn(...args);
      };
  };

  // SPDX-License-Identifier: MIT
  const MODE_LABELS = {
      0: "Mode 0: Console Silent (/dev/shm Blackbox)",
      1: "Mode 1: Frame-Budget HUD & nn::* Stub Ranking",
      2: "Mode 2: Live LAN Console & HLE Spoofer (:8485)",
      3: "Mode 3: Full .jsonl.zst + RADV Fault + RenderDoc",
  };
  function isFlagEnabled(value) {
      return value === true || value === "1";
  }
  const DevTelemetryDrawer = ({ telemetryMode, onChangeMode, enableCompute, zeroCopy, crashTrace, onToggleFlag, }) => {
      const [cacheMb, setCacheMb] = React.useState(0);
      const [clearing, setClearing] = React.useState(false);
      const refreshCacheInfo = () => {
          call("get_pipeline_cache_info")
              .then((info) => {
              if (info && typeof info.size_mb === "number") {
                  setCacheMb(info.size_mb);
              }
          })
              .catch(() => { });
      };
      React.useEffect(() => {
          refreshCacheInfo();
      }, []);
      const handleClearCache = () => {
          setClearing(true);
          call("clear_pipeline_cache")
              .then((res) => {
              if (res?.ok) {
                  setCacheMb(0);
              }
              else {
                  refreshCacheInfo();
              }
          })
              .catch(() => { })
              .finally(() => setClearing(false));
      };
      return (React.createElement(ui.PanelSection, { title: "Developer Telemetry" },
          React.createElement(ui.PanelSectionRow, null,
              React.createElement(ui.ButtonItem, { layout: "below", onClick: () => {
                      const next = (telemetryMode + 1) % 4;
                      onChangeMode(next);
                      call("set_telemetry_mode", next).catch(() => { });
                  } }, MODE_LABELS[telemetryMode] || MODE_LABELS[0])),
          telemetryMode >= 2 && (React.createElement(ui.PanelSectionRow, null,
              React.createElement("div", { style: { fontSize: "12px", opacity: 0.85 } },
                  "Live Console active at ",
                  React.createElement("code", null, "http://steamdeck.local:8485")))),
          React.createElement(ui.PanelSectionRow, null,
              React.createElement(ui.ToggleField, { label: "Enable Compute Shaders", checked: enableCompute, onChange: (val) => onToggleFlag("enable_compute", val) })),
          React.createElement(ui.PanelSectionRow, null,
              React.createElement(ui.ToggleField, { label: "Host Zero-Copy", checked: zeroCopy, onChange: (val) => onToggleFlag("zero_copy", val) })),
          React.createElement(ui.PanelSectionRow, null,
              React.createElement(ui.ToggleField, { label: "Crash Trace", checked: crashTrace, onChange: (val) => onToggleFlag("crash_trace", val) })),
          React.createElement(ui.PanelSectionRow, null,
              React.createElement(ui.ButtonItem, { layout: "below", disabled: clearing, onClick: handleClearCache }, clearing
                  ? "Clearing Pipeline Cache..."
                  : `Clear Pipeline Cache (${cacheMb.toFixed(1)} MB)`))));
  };

  // SPDX-License-Identifier: MIT
  const STUDIO_ROUTE = "/recomp-studio";
  const RUNNER_PATH = "/home/deck/homebrew/data/RecompDeck/bin/deck-recomp-runner";
  const SHORTCUT_MAP_KEY = "recompdeck.shortcuts";
  function loadShortcutMap() {
      try {
          return JSON.parse(localStorage.getItem(SHORTCUT_MAP_KEY) || "{}");
      }
      catch {
          return {};
      }
  }
  /** Adds a Steam shortcut once per TitleID (no duplicates); re-registers only if missing. */
  async function registerSteamShortcut(titleId, name, coverBase64Png) {
      const apps = SteamClient?.Apps;
      if (!apps?.AddShortcut)
          return null;
      const map = loadShortcutMap();
      let appId = map[titleId];
      if (appId === undefined) {
          appId = await apps.AddShortcut(name, RUNNER_PATH, "/home/deck/homebrew/data/RecompDeck/bin", `--run ${titleId}`);
          map[titleId] = appId;
          localStorage.setItem(SHORTCUT_MAP_KEY, JSON.stringify(map));
      }
      else {
          apps.SetShortcutName?.(appId, name);
          apps.SetShortcutLaunchOptions?.(appId, `--run ${titleId}`);
      }
      return appId ?? null;
  }
  const StudioPage = () => {
      const [games, setGames] = React.useState([]);
      const [uploads, setUploads] = React.useState([]);
      const [keysPresent, setKeysPresent] = React.useState(false);
      const [devMode, setDevMode] = React.useState(false);
      const [dropzoneActive, setDropzoneActive] = React.useState(false);
      const [buildTitle, setBuildTitle] = React.useState(null);
      const [buildPct, setBuildPct] = React.useState(0);
      const [buildDetail, setBuildDetail] = React.useState("");
      const [importNote, setImportNote] = React.useState("");
      const [qrSvg, setQrSvg] = React.useState("");
      const refreshState = () => {
          call("get_studio_state")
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
              .catch(() => { });
      };
      React.useEffect(() => {
          refreshState();
      }, []);
      return (React.createElement("div", { style: { padding: "48px 32px", color: "#fff" } },
          React.createElement("h1", null, "RecompDeck Studio"),
          React.createElement("p", { style: { opacity: 0.8 } }, "100% Native Linux ELF Static Recompilation (RADV Vulkan, -Wl,-Bsymbolic, Direct SteamOS Execution, Firmware-Free Boot)."),
          !keysPresent && (React.createElement("div", { style: { padding: "12px", background: "#3a2518", borderRadius: "6px", marginBottom: "16px" } },
              React.createElement("strong", null, "First-Run Setup:"),
              " Place user-provided ",
              React.createElement("code", null, "prod.keys"),
              " in",
              " ",
              React.createElement("code", null, "/home/deck/homebrew/data/RecompDeck/keys/prod.keys"),
              " or use 1-Click Local Import below.")),
          buildTitle && (React.createElement(ui.PanelSection, { title: `Building ${buildTitle}` },
              React.createElement(ui.PanelSectionRow, null,
                  React.createElement("div", null,
                      "Progress: ",
                      React.createElement("strong", null,
                          buildPct,
                          "%"))),
              devMode && buildDetail && (React.createElement(ui.PanelSectionRow, null,
                  React.createElement("div", { style: { fontSize: "12px", fontFamily: "monospace", opacity: 0.85 } }, buildDetail))))),
          React.createElement(ui.PanelSection, { title: "Zero-Setup Migration, Cloud Sync & LAN Dropzone" },
              React.createElement(ui.PanelSectionRow, null,
                  React.createElement(ui.ButtonItem, { layout: "below", onClick: () => {
                          call("run_auto_discovery_import").then((r) => {
                              setImportNote(`Import (${r.status}): keys=${r.keys_imported ? "yes" : "no"}, ROMs=${r.roms_found}, saves=${r.saves_copied}`);
                              refreshState();
                          });
                      } }, "1-Click Import from Local Emulator Folders")),
              importNote && (React.createElement(ui.PanelSectionRow, null,
                  React.createElement("div", { style: { fontSize: "12px", opacity: 0.85 } }, importNote))),
              React.createElement(ui.PanelSectionRow, null,
                  React.createElement(ui.ToggleField, { label: "LAN Web Dropzone (http://steamdeck.local:8484)", checked: dropzoneActive, onChange: (val) => {
                          call("toggle_web_dropzone", val).then((active) => setDropzoneActive(active));
                      } })),
              React.createElement(ui.PanelSectionRow, null,
                  React.createElement(ui.ButtonItem, { layout: "below", onClick: () => {
                          call("get_gdrive_qr_prompt").then((res) => {
                              if (res.qr_svg)
                                  setQrSvg(res.qr_svg);
                          });
                      } }, "Link Google Drive Cloud Sync (QR Code)")),
              qrSvg && (React.createElement(ui.PanelSectionRow, null,
                  React.createElement("div", { style: { marginTop: "8px" }, dangerouslySetInnerHTML: { __html: qrSvg } })))),
          uploads.length > 0 && (React.createElement(ui.PanelSection, { title: "Uploaded NSP / XCI Ready to Build" }, uploads.map((u) => {
              const stem = u.name.replace(/\.(nsp|xci)$/i, "");
              return (React.createElement(ui.PanelSectionRow, { key: u.path },
                  React.createElement(ui.ButtonItem, { layout: "below", onClick: () => {
                          call("start_title_build", stem, u.path).then(refreshState);
                      } },
                      "Build ",
                      u.name,
                      " \u2192 libgame.so")));
          }))),
          React.createElement(ui.PanelSection, { title: "Compiled Library" }, games.length === 0 ? (React.createElement(ui.PanelSectionRow, null,
              React.createElement("div", null, "No compiled games yet. Enable LAN Web Drop (:8484) or import local NSP/XCI to build."))) : (games.map((g) => (React.createElement(React.Fragment, { key: g.title_id },
              React.createElement(ui.PanelSectionRow, null,
                  React.createElement(ui.ButtonItem, { layout: "below", onClick: () => {
                          if (g.parked) {
                              call("restore_parked_game", g.title_id).then(refreshState);
                          }
                          else {
                              call("launch_game", g.title_id);
                          }
                      } }, g.parked
                      ? `Restore ${g.name} (${g.title_id}) from LAN`
                      : `Launch ${g.name} (${g.title_id}) — ${g.status}`)),
              !g.parked && (React.createElement(React.Fragment, null,
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ButtonItem, { layout: "below", onClick: () => registerSteamShortcut(g.title_id, g.name) },
                          "Add ",
                          g.name,
                          " to Steam Library")),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ButtonItem, { layout: "below", onClick: () => call("park_game_on_lan", g.title_id).then(refreshState) },
                          "Park ",
                          g.name,
                          " to LAN Cold Storage (.tar.zst)")))),
              g.has_rollback && (React.createElement(ui.PanelSectionRow, null,
                  React.createElement(ui.ButtonItem, { layout: "below", onClick: () => call("rollback_game_version", g.title_id).then(refreshState) },
                      "Rollback ",
                      g.name,
                      " to libgame.prev.so"))))))))));
  };

  // SPDX-License-Identifier: MIT
  const FPS_CAP_OPTIONS = [0, 30, 40, 45, 60, 90, 120].map((cap) => ({
      data: cap,
      label: cap === 0 ? "Uncapped (0)" : `${cap} FPS`,
  }));
  const DISPLAY_MODE_OPTIONS = [
      { data: "auto", label: "Auto" },
      { data: "handheld", label: "Handheld (800p)" },
      { data: "docked", label: "Docked (1080p)" },
  ];
  const SimpleGameDrawer = () => {
      const [status, setStatus] = React.useState({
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
      const [settings, setSettings] = React.useState({
          enable_compute: false,
          zero_copy: false,
          crash_trace: false,
          force_docked: "auto",
      });
      const refreshStatus = React.useCallback(() => {
          call("get_runner_status")
              .then((res) => {
              if (res)
                  setStatus(res);
          })
              .catch(() => { });
      }, []);
      const refreshSettings = React.useCallback(() => {
          call("get_plugin_settings")
              .then((res) => {
              if (res)
                  setSettings((prev) => ({ ...prev, ...res }));
          })
              .catch(() => { });
      }, []);
      React.useEffect(() => {
          refreshStatus();
          refreshSettings();
      }, [refreshStatus, refreshSettings]);
      // Poll live telemetry at 1 Hz only while mounted and Developer Mode is enabled.
      React.useEffect(() => {
          if (!status.developer_mode)
              return;
          const id = window.setInterval(() => {
              refreshStatus();
          }, 1000);
          return () => {
              window.clearInterval(id);
          };
      }, [status.developer_mode, refreshStatus]);
      const setRuntimeFlag = (key, value) => {
          setSettings((prev) => ({ ...prev, [key]: value }));
          call("set_runtime_flag", key, value)
              .then(refreshStatus)
              .catch(() => { });
      };
      const profileLabel = status.device_profile ?? "SteamOS / Linux";
      const maxRefreshHz = status.max_refresh_hz ?? 60;
      const targetFpsCap = status.target_fps_cap ?? 60;
      const fpsCapLabel = targetFpsCap === 0 ? "Uncapped" : `${targetFpsCap} FPS`;
      const forceDocked = settings.force_docked === "1"
          ? "docked"
          : settings.force_docked === "0"
              ? "handheld"
              : settings.force_docked ?? "auto";
      const displayModeLabel = DISPLAY_MODE_OPTIONS.find((opt) => opt.data === forceDocked)?.label ?? "Auto";
      return (React.createElement(React.Fragment, null,
          React.createElement(ui.PanelSection, { title: "RecompDeck" },
              status.running ? (React.createElement(React.Fragment, null,
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement("div", null,
                          "Active: ",
                          React.createElement("strong", null, status.title_id),
                          " (",
                          status.fps.toFixed(1),
                          " FPS @ ",
                          status.refresh_hz,
                          "Hz",
                          status.docked ? ", 1080p Docked" : ", 800p Handheld",
                          ")")),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ButtonItem, { layout: "below", onClick: () => {
                              call("stop_game")
                                  .then(refreshStatus)
                                  .catch(() => { });
                          } }, "Stop Game")),
                  status.refresh_hz < 60 && (React.createElement(ui.PanelSectionRow, null,
                      React.createElement("div", { style: { color: "#f5b041", fontSize: "12px" } },
                          "Warning: ",
                          status.refresh_hz,
                          "Hz Gamescope refresh may slow fixed-60FPS physics titles."))),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement("div", { style: { fontSize: "12px", opacity: 0.9 } },
                          React.createElement("strong", null, profileLabel),
                          " - ",
                          status.refresh_hz,
                          "Hz / ",
                          maxRefreshHz,
                          "Hz - FPS Cap:",
                          " ",
                          fpsCapLabel,
                          " - VRR: ",
                          status.vrr_supported ? "On" : "Off",
                          " - HDR:",
                          " ",
                          status.hdr_supported ? "On" : "Off",
                          status.dynamic_fps_limiter ? " - Dyn" : "")),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement("div", { style: { fontSize: "12px", opacity: 0.85 } },
                          "Haptics: ",
                          status.haptics_enabled === false ? "Off" : "Dual-LRA Ready",
                          " - Audio:",
                          " ",
                          status.audio_latency_ms,
                          "ms")),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.DropdownItem, { label: "FPS Cap", rgOptions: FPS_CAP_OPTIONS, selectedOption: targetFpsCap, strDefaultLabel: fpsCapLabel, onChange: (opt) => {
                              const nextCap = Number(opt.data);
                              setStatus((s) => ({ ...s, target_fps_cap: nextCap }));
                              call("set_fps_cap", nextCap)
                                  .then(refreshStatus)
                                  .catch(() => { });
                          } })),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.DropdownItem, { label: "Display Mode", rgOptions: DISPLAY_MODE_OPTIONS, selectedOption: forceDocked, strDefaultLabel: displayModeLabel, onChange: (opt) => {
                              setRuntimeFlag("force_docked", String(opt.data));
                          } })),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ButtonItem, { layout: "below", onClick: () => {
                              call("sync_gamescope_perf")
                                  .then(refreshStatus)
                                  .catch(() => { });
                          } }, "Sync Gamescope")),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ToggleField, { label: "Split Joy-Con Mode", checked: status.split_joycon, onChange: (val) => {
                              setStatus((s) => ({ ...s, split_joycon: val }));
                              call("set_split_joycon", val).catch(() => { });
                          } })),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ToggleField, { label: "Swap A/B Button Glyphs", checked: Boolean(status.swap_ab_glyphs), onChange: (val) => {
                              setStatus((s) => ({ ...s, swap_ab_glyphs: val }));
                              call("set_swap_ab_glyphs", val).catch(() => { });
                          } })),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ToggleField, { label: "Low-Latency Audio (15ms)", checked: status.audio_latency_ms <= 15, onChange: (val) => {
                              const ms = val ? 15 : 40;
                              setStatus((s) => ({ ...s, audio_latency_ms: ms }));
                              call("set_audio_latency", ms).catch(() => { });
                          } })),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ToggleField, { label: "Lock Internal DRS (100%)", checked: status.drs_locked !== false, onChange: (val) => {
                              setStatus((s) => ({ ...s, drs_locked: val }));
                              call("set_drs_lock", val).catch(() => { });
                          } })),
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ToggleField, { label: "Vulkan FSR 3.1 Frame Gen", checked: Boolean(status.fsr31_fg), onChange: (val) => {
                              setStatus((s) => ({ ...s, fsr31_fg: val }));
                              call("set_fsr31_fg", val).catch(() => { });
                          } })))) : (React.createElement(ui.PanelSectionRow, null,
                  React.createElement("div", { style: { opacity: 0.75 } }, "No RecompDeck game currently running."))),
              React.createElement(ui.PanelSectionRow, null,
                  React.createElement(ui.ToggleField, { label: "Developer Mode", checked: Boolean(status.developer_mode), onChange: (val) => {
                          setStatus((s) => ({ ...s, developer_mode: val, telemetry_mode: val ? s.telemetry_mode : 0 }));
                          call("set_developer_mode", val).catch(() => { });
                      } }))),
          status.developer_mode && (React.createElement(React.Fragment, null,
              React.createElement(ui.PanelSection, { title: "Developer Tools" },
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement(ui.ButtonItem, { layout: "below", onClick: () => ui.Navigation.Navigate(STUDIO_ROUTE) }, "Open RecompDeck Studio"))),
              status.running && (React.createElement(ui.PanelSection, { title: "Performance Telemetry" },
                  React.createElement(ui.PanelSectionRow, null,
                      React.createElement("div", { style: { fontSize: "12px", fontFamily: "monospace", opacity: 0.9 } }, `${status.fps.toFixed(1)} FPS | ${(status.apu_watts ?? 0).toFixed(1)} W | ${(status.temp_c ?? 0).toFixed(0)} °C | ${(status.battery_pct ?? -1) >= 0
                        ? `${status.battery_pct}%${status.battery_charging ? "+" : ""}`
                        : "AC"}`)),
                  ((status.gpu_mhz ?? 0) > 0 || (status.cpu_mhz ?? 0) > 0) && (React.createElement(ui.PanelSectionRow, null,
                      React.createElement("div", { style: { fontSize: "11px", opacity: 0.75 } }, `GPU ${status.gpu_mhz ?? 0} MHz - CPU ${status.cpu_mhz ?? 0} MHz`))))),
              React.createElement(DevTelemetryDrawer, { telemetryMode: status.telemetry_mode ?? 0, onChangeMode: (nextMode) => setStatus((s) => ({ ...s, telemetry_mode: nextMode })), enableCompute: isFlagEnabled(settings.enable_compute), zeroCopy: isFlagEnabled(settings.zero_copy), crashTrace: isFlagEnabled(settings.crash_trace), onToggleFlag: (key, val) => setRuntimeFlag(key, val) })))));
  };

  // SPDX-License-Identifier: MIT
  var index = definePlugin(() => {
      routerHook.addRoute(STUDIO_ROUTE, () => React.createElement(StudioPage, null));
      return {
          name: "RecompDeck",
          title: React.createElement("div", { className: ui.staticClasses.Title }, "RecompDeck"),
          content: React.createElement(SimpleGameDrawer, null),
          icon: (React.createElement("svg", { width: "1em", height: "1em", viewBox: "0 0 24 24", fill: "currentColor", "aria-hidden": "true" },
              React.createElement("path", { d: "M4 4h16v10H4zM2 17h20v3H2z" }))),
          onDismount() {
              routerHook.removeRoute(STUDIO_ROUTE);
          },
      };
  });

  return index;

})(DFL, SP_REACT);
