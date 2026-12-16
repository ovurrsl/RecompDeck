// SPDX-License-Identifier: MIT
import { staticClasses } from "@decky/ui";
import { definePlugin, routerHook } from "@decky/api";
import React from "react";
import { SimpleGameDrawer } from "./SimpleGameDrawer";
import { STUDIO_ROUTE, StudioPage } from "./StudioPage";

export default definePlugin(() => {
  routerHook.addRoute(STUDIO_ROUTE, () => <StudioPage />);

  return {
    name: "RecompDeck",
    title: <div className={staticClasses.Title}>RecompDeck</div>,
    content: <SimpleGameDrawer />,
    icon: (
      <svg width="1em" height="1em" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d="M4 4h16v10H4zM2 17h20v3H2z" />
      </svg>
    ),
    onDismount() {
      routerHook.removeRoute(STUDIO_ROUTE);
    },
  };
});
