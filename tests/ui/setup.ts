// SPDX-License-Identifier: MIT
import { cleanup } from "@testing-library/react";
import { afterEach } from "vitest";
import { resetDeckyApi } from "./doubles/decky-api";
import { resetDeckyUi } from "./doubles/decky-ui";

afterEach(() => {
  cleanup();
  resetDeckyApi();
  resetDeckyUi();
});
