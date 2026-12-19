// SPDX-License-Identifier: MIT
// Test double for @decky/ui. Each component renders as a plain accessible DOM element
// so tests can query by role and name:
//   PanelSection -> region named by its title, ButtonItem -> button,
//   ToggleField -> switch named by its label, DropdownItem -> combobox named by its label.
import React from "react";

interface Children {
  children?: React.ReactNode;
}

export const PanelSection: React.FC<Children & { title?: string }> = ({ title, children }) => (
  <section aria-label={title}>
    {title && <h2>{title}</h2>}
    {children}
  </section>
);

export const PanelSectionRow: React.FC<Children> = ({ children }) => <div>{children}</div>;

export const ButtonItem: React.FC<
  Children & { onClick?: (e: React.MouseEvent) => void; disabled?: boolean; layout?: string; label?: React.ReactNode }
> = ({ children, onClick, disabled }) => (
  <button type="button" disabled={disabled} onClick={onClick}>
    {children}
  </button>
);

export const ToggleField: React.FC<{
  label?: React.ReactNode;
  checked: boolean;
  disabled?: boolean;
  onChange?: (checked: boolean) => void;
}> = ({ label, checked, disabled, onChange }) => (
  <label>
    <input
      type="checkbox"
      role="switch"
      checked={checked}
      disabled={disabled}
      onChange={(e) => onChange?.(e.currentTarget.checked)}
    />
    {label}
  </label>
);

interface DropdownOption {
  data: unknown;
  label: React.ReactNode;
}

export const DropdownItem: React.FC<{
  label?: React.ReactNode;
  rgOptions: DropdownOption[];
  selectedOption?: unknown;
  strDefaultLabel?: string;
  disabled?: boolean;
  onChange?: (option: DropdownOption, index: number) => void;
}> = ({ label, rgOptions, selectedOption, disabled, onChange }) => {
  const selectedIndex = rgOptions.findIndex((opt) => opt.data === selectedOption);
  return (
    <label>
      {label}
      <select
        value={selectedIndex >= 0 ? String(selectedIndex) : ""}
        disabled={disabled}
        onChange={(e) => {
          const index = Number(e.currentTarget.value);
          onChange?.(rgOptions[index], index);
        }}
      >
        {selectedIndex < 0 && <option value="" />}
        {rgOptions.map((opt, index) => (
          <option key={index} value={String(index)}>
            {typeof opt.label === "string" ? opt.label : String(opt.data)}
          </option>
        ))}
      </select>
    </label>
  );
};

/** Paths passed to Navigation.Navigate since the last reset. */
export const navigatedTo: string[] = [];

export const Navigation = {
  Navigate(path: string): void {
    navigatedTo.push(path);
  },
  NavigateBack(): void {},
  CloseSideMenus(): void {},
};

export const staticClasses: Record<string, string> = { Title: "Title" };

export function resetDeckyUi(): void {
  navigatedTo.length = 0;
}
