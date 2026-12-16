/**
 * Render panel components to static HTML from fixtures, for `tests/panel/test_panel_components.py`.
 *
 * Reads a JSON array of `{component, props, busy?}` from stdin and writes a JSON array of HTML
 * strings (one per fixture) to stdout. Bundled with esbuild (a dependency of vite) and run with
 * node by the test: `esbuild scripts/render-fixtures.tsx --bundle --platform=node ...`.
 * Server rendering runs no effects, so a component that fetches renders its first paint.
 */
import { readFileSync } from "node:fs";
import { createElement } from "react";
import type { ComponentType } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import CutRecordsCard from "../src/components/CutRecordsCard";
import EstimateConfirm from "../src/components/EstimateConfirm";
import ExecuteAccountingCard from "../src/components/ExecuteAccountingCard";
import PlanReportBar from "../src/components/PlanReportBar";
import ResolveBusyBanner from "../src/components/ResolveBusyBanner";
import StaleSourceCard from "../src/components/StaleSourceCard";
import TakeEvidenceCard from "../src/components/TakeEvidenceCard";
import { setBusy } from "../src/busy";
import { usageLine } from "../src/usageFormat";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
const COMPONENTS: Record<string, ComponentType<any>> = {
  CutRecordsCard,
  EstimateConfirm,
  ExecuteAccountingCard,
  PlanReportBar,
  ResolveBusyBanner,
  StaleSourceCard,
  TakeEvidenceCard,
};

interface Fixture {
  component?: string;
  props?: Record<string, unknown>;
  busy?: Record<string, unknown> | null;
  usageLine?: Record<string, unknown>;
}

const fixtures = JSON.parse(readFileSync(0, "utf8")) as Fixture[];
const out = fixtures.map((f) => {
  if (f.usageLine) return usageLine(f.usageLine as never);
  setBusy((f.busy ?? null) as never);
  const Component = COMPONENTS[f.component ?? ""];
  if (!Component) throw new Error(`unknown component ${f.component}`);
  return renderToStaticMarkup(createElement(Component, f.props ?? {}));
});
process.stdout.write(JSON.stringify(out));
