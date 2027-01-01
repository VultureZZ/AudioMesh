import type { Config } from "@docusaurus/types";
import type * as Preset from "@docusaurus/preset-classic";

const config: Config = {
  title: "AudioMesh",
  tagline: "Speech, music, podcasts, and transcripts",
  url: "http://localhost:3003",
  baseUrl: "/",
  onBrokenLinks: "warn",
  i18n: { defaultLocale: "en", locales: ["en"] },
  presets: [
    [
      "classic",
      {
        docs: { sidebarPath: "./sidebars.ts", routeBasePath: "/" },
        blog: false,
        theme: {},
      } satisfies Preset.Options,
    ],
  ],
};

export default config;
