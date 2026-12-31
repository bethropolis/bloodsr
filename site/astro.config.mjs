// @ts-check
import { defineConfig } from 'astro/config';

// https://docs.astro.build/en/reference/configuration-reference/
export default defineConfig({
  output: 'static',
  compressHTML: true,
  // Canonical origin for absolute SEO/social URLs. Override with ASTRO_SITE for other hosts.
  site: process.env.ASTRO_SITE || 'https://bethropolis.github.io',
  // Optional subpath deployment (GitHub Pages defaults to /bloodsr/; override with ASTRO_BASE=/ for root).
  // Runtime asset URLs in src/scripts/demo.ts are built from import.meta.env.BASE_URL.
  base: process.env.ASTRO_BASE || process.env.BASE_PATH || "/bloodsr/",
});
