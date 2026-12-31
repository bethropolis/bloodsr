// @ts-check
import { defineConfig } from 'astro/config';

// https://docs.astro.build/en/reference/configuration-reference/
export default defineConfig({
  output: 'static',
  compressHTML: true,
  // Optional subpath deployment (e.g. GitHub Pages: BASE_PATH=/bloodsr/ bun run build).
  // Runtime asset URLs in src/scripts/demo.ts are built from import.meta.env.BASE_URL.
  base: process.env.BASE_PATH || undefined,
});
