/// <reference types="vite/client" />

/** Resolve public assets relative to the deployed page and Vite base. */
export function assetBaseUrl(): string {
  return new URL(import.meta.env.BASE_URL, document.baseURI).href;
}

export function assetUrl(path: string): string {
  return new URL(path, assetBaseUrl()).href;
}
