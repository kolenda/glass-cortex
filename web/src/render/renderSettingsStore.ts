import {
  DEFAULT_RENDER_SETTINGS,
  PRESET_GC22_REFERENCE,
  STORAGE_KEY,
  PRESETS_KEY,
  cloneSettings,
  mergeSettings,
  normalizePanelLayout,
  normalizeCameraForParallel,
  validateImport,
  type RenderSettings,
} from "./renderSettings.ts";

type Listener = () => void;

class RenderSettingsStore {
  private settings: RenderSettings;
  private listeners = new Set<Listener>();
  layoutRevision = 0;
  private saveTimer: ReturnType<typeof setTimeout> | null = null;

  constructor() {
    this.settings = cloneSettings(DEFAULT_RENDER_SETTINGS);
    normalizePanelLayout(this.settings);
    this.load();
    normalizePanelLayout(this.settings);
    normalizeCameraForParallel(this.settings);
  }

  get(): RenderSettings {
    return this.settings;
  }

  subscribe(fn: Listener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  private notify(layoutBump = false) {
    if (layoutBump) this.layoutRevision++;
    for (const fn of this.listeners) fn();
    this.scheduleSave();
  }

  private scheduleSave() {
    if (this.saveTimer) clearTimeout(this.saveTimer);
    this.saveTimer = setTimeout(() => {
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(this.settings));
      } catch {
        /* ignore */
      }
    }, 200);
  }

  load() {
    try {
      let raw = localStorage.getItem(STORAGE_KEY);
      if (!raw) {
        raw = localStorage.getItem("glasscortex.renderSettings.v1");
        if (raw) {
          const parsed = validateImport(JSON.parse(raw));
          if (parsed) {
            normalizePanelLayout(parsed);
            normalizeCameraForParallel(parsed);
            this.settings = parsed;
            this.scheduleSave();
          }
        }
        return;
      }
      const parsed = validateImport(JSON.parse(raw));
      if (parsed) {
        normalizePanelLayout(parsed);
        normalizeCameraForParallel(parsed);
        this.settings = parsed;
        this.scheduleSave();
      }
    } catch {
      /* ignore */
    }
  }

  replace(next: RenderSettings, layoutBump = false) {
    this.settings = cloneSettings(next);
    normalizePanelLayout(this.settings);
    this.notify(layoutBump);
  }

  patch(partial: Partial<RenderSettings>, layoutBump = false) {
    this.settings = mergeSettings(this.settings, partial);
    normalizePanelLayout(this.settings);
    this.notify(layoutBump);
  }

  /** GUI mutates settings in place — ping subscribers + save. */
  touch(layoutBump = false) {
    this.notify(layoutBump);
  }

  resetAll() {
    this.replace(cloneSettings(DEFAULT_RENDER_SETTINGS), true);
  }

  applyGc22Reference() {
    this.replace(cloneSettings(PRESET_GC22_REFERENCE), true);
  }

  exportJson(): string {
    return JSON.stringify(this.settings, null, 2);
  }

  importJson(text: string): boolean {
    try {
      const v = validateImport(JSON.parse(text));
      if (!v) return false;
      this.replace(v, true);
      return true;
    } catch {
      return false;
    }
  }

  saveNamedPreset(name: string) {
    const all = this.loadPresets();
    all[name] = cloneSettings(this.settings);
    localStorage.setItem(PRESETS_KEY, JSON.stringify(all));
  }

  loadNamedPreset(name: string): boolean {
    const all = this.loadPresets();
    const p = all[name];
    if (!p) return false;
    const v = validateImport(p);
    if (!v) return false;
    this.replace(v, true);
    return true;
  }

  listPresets(): string[] {
    return Object.keys(this.loadPresets()).sort();
  }

  private loadPresets(): Record<string, unknown> {
    try {
      const raw = localStorage.getItem(PRESETS_KEY);
      if (raw) return JSON.parse(raw) as Record<string, unknown>;
    } catch {
      /* ignore */
    }
    return { "GC.2.2 reference": PRESET_GC22_REFERENCE };
  }
}

export const renderSettingsStore = new RenderSettingsStore();

export function getRenderSettings(): RenderSettings {
  return renderSettingsStore.get();
}