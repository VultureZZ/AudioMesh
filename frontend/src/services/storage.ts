/**
 * LocalStorage utilities for persisting non-secret settings.
 * API keys and provider keys are stripped before save/load.
 */

import { AppSettings, DEFAULT_SETTINGS } from '../types/settings';

const SETTINGS_KEY = 'audiomesh_settings';
const LEGACY_SETTINGS_KEY = 'vibevoice_settings';

let sessionApiKey = '';

function stripSecrets(settings: AppSettings): AppSettings {
  return {
    ...DEFAULT_SETTINGS,
    ...settings,
    apiKey: '',
  };
}

export const storage = {
  getSessionApiKey(): string {
    return sessionApiKey;
  },

  setSessionApiKey(apiKey: string): void {
    sessionApiKey = apiKey;
  },

  loadSettings(): AppSettings {
    try {
      const stored = localStorage.getItem(SETTINGS_KEY) || localStorage.getItem(LEGACY_SETTINGS_KEY);
      if (stored) {
        const parsed = JSON.parse(stored) as Partial<AppSettings> & {
          openaiApiKey?: string;
        };
        const safe = { ...parsed };
        delete safe.openaiApiKey;
        delete safe.apiKey;
        const loaded = stripSecrets({ ...DEFAULT_SETTINGS, ...safe, apiKey: sessionApiKey });
        if (localStorage.getItem(LEGACY_SETTINGS_KEY)) {
          localStorage.removeItem(LEGACY_SETTINGS_KEY);
          localStorage.setItem(SETTINGS_KEY, JSON.stringify(stripSecrets(loaded)));
        }
        return loaded;
      }
    } catch (error) {
      console.error('Failed to load settings from localStorage:', error);
    }
    return { ...DEFAULT_SETTINGS, apiKey: sessionApiKey };
  },

  saveSettings(settings: AppSettings): void {
    try {
      sessionApiKey = settings.apiKey || '';
      localStorage.setItem(SETTINGS_KEY, JSON.stringify(stripSecrets(settings)));
    } catch (error) {
      console.error('Failed to save settings to localStorage:', error);
    }
  },

  clearSettings(): void {
    try {
      sessionApiKey = '';
      localStorage.removeItem(SETTINGS_KEY);
      localStorage.removeItem(LEGACY_SETTINGS_KEY);
    } catch (error) {
      console.error('Failed to clear settings from localStorage:', error);
    }
  },
};
