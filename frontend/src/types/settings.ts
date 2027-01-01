/**
 * Settings interface for API endpoint and default preferences.
 * Secrets are never persisted in localStorage.
 */

export type PrimaryLlmProvider = 'ollama' | 'openai';

export interface AppSettings {
  apiEndpoint: string;
  /** Session-only AudioMesh API key. Not written to localStorage. */
  apiKey?: string;
  defaultLanguage: string;
  defaultOutputFormat: string;
  defaultSampleRate: number;
  /** Which LLM backs podcast script generation and segmentation (Ollama vs OpenAI Chat Completions). */
  primaryLlmProvider: PrimaryLlmProvider;
  /** Model id for OpenAI (e.g. gpt-4o-mini). The provider key lives on the server. */
  openaiModel?: string;
  ollamaServerUrl?: string;
  ollamaModel?: string;
  acestepConfigPath?: string;
  acestepLmModelPath?: string;
}

export const DEFAULT_SETTINGS: AppSettings = {
  apiEndpoint: import.meta.env.VITE_API_URL || 'http://localhost:8000',
  apiKey: '',
  defaultLanguage: 'en',
  defaultOutputFormat: 'wav',
  defaultSampleRate: 24000,
  primaryLlmProvider: 'ollama',
  openaiModel: 'gpt-4o-mini',
  ollamaServerUrl: 'http://localhost:11434',
  ollamaModel: 'llama3.2',
  acestepConfigPath: 'acestep-v15-turbo',
  acestepLmModelPath: 'acestep-5Hz-lm-0.6B',
};
