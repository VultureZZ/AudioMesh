/**
 * Settings configuration interface
 */

import { useState, useEffect, useCallback, useRef, useMemo } from 'react';
import { useSettings } from '../hooks/useSettings';
import { useApi } from '../hooks/useApi';
import { validateApiEndpoint } from '../utils/validation';
import { Button } from '../components/Button';
import { Input } from '../components/Input';
import { Select } from '../components/Select';
import { Alert } from '../components/Alert';
import { SUPPORTED_LANGUAGES } from '../utils/languages';
import type { AppSettings, PrimaryLlmProvider } from '../types/settings';
import { apiClient } from '../services/api';

const PRIMARY_LLM_OPTIONS: Array<{ value: PrimaryLlmProvider; label: string }> = [
  { value: 'ollama', label: 'Ollama (local)' },
  { value: 'openai', label: 'ChatGPT (OpenAI API)' },
];

const FALLBACK_OPENAI_MODEL_OPTIONS: Array<{ value: string; label: string }> = [
  { value: 'gpt-4o-mini', label: 'gpt-4o-mini' },
];

const DEFAULT_ACESTEP_DIT_MODEL = 'acestep-v15-turbo';
const DEFAULT_ACESTEP_LM_MODEL = 'acestep-5Hz-lm-0.6B';

function openAIModelOptionsFromIds(
  ids: string[],
  currentModel: string
): Array<{ value: string; label: string }> {
  if (!ids.length) {
    return currentModel
      ? [{ value: currentModel, label: `${currentModel} (saved)` }]
      : FALLBACK_OPENAI_MODEL_OPTIONS;
  }
  const set = new Set(ids);
  const base = ids.map((id) => ({ value: id, label: id }));
  if (currentModel && !set.has(currentModel)) {
    return [{ value: currentModel, label: `${currentModel} (saved)` }, ...base];
  }
  return base;
}

export function SettingsPage() {
  const { settings, saveSettings, clearSettings } = useSettings();
  const { healthCheck, error, getAceStepSettings, updateAceStepSettings, getAceStepModelCatalog } = useApi();

  const [apiEndpoint, setApiEndpoint] = useState(
    settings.apiEndpoint
  );
  const [apiKey, setApiKey] = useState(settings.apiKey || '');
  const [defaultLanguage, setDefaultLanguage] = useState(
    settings.defaultLanguage
  );
  const [defaultOutputFormat, setDefaultOutputFormat] = useState(
    settings.defaultOutputFormat
  );
  const [defaultSampleRate, setDefaultSampleRate] = useState(
    settings.defaultSampleRate.toString()
  );
  const [primaryLlmProvider, setPrimaryLlmProvider] = useState<PrimaryLlmProvider>(
    settings.primaryLlmProvider ?? 'ollama'
  );
  const [openaiConfigured, setOpenaiConfigured] = useState(false);
  const [openaiModel, setOpenaiModel] = useState(
    settings.openaiModel || 'gpt-4o-mini'
  );
  const [openaiModelOptions, setOpenaiModelOptions] = useState<
    Array<{ value: string; label: string }>
  >(FALLBACK_OPENAI_MODEL_OPTIONS);
  const [openaiModelsLoading, setOpenaiModelsLoading] = useState(false);
  const [openaiModelsError, setOpenaiModelsError] = useState<string | null>(null);
  const openaiModelRef = useRef(openaiModel);
  openaiModelRef.current = openaiModel;
  const [ollamaServerUrl, setOllamaServerUrl] = useState(
    settings.ollamaServerUrl || 'http://localhost:11434'
  );
  const [ollamaModel, setOllamaModel] = useState(
    settings.ollamaModel || 'llama3.2'
  );
  const [acestepConfigPath, setAcestepConfigPath] = useState(
    settings.acestepConfigPath || DEFAULT_ACESTEP_DIT_MODEL
  );
  const [acestepLmModelPath, setAcestepLmModelPath] = useState(
    settings.acestepLmModelPath || DEFAULT_ACESTEP_LM_MODEL
  );
  const [acestepDitModelOptions, setAcestepDitModelOptions] = useState<
    Array<{ value: string; label: string }>
  >([{ value: DEFAULT_ACESTEP_DIT_MODEL, label: DEFAULT_ACESTEP_DIT_MODEL }]);
  const [acestepLmModelOptions, setAcestepLmModelOptions] = useState<
    Array<{ value: string; label: string }>
  >([{ value: DEFAULT_ACESTEP_LM_MODEL, label: DEFAULT_ACESTEP_LM_MODEL }]);

  const [testStatus, setTestStatus] = useState<
    'idle' | 'testing' | 'success' | 'error'
  >('idle');
  const [testMessage, setTestMessage] = useState<string | null>(null);
  const [saveMessage, setSaveMessage] = useState<string | null>(null);

  useEffect(() => {
    setApiEndpoint(settings.apiEndpoint);
    setApiKey(settings.apiKey || '');
    setDefaultLanguage(settings.defaultLanguage);
    setDefaultOutputFormat(settings.defaultOutputFormat);
    setDefaultSampleRate(settings.defaultSampleRate.toString());
    setPrimaryLlmProvider(settings.primaryLlmProvider ?? 'ollama');
    setOpenaiModel(settings.openaiModel || 'gpt-4o-mini');
    setOllamaServerUrl(
      settings.ollamaServerUrl || 'http://localhost:11434'
    );
    setOllamaModel(settings.ollamaModel || 'llama3.2');
    setAcestepConfigPath(settings.acestepConfigPath || DEFAULT_ACESTEP_DIT_MODEL);
    setAcestepLmModelPath(settings.acestepLmModelPath || DEFAULT_ACESTEP_LM_MODEL);
  }, [settings]);

  useEffect(() => {
    const loadAceStepSettings = async () => {
      const catalog = await getAceStepModelCatalog();
      if (catalog) {
        if (catalog.dit_models?.length > 0) {
          setAcestepDitModelOptions(
            catalog.dit_models.map((model) => ({ value: model, label: model }))
          );
        }
        if (catalog.lm_models?.length > 0) {
          setAcestepLmModelOptions(
            catalog.lm_models.map((model) => ({ value: model, label: model }))
          );
        }
      }

      const currentSettings = await getAceStepSettings();
      if (currentSettings) {
        setAcestepConfigPath(currentSettings.acestep_config_path);
        setAcestepLmModelPath(currentSettings.acestep_lm_model_path);
      } else if (catalog?.current) {
        const dit = catalog.current.acestep_config_path;
        const lm = catalog.current.acestep_lm_model_path;
        if (dit) setAcestepConfigPath(dit);
        if (lm) setAcestepLmModelPath(lm);
      }
    };
    loadAceStepSettings();
  }, [getAceStepModelCatalog, getAceStepSettings]);

  const loadOpenAIModels = useCallback(async () => {
    setOpenaiModelsLoading(true);
    setOpenaiModelsError(null);
    try {
      const status = await apiClient.getProviderStatus();
      setOpenaiConfigured(status.openai_configured);
      if (!status.openai_configured) {
        setOpenaiModelOptions(FALLBACK_OPENAI_MODEL_OPTIONS);
        setOpenaiModelsError('OPENAI_API_KEY is not configured on the server.');
        return;
      }
      const res = await apiClient.listOpenAIModels();
      const ids = res.models ?? [];
      const cur = openaiModelRef.current;
      setOpenaiModelOptions(openAIModelOptionsFromIds(ids, cur));
    } catch (e) {
      const msg = e instanceof Error ? e.message : 'Failed to load OpenAI models';
      setOpenaiModelsError(msg);
    } finally {
      setOpenaiModelsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (primaryLlmProvider !== 'openai') {
      return undefined;
    }
    const timer = window.setTimeout(() => {
      void loadOpenAIModels();
    }, 500);
    return () => window.clearTimeout(timer);
  }, [primaryLlmProvider, loadOpenAIModels]);

  const openaiModelSelectOptions = useMemo(() => {
    if (openaiModelOptions.some((o) => o.value === openaiModel)) {
      return openaiModelOptions;
    }
    return [{ value: openaiModel, label: `${openaiModel} (current)` }, ...openaiModelOptions];
  }, [openaiModelOptions, openaiModel]);

  const buildAppSettingsSnapshot = useCallback((): AppSettings => {
    return {
      apiEndpoint: apiEndpoint.trim(),
      apiKey: apiKey.trim() || undefined,
      defaultLanguage,
      defaultOutputFormat,
      defaultSampleRate: parseInt(defaultSampleRate, 10),
      primaryLlmProvider,
      openaiModel: openaiModel.trim() || undefined,
      ollamaServerUrl: ollamaServerUrl.trim() || undefined,
      ollamaModel: ollamaModel.trim() || undefined,
      acestepConfigPath: acestepConfigPath.trim(),
      acestepLmModelPath: acestepLmModelPath.trim(),
    };
  }, [
    apiEndpoint,
    apiKey,
    defaultLanguage,
    defaultOutputFormat,
    defaultSampleRate,
    primaryLlmProvider,
    openaiModel,
    ollamaServerUrl,
    ollamaModel,
    acestepConfigPath,
    acestepLmModelPath,
  ]);

  /** Persist current form to localStorage so other pages (e.g. Podcast) see LLM choices without clicking Save. */
  const persistFormSettingsToStorage = useCallback(
    (overrides: Partial<AppSettings> = {}) => {
      saveSettings({ ...buildAppSettingsSnapshot(), ...overrides });
    },
    [saveSettings, buildAppSettingsSnapshot]
  );

  const endpointValidation = validateApiEndpoint(apiEndpoint);

  const handleTestConnection = async () => {
    setTestStatus('testing');
    setTestMessage(null);

    // Temporarily update API client config
    const originalEndpoint = settings.apiEndpoint;
    const originalKey = settings.apiKey;

    saveSettings({
      ...settings,
      apiEndpoint,
      apiKey: apiKey || undefined,
    });

    const response = await healthCheck();

    if (response) {
      setTestStatus('success');
      setTestMessage(
        `Connected successfully! Service: ${response.service}, Version: ${response.version}`
      );
    } else {
      setTestStatus('error');
      setTestMessage(error || 'Connection failed');
    }

    // Restore original settings
    saveSettings({
      ...settings,
      apiEndpoint: originalEndpoint,
      apiKey: originalKey,
    });
  };

  const handleSave = async () => {
    if (!endpointValidation.valid) {
      setSaveMessage('Please fix validation errors before saving');
      return;
    }

    const runtimeSettings = await updateAceStepSettings({
      acestep_config_path: acestepConfigPath,
      acestep_lm_model_path: acestepLmModelPath,
    });
    if (!runtimeSettings) {
      setSaveMessage('Failed to save ACE-Step settings');
      return;
    }

    saveSettings(buildAppSettingsSnapshot());

    setSaveMessage(
      runtimeSettings.restart_required
        ? 'Settings saved. ACE-Step will restart on the next music request.'
        : 'Settings saved successfully!'
    );
    setTimeout(() => setSaveMessage(null), 3000);
  };

  const handleClear = () => {
    if (
      confirm(
        'Are you sure you want to clear all settings? This will reset to defaults.'
      )
    ) {
      clearSettings();
      setSaveMessage('Settings cleared!');
      setTimeout(() => setSaveMessage(null), 3000);
    }
  };

  const languageOptions = SUPPORTED_LANGUAGES;

  const formatOptions = [{ value: 'wav', label: 'WAV' }];

  const sampleRateOptions = [
    { value: '24000', label: '24000 Hz' },
    { value: '44100', label: '44100 Hz' },
    { value: '48000', label: '48000 Hz' },
  ];

  const [loginUser, setLoginUser] = useState('admin');
  const [loginPassword, setLoginPassword] = useState('');
  const [loginMessage, setLoginMessage] = useState<string | null>(null);

  const handleLogin = async () => {
    const response = await fetch(`${apiEndpoint.replace(/\/$/, '')}/api/v1/auth/login`, {
      method: 'POST',
      credentials: 'include',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ username: loginUser, password: loginPassword }),
    });
    setLoginMessage(response.ok ? 'Signed in. The session cookie is stored by the browser.' : 'Login failed.');
  };

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold text-gray-900">Settings</h1>
        <p className="mt-2 text-gray-600">
          Configure API connection and default preferences
        </p>
      </div>

      <div className="bg-white rounded-lg shadow p-6 space-y-4">
        <Input label="Username" value={loginUser} onChange={(event) => setLoginUser(event.target.value)} />
        <Input label="Password" type="password" value={loginPassword} onChange={(event) => setLoginPassword(event.target.value)} />
        <Button onClick={handleLogin}>Sign in</Button>
        {loginMessage && (
          <Alert type={loginMessage.startsWith('Signed') ? 'success' : 'error'} message={loginMessage} />
        )}
      </div>

      {saveMessage && (
        <Alert
          type={saveMessage.includes('success') ? 'success' : 'info'}
          message={saveMessage}
          onClose={() => setSaveMessage(null)}
        />
      )}

      <div className="bg-white rounded-lg shadow p-6 space-y-6">
        <div>
          <h2 className="text-xl font-semibold text-gray-900 mb-4">
            API Configuration
          </h2>

          <div className="space-y-4">
            <Input
              label="API Endpoint"
              type="url"
              value={apiEndpoint}
              onChange={(e) => setApiEndpoint(e.target.value)}
              error={endpointValidation.error}
              placeholder="Leave empty to use this site's origin"
              required
            />

            <Input
              label="API Key (Optional)"
              type="password"
              value={apiKey}
              onChange={(e) => setApiKey(e.target.value)}
              placeholder="Leave empty if no API key is required"
            />
            <p className="text-sm text-gray-600">
              The API key is kept in memory for this browser tab only and is not stored in localStorage.
            </p>

            <div className="flex gap-2">
              <Button
                variant="secondary"
                onClick={handleTestConnection}
                isLoading={testStatus === 'testing'}
              >
                Test Connection
              </Button>

              {testStatus === 'success' && testMessage && (
                <Alert type="success" message={testMessage} />
              )}
              {testStatus === 'error' && testMessage && (
                <Alert type="error" message={testMessage} />
              )}
            </div>
          </div>
        </div>

        <div className="border-t pt-6">
          <h2 className="text-xl font-semibold text-gray-900 mb-4">
            Text generation (LLM)
          </h2>
          <p className="text-sm text-gray-600 mb-4">
            Choose whether podcast script generation and script segmentation use your local Ollama server
            or the OpenAI API. Production mode still uses Ollama for the Director step; keep the Ollama
            server below configured and running when using production features. Provider and OpenAI model
            are saved as soon as you change them (other fields still use Save Settings below).
          </p>
          <div className="space-y-4">
            <Select
              label="Primary provider"
              options={PRIMARY_LLM_OPTIONS}
              value={primaryLlmProvider}
              onChange={(e) => {
                const v = e.target.value as PrimaryLlmProvider;
                setPrimaryLlmProvider(v);
                persistFormSettingsToStorage({ primaryLlmProvider: v });
              }}
            />
            {primaryLlmProvider === 'openai' && (
              <>
                <p className="text-sm text-gray-600">
                  OpenAI requests use the server-side <code>OPENAI_API_KEY</code>.
                  {openaiConfigured
                    ? ' A server key is configured.'
                    : ' No server key is configured yet.'}
                </p>
                <div className="flex flex-col sm:flex-row gap-3 sm:items-end">
                  <div className="flex-1 min-w-0">
                    <Select
                      label="OpenAI model"
                      options={openaiModelSelectOptions}
                      value={openaiModel}
                      onChange={(e) => {
                        const v = e.target.value;
                        setOpenaiModel(v);
                        persistFormSettingsToStorage({ openaiModel: v });
                      }}
                    />
                  </div>
                  <Button
                    type="button"
                    variant="secondary"
                    onClick={() => void loadOpenAIModels()}
                    disabled={openaiModelsLoading}
                    isLoading={openaiModelsLoading}
                  >
                    Refresh models
                  </Button>
                </div>
                {openaiModelsError && (
                  <p className="text-sm text-red-600">{openaiModelsError}</p>
                )}
                {!openaiModelsError && openaiModelsLoading && (
                  <p className="text-sm text-gray-500">Loading models from OpenAI…</p>
                )}
                <p className="text-sm text-gray-600">
                  The list comes from the server OpenAI account (GET /v1/models). Pick a model or use Refresh models.
                </p>
              </>
            )}
          </div>
        </div>

        <div className="border-t pt-6">
          <h2 className="text-xl font-semibold text-gray-900 mb-4">
            Ollama Configuration
          </h2>
          <p className="text-sm text-gray-600 mb-4">
            Used when Primary provider is Ollama, and for Production Director / prosody when production
            mode is enabled.
          </p>

          <div className="space-y-4">
            <Input
              label="Ollama Server URL"
              type="url"
              value={ollamaServerUrl}
              onChange={(e) => setOllamaServerUrl(e.target.value)}
              placeholder="http://localhost:11434"
            />

            <Input
              label="Ollama Model"
              type="text"
              value={ollamaModel}
              onChange={(e) => setOllamaModel(e.target.value)}
              placeholder="llama3.2"
            />
          </div>
        </div>

        <div className="border-t pt-6">
          <h2 className="text-xl font-semibold text-gray-900 mb-4">
            ACE-Step Music Configuration
          </h2>

          <div className="space-y-4">
            <Select
              label="ACE-Step DiT Model"
              options={acestepDitModelOptions}
              value={acestepConfigPath}
              onChange={(e) => setAcestepConfigPath(e.target.value)}
            />

            <Select
              label="ACE-Step LM Model"
              options={acestepLmModelOptions}
              value={acestepLmModelPath}
              onChange={(e) => setAcestepLmModelPath(e.target.value)}
            />
            <p className="text-sm text-gray-600">
              Missing models are auto-downloaded by ACE-Step on first use.
            </p>
          </div>
        </div>

        <div className="border-t pt-6">
          <h2 className="text-xl font-semibold text-gray-900 mb-4">
            Default Settings
          </h2>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <Select
              label="Default Language"
              options={languageOptions}
              value={defaultLanguage}
              onChange={(e) => setDefaultLanguage(e.target.value)}
            />

            <Select
              label="Default Output Format"
              options={formatOptions}
              value={defaultOutputFormat}
              onChange={(e) => setDefaultOutputFormat(e.target.value)}
            />

            <Select
              label="Default Sample Rate"
              options={sampleRateOptions}
              value={defaultSampleRate}
              onChange={(e) => setDefaultSampleRate(e.target.value)}
            />
          </div>
        </div>

        <div className="border-t pt-6 flex gap-4">
          <Button
            variant="primary"
            onClick={handleSave}
            disabled={!endpointValidation.valid}
          >
            Save Settings
          </Button>

          <Button variant="secondary" onClick={handleClear}>
            Clear Settings
          </Button>
        </div>
      </div>
    </div>
  );
}
