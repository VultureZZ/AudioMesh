/**
 * Session auth state for the web UI. Uses the HttpOnly session cookie.
 */

import { ReactNode, useCallback, useEffect, useMemo, useState } from 'react';
import { apiClient } from '../services/api';
import { onUnauthorized } from '../services/authEvents';
import { storage } from '../services/storage';
import { AuthContext } from './authContext';

export function AuthProvider({ children }: { children: ReactNode }) {
  const [status, setStatus] = useState<'checking' | 'authenticated' | 'unauthenticated'>('checking');
  const [reloadKey, setReloadKey] = useState(0);

  const markAuthenticated = useCallback(() => {
    setStatus('authenticated');
    setReloadKey((current) => current + 1);
  }, []);

  const login = useCallback(
    async (username: string, password: string) => {
      await apiClient.login(username, password);
      markAuthenticated();
    },
    [markAuthenticated]
  );

  const logout = useCallback(async () => {
    try {
      await apiClient.logout();
    } finally {
      setStatus('unauthenticated');
    }
  }, []);

  useEffect(() => {
    const loaded = storage.loadSettings();
    apiClient.updateConfig(loaded);

    let cancelled = false;
    apiClient
      .getSession()
      .then(() => {
        if (!cancelled) {
          setStatus('authenticated');
        }
      })
      .catch(() => {
        if (!cancelled) {
          setStatus('unauthenticated');
        }
      });

    const unsubscribe = onUnauthorized(() => {
      setStatus('unauthenticated');
    });

    return () => {
      cancelled = true;
      unsubscribe();
    };
  }, []);

  const value = useMemo(
    () => ({ status, reloadKey, login, logout }),
    [status, reloadKey, login, logout]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}
