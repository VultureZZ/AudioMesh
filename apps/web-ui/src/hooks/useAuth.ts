/**
 * Access the web UI session auth context.
 */

import { useContext } from 'react';
import { AuthContext, AuthContextValue } from '../context/authContext';

export function useAuth(): AuthContextValue {
  const value = useContext(AuthContext);
  if (!value) {
    throw new Error('useAuth must be used within AuthProvider');
  }
  return value;
}
