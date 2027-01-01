import '@testing-library/jest-dom/vitest';
import { afterEach } from 'vitest';
import { cleanup } from '@testing-library/react';
import { resetUnauthorizedListeners } from '../src/services/authEvents';

afterEach(() => {
  cleanup();
  resetUnauthorizedListeners();
  localStorage.clear();
  sessionStorage.clear();
});
