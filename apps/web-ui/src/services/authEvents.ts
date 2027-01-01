/**
 * Broadcasts API 401 responses so the UI can show the login screen.
 */

type UnauthorizedListener = () => void;

const listeners = new Set<UnauthorizedListener>();

export function onUnauthorized(listener: UnauthorizedListener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function notifyUnauthorized(): void {
  listeners.forEach((listener) => listener());
}

export function resetUnauthorizedListeners(): void {
  listeners.clear();
}
