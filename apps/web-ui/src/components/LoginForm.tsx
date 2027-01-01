/**
 * Shared username/password form for web UI session sign-in.
 */

import { FormEvent, useState } from 'react';
import { useAuth } from '../hooks/useAuth';
import { Alert } from './Alert';
import { Button } from './Button';
import { Input } from './Input';

interface LoginFormProps {
  submitLabel?: string;
  onSuccess?: () => void;
}

export function LoginForm({ submitLabel = 'Sign in', onSuccess }: LoginFormProps) {
  const { login } = useAuth();
  const [username, setUsername] = useState('admin');
  const [password, setPassword] = useState('');
  const [error, setError] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  const handleSubmit = async (event: FormEvent) => {
    event.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      await login(username, password);
      setPassword('');
      onSuccess?.();
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Login failed.';
      setError(message === 'Invalid credentials' ? 'Invalid username or password.' : message);
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <form className="space-y-4" onSubmit={handleSubmit}>
      <Input
        id="login-username"
        label="Username"
        name="username"
        autoComplete="username"
        value={username}
        onChange={(event) => setUsername(event.target.value)}
        required
      />
      <Input
        id="login-password"
        label="Password"
        name="password"
        type="password"
        autoComplete="current-password"
        value={password}
        onChange={(event) => setPassword(event.target.value)}
        required
      />
      {error && <Alert type="error" message={error} />}
      <Button type="submit" isLoading={submitting}>
        {submitLabel}
      </Button>
    </form>
  );
}
