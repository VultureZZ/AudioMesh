/**
 * Full-page sign-in shown when the web UI has no valid session.
 */

import { LoginForm } from './LoginForm';

export function LoginScreen() {
  return (
    <div className="min-h-screen bg-gray-50 flex items-center justify-center px-4 py-10">
      <div className="w-full max-w-md bg-white rounded-lg shadow p-6 sm:p-8 space-y-6">
        <div className="flex flex-col items-center text-center space-y-3">
          <img
            src="/audiomesh-logo.svg"
            alt="AudioMesh"
            className="h-10 w-auto"
            decoding="async"
          />
          <div>
            <h1 className="text-2xl font-semibold text-gray-900">Sign in to AudioMesh</h1>
            <p className="mt-2 text-sm text-gray-600">
              Enter the web UI username and password to load voices, podcasts, and other studio data.
            </p>
          </div>
        </div>
        <LoginForm />
      </div>
    </div>
  );
}
