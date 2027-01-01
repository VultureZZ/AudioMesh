/**
 * Isolated web UI login regressions with a mocked API.
 */

import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { http, HttpResponse } from 'msw';
import { setupServer } from 'msw/node';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it } from 'vitest';
import App from '../src/App';

const podcasts = {
  podcasts: [
    {
      id: 'pod-1',
      title: 'Morning briefing',
      genre: 'news',
      duration: '4:12',
      voices: ['Alice'],
      source_url: 'https://example.com/article',
      audio_url: '/api/v1/podcasts/pod-1/download',
    },
  ],
};

let signedIn = false;

const server = setupServer(
  http.get('/api/v1/auth/session', () => {
    if (!signedIn) {
      return HttpResponse.json({ detail: 'Invalid or missing API key' }, { status: 401 });
    }
    return HttpResponse.json({ authenticated: true });
  }),
  http.post('/api/v1/auth/login', async ({ request }) => {
    const body = (await request.json()) as { username?: string; password?: string };
    if (body.username === 'admin' && body.password === 'secret-pass') {
      signedIn = true;
      return HttpResponse.json({ status: 'ok' });
    }
    return HttpResponse.json({ detail: 'Invalid credentials' }, { status: 401 });
  }),
  http.post('/api/v1/auth/logout', () => {
    signedIn = false;
    return HttpResponse.json({ status: 'ok' });
  }),
  http.get('/api/v1/podcasts', () => {
    if (!signedIn) {
      return HttpResponse.json({ detail: 'Invalid or missing API key' }, { status: 401 });
    }
    return HttpResponse.json(podcasts);
  }),
  http.get('/api/v1/voices', () => {
    if (!signedIn) {
      return HttpResponse.json({ detail: 'Invalid or missing API key' }, { status: 401 });
    }
    return HttpResponse.json({ voices: [] });
  })
);

beforeAll(() => {
  server.listen({ onUnhandledRequest: 'bypass' });
});

beforeEach(() => {
  signedIn = false;
  window.history.pushState({}, '', '/podcasts');
});

afterEach(() => {
  server.resetHandlers();
  signedIn = false;
});

afterAll(() => {
  server.close();
});

describe('web UI login screen', () => {
  it('shows the login screen when the API returns 401', async () => {
    render(<App />);

    expect(await screen.findByRole('heading', { name: 'Sign in to AudioMesh' })).toBeInTheDocument();
    expect(screen.getByLabelText(/Username/)).toBeInTheDocument();
    expect(screen.getByLabelText(/Password/)).toBeInTheDocument();
    expect(screen.queryByText('Invalid or missing API key')).not.toBeInTheDocument();
    expect(screen.queryByText('Podcast Library')).not.toBeInTheDocument();
  });

  it('loads the current page data after a successful sign-in', async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByRole('heading', { name: 'Sign in to AudioMesh' })).toBeInTheDocument();
    await user.type(screen.getByLabelText(/Password/), 'secret-pass');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));

    expect(await screen.findByRole('heading', { name: 'Podcast Library' })).toBeInTheDocument();
    expect(await screen.findByRole('heading', { name: 'Morning briefing' })).toBeInTheDocument();
  });

  it('shows an error when the password is wrong', async () => {
    const user = userEvent.setup();
    render(<App />);

    expect(await screen.findByRole('heading', { name: 'Sign in to AudioMesh' })).toBeInTheDocument();
    await user.type(screen.getByLabelText(/Password/), 'wrong-password');
    await user.click(screen.getByRole('button', { name: 'Sign in' }));

    expect(await screen.findByText('Invalid username or password.')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Sign in to AudioMesh' })).toBeInTheDocument();
    await waitFor(() => {
      expect(screen.queryByRole('heading', { name: 'Morning briefing' })).not.toBeInTheDocument();
    });
  });
});
