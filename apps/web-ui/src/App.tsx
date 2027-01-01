import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import { AuthProvider } from './context/AuthProvider';
import { Layout } from './components/Layout';
import { LoginScreen } from './components/LoginScreen';
import { LoadingSpinner } from './components/LoadingSpinner';
import { GeneratePage } from './pages/GeneratePage';
import { PodcastPage } from './pages/PodcastPage';
import { PodcastsLibraryPage } from './pages/PodcastsLibraryPage';
import { MusicPage } from './pages/MusicPage';
import { VoicesPage } from './pages/VoicesPage';
import { SettingsPage } from './pages/SettingsPage';
import { TranscriptsPage } from './pages/TranscriptsPage';
import { AdScannerPage } from './pages/AudioTools/AdScanner';
import { VoiceIsolatorPage } from './pages/AudioTools/VoiceIsolator';
import { useAuth } from './hooks/useAuth';

function AuthenticatedApp() {
  const { status, reloadKey } = useAuth();

  if (status === 'checking') {
    return (
      <div className="min-h-screen bg-gray-50 flex items-center justify-center">
        <LoadingSpinner size="lg" />
      </div>
    );
  }

  if (status === 'unauthenticated') {
    return <LoginScreen />;
  }

  return (
    <Layout>
      <Routes key={reloadKey}>
        <Route path="/" element={<Navigate to="/generate" replace />} />
        <Route path="/generate" element={<GeneratePage />} />
        <Route path="/podcast" element={<PodcastPage />} />
        <Route path="/music" element={<MusicPage />} />
        <Route path="/podcasts" element={<PodcastsLibraryPage />} />
        <Route path="/voices" element={<VoicesPage />} />
        <Route path="/transcripts" element={<TranscriptsPage />} />
        <Route path="/settings" element={<SettingsPage />} />
        <Route path="/audio-tools" element={<Navigate to="/audio-tools/ad-scanner" replace />} />
        <Route path="/audio-tools/ad-scanner" element={<AdScannerPage />} />
        <Route path="/audio-tools/voice-isolator" element={<VoiceIsolatorPage />} />
      </Routes>
    </Layout>
  );
}

function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <AuthenticatedApp />
      </BrowserRouter>
    </AuthProvider>
  );
}

export default App;
