import React from 'react';
import { BeforeAfterLightbox } from './components/BeforeAfterLightbox';
import { DemoDrawer } from './components/DemoDrawer';
import { Sidebar } from './components/Sidebar';
import { ToastContainer } from './components/ToastContainer';
import { TopBar } from './components/TopBar';
import { AppProvider, useApp } from './context/AppContext';
import { ActiveOperationView } from './views/ActiveOperationView';
import { IncidentsAnalyticsView } from './views/IncidentsAnalyticsView';
import { MapView } from './views/MapView';
import { OverviewView } from './views/OverviewView';
import { ReportsView } from './views/ReportsView';
import { ZonesModuleView } from './views/ZonesModuleView';

const ScadaShell: React.FC = () => {
  const { activeView } = useApp();

  const renderView = () => {
    switch (activeView) {
      case 'overview':
        return <OverviewView />;
      case 'operation':
        return <ActiveOperationView />;
      case 'map':
        return <MapView />;
      case 'zones':
        return <ZonesModuleView />;
      case 'incidents':
        return <IncidentsAnalyticsView />;
      case 'reports':
        return <ReportsView />;
      default:
        return <OverviewView />;
    }
  };

  return (
    <div className="h-screen w-screen overflow-hidden flex flex-col bg-[#080C15] text-slate-100">
      <TopBar />
      <div className="flex-1 min-h-0 flex overflow-hidden">
        <Sidebar />
        <main className="flex-1 min-w-0 overflow-y-auto px-4 lg:px-5 py-4 scada-grid-bg">
          <div className="max-w-[2240px] mx-auto">{renderView()}</div>
        </main>
      </div>
      <DemoDrawer />
      <BeforeAfterLightbox />
      <ToastContainer />
    </div>
  );
};

export const App: React.FC = () => {
  return (
    <AppProvider>
      <ScadaShell />
    </AppProvider>
  );
};

export default App;
