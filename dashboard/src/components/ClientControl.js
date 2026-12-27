import React, { useState, useEffect, useCallback } from 'react';
import { ServerAPI, ClientAPI } from '../services/api';
import './ClientControl.css';

const PHASE_TEXT = {
  connecting: 'Connecting to server',
  waiting_for_round: 'Waiting for round',
  weights_ready: 'Waiting for phone to download',
  phone_training: 'Training on phone',
  uploading: 'Uploading update',
  aggregating: 'Server aggregating',
  complete: 'Complete',
  error: 'Error',
};

const ago = (t) => {
  const s = Math.max(0, Math.round(Date.now() / 1000 - t));
  return s < 60 ? `${s}s ago` : s < 3600 ? `${Math.floor(s / 60)}m ago` : `${Math.floor(s / 3600)}h ago`;
};
const icon = (type) => (type === 'phone' ? '📱' : '💻');

function ClientControl({ serverRunning, serverConfig }) {
  const [connected, setConnected] = useState({ clients: [], required: serverConfig?.num_clients || 0, round: 0 });
  const [launchers, setLaunchers] = useState([]);   // reachable client APIs on this machine
  const [loading, setLoading] = useState({});
  const [message, setMessage] = useState(null);

  const refresh = useCallback(async () => {
    try {
      setConnected(await ServerAPI.getClients());
    } catch {
      setConnected((c) => ({ ...c, clients: [] }));
    }
    const ids = ClientAPI.listIds();
    const rows = await Promise.all(ids.map(async (id) => {
      try {
        return { id, ...(await ClientAPI.getStatus(id)) };
      } catch {
        return null;   // not running on this machine: hide it
      }
    }));
    setLaunchers(rows.filter(Boolean));
  }, []);

  useEffect(() => {
    refresh();
    const t = setInterval(refresh, 2000);
    return () => clearInterval(t);
  }, [refresh]);

  const show = (text, type = 'success') => {
    setMessage({ text, type });
    setTimeout(() => setMessage(null), 3000);
  };

  const start = async (id) => {
    setLoading((l) => ({ ...l, [id]: true }));
    try {
      const flPort = parseInt(process.env.REACT_APP_FL_PORT, 10) || serverConfig?.fl_port || 8765;
      await ClientAPI.startClient(id, {
        server_ip: process.env.REACT_APP_SERVER_HOST || '127.0.0.1',
        server_port: flPort,
        fl_port: flPort,
        epochs: serverConfig?.epochs || 1,
      });
      show('Client started');
      refresh();
    } catch (e) {
      show(`Failed to start client: ${e.response?.data?.error || e.message}`, 'error');
    } finally {
      setLoading((l) => ({ ...l, [id]: false }));
    }
  };

  const stop = async (id) => {
    setLoading((l) => ({ ...l, [id]: true }));
    try {
      await ClientAPI.stopClient(id);
      show('Client stopped');
      refresh();
    } catch (e) {
      show(`Failed to stop client: ${e.response?.data?.error || e.message}`, 'error');
    } finally {
      setLoading((l) => ({ ...l, [id]: false }));
    }
  };

  const { clients, required, round } = connected;

  return (
    <div className="client-control">
      <div className="clients-header">
        <h2>Clients</h2>
        <p className="subtitle">
          Connected to server: <b>{clients.length}</b>{required ? ` / ${required} required` : ''}
          {serverRunning && round ? ` · round ${round}` : ''}
        </p>
      </div>

      {!serverRunning && (
        <div className="warning-banner">⚠️ Server is not running. Start it from Server Control; clients can connect once it is up.</div>
      )}

      <h3 className="section-title">Connected now</h3>
      {clients.length === 0 ? (
        <div className="empty-state">
          No clients connected. Open the phone app and tap <b>Join federation</b>, or start a client below.
        </div>
      ) : (
        <div className="clients-grid">
          {clients.map((c) => (
            <div key={c.id} className={`client-card ${c.type === 'phone' ? 'phone-card' : ''}`}>
              <div className="card-header">
                <h3>{icon(c.type)} {c.hostname}</h3>
                <div className="status-dot running" title="Connected" />
              </div>
              <div className="card-body">
                <div className="info-row"><span className="label">Type:</span><span>{c.type}</span></div>
                <div className="info-row"><span className="label">Address:</span><span>{c.address || '–'}</span></div>
                <div className="info-row"><span className="label">FL client ID:</span><span>{c.id}</span></div>
                <div className="info-row"><span className="label">Connected:</span><span>{ago(c.connected_at)}</span></div>
                <div className="info-row"><span className="label">Last update:</span><span>{c.last_round ? `round ${c.last_round}` : '–'}</span></div>
              </div>
            </div>
          ))}
        </div>
      )}

      <h3 className="section-title">Clients available on this machine</h3>
      {launchers.length === 0 ? (
        <div className="empty-state">No client services found. Run <code>start_demo.sh</code> or a client's <code>run_api.py</code>.</div>
      ) : (
        <div className="clients-grid">
          {launchers.map((l) => {
            const url = `${ClientAPI.getBaseURL(l.id)}:${ClientAPI.getPort(l.id)}`;
            return (
              <div key={l.id} className={`client-card ${l.type === 'phone' ? 'phone-card' : ''}`}>
                <div className="card-header">
                  <h3>{icon(l.type)} {l.hostname || url}</h3>
                  <div className={`status-dot ${l.running ? 'running' : 'stopped'}`} />
                </div>
                <div className="card-body">
                  <div className="info-row"><span className="label">Service:</span><span>{url}</span></div>
                  <div className="info-row">
                    <span className="label">Status:</span>
                    <span className={`status-text ${l.running ? 'running' : 'stopped'}`}>{l.running ? '● Running' : '○ Stopped'}</span>
                  </div>
                  {l.type === 'phone' && (
                    <>
                      <div className="info-row">
                        <span className="label">Phone app:</span>
                        <span className={`status-text ${l.phone_online ? 'running' : 'stopped'}`}>
                          {l.phone_online ? '● Online' : '○ Not connected'}
                        </span>
                      </div>
                      {l.running && (
                        <div className="info-row">
                          <span className="label">Phase:</span>
                          <span>{PHASE_TEXT[l.phase] || l.phase}{l.round ? ` · round ${l.round}` : ''}</span>
                        </div>
                      )}
                      {l.device?.battery != null && (
                        <div className="info-row">
                          <span className="label">Battery:</span>
                          <span>{l.device.battery}%{l.device.charging ? ' ⚡' : ''} · {l.device.cores || '?'} cores</span>
                        </div>
                      )}
                    </>
                  )}
                  {l.training && (
                    <div className="progress-bar"><div className="progress-fill" style={{ width: `${l.progress}%` }} /></div>
                  )}
                </div>
                <div className="card-footer">
                  <button className="btn btn-success btn-small" onClick={() => start(l.id)}
                    disabled={l.running || loading[l.id] || !serverRunning}>
                    {loading[l.id] ? '...' : 'Start'}
                  </button>
                  <button className="btn btn-danger btn-small" onClick={() => stop(l.id)}
                    disabled={!l.running || loading[l.id]}>
                    {loading[l.id] ? '...' : 'Stop'}
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}

      {message && <div className={`message message-${message.type}`}>{message.text}</div>}
    </div>
  );
}

export default ClientControl;
