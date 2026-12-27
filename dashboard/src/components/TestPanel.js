import React, { useState } from 'react';
import { ServerAPI } from '../services/api';
import './TestPanel.css';

// Agricultural commodities (Agmarknet names). `cat` is the model's product-group input and
// `scale` converts a rupee price to the model's price scale; both match the Grama Connect app.
const GROUPS = {
  Cereals: { cat: 'electronics', scale: 2.2 },
  Pulses: { cat: 'electronics', scale: 2.2 },
  'Oilseeds & fibre': { cat: 'beauty', scale: 28 },
  Vegetables: { cat: 'sports', scale: 5 },
};
const COMMODITIES = [
  ['Bajra(Pearl Millet/Cumbu)', 'Cereals', '5 kg', 175], ['Barley(Jau)', 'Cereals', '5 kg', 190],
  ['Jowar(Sorghum)', 'Cereals', '5 kg', 220], ['Maize', 'Cereals', '5 kg', 140],
  ['Paddy(Common)', 'Cereals', '5 kg', 150], ['Paddy(Fine/Superfine/Grade A)', 'Cereals', '5 kg', 185],
  ['Ragi(Finger Millet)', 'Cereals', '5 kg', 260], ['Wheat', 'Cereals', '5 kg', 160],
  ['Cotton', 'Oilseeds & fibre', '1 kg', 75], ['Copra', 'Oilseeds & fibre', '1 kg', 120],
  ['Groundnut', 'Oilseeds & fibre', '1 kg', 70], ['Mustard', 'Oilseeds & fibre', '1 kg', 60],
  ['Safflower', 'Oilseeds & fibre', '1 kg', 60], ['Sesamum(Sesame,Gingelly,Til)', 'Oilseeds & fibre', '1 kg', 140],
  ['Soyabean', 'Oilseeds & fibre', '1 kg', 48], ['Sunflower/Sunflower Seed', 'Oilseeds & fibre', '1 kg', 65],
  ['Bengal Gram(Gram)(Whole)', 'Pulses', '1 kg', 70], ['Black Gram(Urd Beans)(Whole)', 'Pulses', '1 kg', 95],
  ['Green Gram(Moong)(Whole)', 'Pulses', '1 kg', 100], ['Lentil(Masur)(Whole)', 'Pulses', '1 kg', 80],
  ['Red gram/Arhar/Tur(whole)', 'Pulses', '1 kg', 110],
  ['Onion', 'Vegetables', '5 kg', 150], ['Potato', 'Vegetables', '5 kg', 120], ['Tomato', 'Vegetables', '5 kg', 140],
].map(([name, group, pack, price]) => ({ name, group, pack, price }));

const DEFAULTS = {
  discount_pct: 0, seller_rating: 4.3, num_reviews: 120, num_photos: 4, shipping_days: 3,
  views_7d: 300, wishlist_7d: 15, free_shipping: 1, promo_active: 0, holiday_season: 0,
};

const FIELDS = [
  { key: 'price_inr', label: 'Price per pack (₹)', step: 5 },
  { key: 'discount_pct', label: 'Discount (%)', step: 5 },
  { key: 'seller_rating', label: 'Seller rating (1-5)', step: 0.1 },
  { key: 'num_reviews', label: 'Number of reviews', step: 1 },
  { key: 'num_photos', label: 'Photos on listing', step: 1 },
  { key: 'shipping_days', label: 'Delivery time (days)', step: 1 },
  { key: 'views_7d', label: 'Views (last 7 days)', step: 1 },
  { key: 'wishlist_7d', label: 'Wishlist adds (last 7 days)', step: 1 },
];
const TOGGLES = [
  { key: 'free_shipping', label: 'Free delivery' },
  { key: 'promo_active', label: 'Promoted listing' },
  { key: 'holiday_season', label: 'Harvest / festival season' },
];

const inr = (v) => `₹${Math.round(v).toLocaleString('en-IN')}`;

function TestPanel() {
  const [commodity, setCommodity] = useState('Wheat');
  const [form, setForm] = useState({ ...DEFAULTS, price_inr: 160 });
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);

  const item = COMMODITIES.find((c) => c.name === commodity);
  const set = (key, value) => setForm((prev) => ({ ...prev, [key]: value }));

  const chooseCommodity = (name) => {
    const c = COMMODITIES.find((x) => x.name === name);
    setCommodity(name);
    setForm((prev) => ({ ...prev, price_inr: c.price }));
    setPrediction(null);
  };

  const handlePredict = async () => {
    setLoading(true);
    setError(null);
    setPrediction(null);
    const g = GROUPS[item.group];
    const { price_inr: priceInr, ...rest } = form;
    try {
      const result = await ServerAPI.predict({ ...rest, category: g.cat, price: priceInr / g.scale });
      const units = result.prediction;
      setPrediction({ units, revenue: units * priceInr * (1 - form.discount_pct / 100) });
    } catch (err) {
      setError(err.response?.data?.error || err.message || 'Failed to get prediction');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="test-panel">
      <h2>Model Test Panel</h2>
      <p className="panel-description">
        Choose an agricultural commodity and describe its listing to predict how many packs will be ordered in the next
        7 days. The model was trained with Federated Learning, without any participant sharing its raw sales data.
      </p>

      <div className="day-input-form">
        <div className="day-header">
          <h3>Commodity</h3>
        </div>
        <div className="input-grid">
          <div className="input-group">
            <label>Commodity</label>
            <select value={commodity} onChange={(e) => chooseCommodity(e.target.value)}>
              {Object.keys(GROUPS).map((g) => (
                <optgroup key={g} label={g}>
                  {COMMODITIES.filter((c) => c.group === g).map((c) => <option key={c.name} value={c.name}>{c.name}</option>)}
                </optgroup>
              ))}
            </select>
          </div>
          <div className="input-group">
            <label>Group · pack size</label>
            <input value={`${item.group} · ${item.pack}`} readOnly />
          </div>
          {FIELDS.map((f) => (
            <div className="input-group" key={f.key}>
              <label>{f.label}</label>
              <input type="number" step={f.step} value={form[f.key]}
                onChange={(e) => set(f.key, parseFloat(e.target.value) || 0)} />
            </div>
          ))}
          {TOGGLES.map((t) => (
            <div className="input-group" key={t.key}>
              <label>{t.label}</label>
              <select value={form[t.key]} onChange={(e) => set(t.key, parseInt(e.target.value, 10))}>
                <option value={0}>No</option>
                <option value={1}>Yes</option>
              </select>
            </div>
          ))}
        </div>
      </div>

      <div className="action-buttons">
        <button className="predict-btn" onClick={handlePredict} disabled={loading}>
          {loading ? 'Predicting...' : '🔮 Predict 7-day demand'}
        </button>
      </div>

      {error && (
        <div className="error-message">
          <strong>Error:</strong> {error}
        </div>
      )}

      {prediction && (
        <div className="prediction-result">
          <h3>Prediction Result</h3>
          <div className="prediction-value">
            <span className="prediction-number">{prediction.units}</span>
            <span className="prediction-unit">packs of {item.pack} in 7 days</span>
          </div>
          <p className="prediction-message">
            {commodity}: expected demand of about {Math.round(prediction.units)} packs ({item.pack} each) next week,
            roughly {inr(prediction.revenue)} in sales.
          </p>
        </div>
      )}
    </div>
  );
}

export default TestPanel;
