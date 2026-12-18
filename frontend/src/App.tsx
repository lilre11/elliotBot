import { useEffect, useState } from "react";
import { SymbolSelect } from "./components/SymbolSelect";
import { WaveChart } from "./components/WaveChart";
import { CurrentWaveSummary } from "./components/CurrentWaveSummary";
import { fetchAnalysis, type AnalyzeResponse } from "./api";
import "./App.css";

export default function App() {
  const [symbol, setSymbol] = useState("AAPL");
  const [period, setPeriod] = useState("1y");
  const [data, setData] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setLoading(true);
    setError(null);
    fetchAnalysis(symbol, period)
      .then((result) => {
        setData(result);
        setLoading(false);
      })
      .catch((err: Error) => {
        setError(err.message);
        setLoading(false);
      });
  }, [symbol, period]);

  return (
    <div className="app">
      <h1>Elliott Wave Bot</h1>
      <SymbolSelect symbol={symbol} period={period} onSymbolChange={setSymbol} onPeriodChange={setPeriod} />
      {loading && <div className="status">Loading…</div>}
      {error && <div className="status status-error">{error}</div>}
      {data && !loading && !error && (
        <>
          <WaveChart data={data} />
          <CurrentWaveSummary currentWave={data.current_wave} waveCount={data.waves.length} />
        </>
      )}
    </div>
  );
}
