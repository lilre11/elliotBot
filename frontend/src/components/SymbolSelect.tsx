import { useEffect, useState } from "react";
import { fetchSymbols, type SymbolsResponse } from "../api";

const PERIODS = ["5d", "1mo", "3mo", "6mo", "1y"];

interface SymbolSelectProps {
  symbol: string;
  period: string;
  onSymbolChange: (symbol: string) => void;
  onPeriodChange: (period: string) => void;
}

export function SymbolSelect({ symbol, period, onSymbolChange, onPeriodChange }: SymbolSelectProps) {
  const [symbols, setSymbols] = useState<SymbolsResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetchSymbols()
      .then(setSymbols)
      .catch(() => setError("Failed to load symbol list"));
  }, []);

  if (error) {
    return <div className="symbol-select-error">{error}</div>;
  }

  if (!symbols) {
    return <div>Loading symbols…</div>;
  }

  const groups: [string, string[]][] = [
    ["Stocks", symbols.stocks],
    ["Crypto", symbols.crypto],
    ["Forex", symbols.forex],
  ];

  return (
    <div className="symbol-select">
      <select value={symbol} onChange={(e) => onSymbolChange(e.target.value)}>
        {groups.map(([label, options]) => (
          <optgroup key={label} label={label}>
            {options.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </optgroup>
        ))}
      </select>
      <select value={period} onChange={(e) => onPeriodChange(e.target.value)}>
        {PERIODS.map((p) => (
          <option key={p} value={p}>
            {p}
          </option>
        ))}
      </select>
    </div>
  );
}
