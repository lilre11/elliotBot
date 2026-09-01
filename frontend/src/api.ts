export interface Bar {
  time: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
}

export interface WaveOut {
  type: string;
  start_time: string;
  start_price: number;
  end_time: string;
  end_price: number;
  confidence: number;
}

export interface FibonacciLevelOut {
  ratio: number;
  price: number;
  level_type: string;
  is_key_level: boolean;
}

export interface NextTarget {
  type: string;
  direction: string;
}

export interface CurrentWaveOut {
  wave_type: string;
  confidence: number;
  analysis: string;
  next_target: NextTarget | null;
}

export interface AnalyzeResponse {
  symbol: string;
  period: string;
  bars: Bar[];
  waves: WaveOut[];
  fibonacci_levels: FibonacciLevelOut[];
  current_wave: CurrentWaveOut;
}

export interface SymbolsResponse {
  stocks: string[];
  crypto: string[];
  forex: string[];
}

const API_BASE = "http://localhost:8000";

export async function fetchSymbols(): Promise<SymbolsResponse> {
  const res = await fetch(`${API_BASE}/api/symbols`);
  if (!res.ok) {
    throw new Error("Failed to load symbol list");
  }
  return res.json();
}

export async function fetchAnalysis(symbol: string, period: string): Promise<AnalyzeResponse> {
  const url = `${API_BASE}/api/analyze?symbol=${encodeURIComponent(symbol)}&period=${encodeURIComponent(period)}`;
  const res = await fetch(url);
  if (!res.ok) {
    const body = await res.json().catch(() => ({ detail: "Something went wrong" }));
    throw new Error(body.detail ?? "Something went wrong");
  }
  return res.json();
}
