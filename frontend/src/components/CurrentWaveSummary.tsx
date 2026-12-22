import type { CurrentWaveOut } from "../api";

interface CurrentWaveSummaryProps {
  currentWave: CurrentWaveOut;
  waveCount: number;
}

export function CurrentWaveSummary({ currentWave, waveCount }: CurrentWaveSummaryProps) {
  if (waveCount === 0) {
    return <div className="current-wave-summary">No Elliott Wave pattern detected for this period.</div>;
  }

  return (
    <div className="current-wave-summary">
      <div>
        Current wave: <strong>{currentWave.wave_type}</strong>
      </div>
      <div>Confidence: {(currentWave.confidence * 100).toFixed(0)}%</div>
      <div>{currentWave.analysis}</div>
      {currentWave.next_target && (
        <div>
          Next expected: {currentWave.next_target.type} ({currentWave.next_target.direction})
        </div>
      )}
    </div>
  );
}
