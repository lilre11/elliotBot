import { useEffect, useRef } from "react";
import { createChart, createSeriesMarkers, type IChartApi, CandlestickSeries, LineSeries, LineStyle } from "lightweight-charts";
import type { AnalyzeResponse } from "../api";

interface WaveChartProps {
  data: AnalyzeResponse;
}

export function WaveChart({ data }: WaveChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const chartRef = useRef<IChartApi | null>(null);

  useEffect(() => {
    if (!containerRef.current) return;

    const chart = createChart(containerRef.current, {
      width: containerRef.current.clientWidth,
      height: 500,
      layout: { background: { color: "#ffffff" }, textColor: "#333" },
      grid: { vertLines: { color: "#eee" }, horzLines: { color: "#eee" } },
    });
    chartRef.current = chart;

    const candleSeries = chart.addSeries(CandlestickSeries, {
      upColor: "#26a69a",
      downColor: "#ef5350",
      borderVisible: false,
      wickUpColor: "#26a69a",
      wickDownColor: "#ef5350",
    });
    candleSeries.setData(
      data.bars.map((b) => ({
        time: b.time,
        open: b.open,
        high: b.high,
        low: b.low,
        close: b.close,
      }))
    );

    data.waves.forEach((wave) => {
      const waveSeries = chart.addSeries(LineSeries, {
        color: "#2962FF",
        lineWidth: 2,
        lastValueVisible: false,
        priceLineVisible: false,
      });
      waveSeries.setData([
        { time: wave.start_time, value: wave.start_price },
        { time: wave.end_time, value: wave.end_price },
      ]);
      createSeriesMarkers(waveSeries, [
        {
          time: wave.end_time,
          position: "aboveBar",
          color: "#2962FF",
          shape: "circle",
          text: wave.type,
        },
      ]);
    });

    data.fibonacci_levels.forEach((level) => {
      candleSeries.createPriceLine({
        price: level.price,
        color: "#FFB020",
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        axisLabelVisible: true,
        title: `${(level.ratio * 100).toFixed(1)}%`,
      });
    });

    chart.timeScale().fitContent();

    return () => {
      chart.remove();
    };
  }, [data]);

  return <div ref={containerRef} className="wave-chart" />;
}
