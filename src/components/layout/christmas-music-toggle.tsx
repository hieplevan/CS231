"use client";

import * as React from "react";
import { useTheme } from "next-themes";
import { Music, VolumeX } from "lucide-react";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";

// Frequencies in Hz
const NOTE_FREQ: Record<string, number> = {
  C4: 261.63,
  D4: 293.66,
  E4: 329.63,
  F4: 349.23,
  G4: 392.0,
  A4: 440.0,
  B4: 493.88,
  C5: 523.25,
  D5: 587.33,
  E5: 659.25,
  F5: 698.46,
  G5: 783.99,
};

// "Jingle Bells" + "We Wish You a Merry Christmas" melody [note, beats]
const MELODY: Array<[string | null, number]> = [
  // Jingle Bells chorus
  ["E5", 1], ["E5", 1], ["E5", 2],
  ["E5", 1], ["E5", 1], ["E5", 2],
  ["E5", 1], ["G5", 1], ["C5", 1.5], ["D5", 0.5], ["E5", 4],
  ["F5", 1], ["F5", 1], ["F5", 1.5], ["F5", 0.5],
  ["F5", 1], ["E5", 1], ["E5", 1], ["E5", 0.5], ["E5", 0.5],
  ["E5", 1], ["D5", 1], ["D5", 1], ["E5", 1], ["D5", 2], ["G5", 2],

  ["E5", 1], ["E5", 1], ["E5", 2],
  ["E5", 1], ["E5", 1], ["E5", 2],
  ["E5", 1], ["G5", 1], ["C5", 1.5], ["D5", 0.5], ["E5", 4],
  ["F5", 1], ["F5", 1], ["F5", 1.5], ["F5", 0.5],
  ["F5", 1], ["E5", 1], ["E5", 1], ["E5", 0.5], ["E5", 0.5],
  ["G5", 1], ["G5", 1], ["F5", 1], ["D5", 1], ["C5", 4],
  [null, 1],

  // We Wish You a Merry Christmas
  ["D4", 1], ["G4", 1], ["G4", 0.5], ["A4", 0.5], ["G4", 0.5], ["F4", 0.5],
  ["E4", 1], ["E4", 1], ["E4", 1],
  ["A4", 1], ["A4", 0.5], ["B4", 0.5], ["A4", 0.5], ["G4", 0.5],
  ["F4", 1], ["D4", 1], ["D4", 1],
  ["B4", 1], ["B4", 0.5], ["C5", 0.5], ["B4", 0.5], ["A4", 0.5],
  ["G4", 1], ["E4", 1], ["D4", 0.5], ["D4", 0.5],
  ["E4", 1], ["A4", 1], ["F4", 1], ["G4", 3],
  [null, 2],
];

export function ChristmasMusicToggle() {
  const { resolvedTheme } = useTheme();
  const [mounted, setMounted] = React.useState(false);
  const [playing, setPlaying] = React.useState(false);
  const userMutedRef = React.useRef(false);
  const ctxRef = React.useRef<AudioContext | null>(null);
  const timerRef = React.useRef<number | null>(null);
  const stepRef = React.useRef<number>(0);

  React.useEffect(() => {
    setMounted(true);
  }, []);

  const stopMusic = React.useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (ctxRef.current) {
      ctxRef.current.close().catch(() => {});
      ctxRef.current = null;
    }
    setPlaying(false);
  }, []);

  const playNote = (ctx: AudioContext, freq: number, durationSec: number) => {
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const oscHarmonic = ctx.createOscillator();
    const gain = ctx.createGain();

    // Soft music-box / celesta tone
    osc.type = "sine";
    osc.frequency.setValueAtTime(freq, now);

    oscHarmonic.type = "triangle";
    oscHarmonic.frequency.setValueAtTime(freq * 2, now);

    const harmonicGain = ctx.createGain();
    harmonicGain.gain.setValueAtTime(0.025, now);

    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.11, now + 0.02);
    gain.gain.exponentialRampToValueAtTime(0.001, now + Math.max(0.18, durationSec * 0.95));

    osc.connect(gain);
    oscHarmonic.connect(harmonicGain);
    harmonicGain.connect(gain);
    gain.connect(ctx.destination);

    osc.start(now);
    oscHarmonic.start(now);
    osc.stop(now + durationSec);
    oscHarmonic.stop(now + durationSec);
  };

  const scheduleNext = React.useCallback(() => {
    const ctx = ctxRef.current;
    if (!ctx) return;

    const [note, beats] = MELODY[stepRef.current % MELODY.length];
    stepRef.current = (stepRef.current + 1) % MELODY.length;

    const beatMs = 340; // ~176 eighth/quarter feel
    const durationMs = beats * beatMs;

    if (note && NOTE_FREQ[note]) {
      playNote(ctx, NOTE_FREQ[note], durationMs / 1000);
    }

    timerRef.current = window.setTimeout(scheduleNext, durationMs);
  }, []);

  const startMusic = React.useCallback(async () => {
    if (ctxRef.current) return true;
    try {
      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext })
          .webkitAudioContext;
      const ctx = new AudioCtx();
      if (ctx.state === "suspended") {
        await ctx.resume();
      }
      if (ctx.state !== "running") {
        ctx.close().catch(() => {});
        return false;
      }
      ctxRef.current = ctx;
      stepRef.current = 0;
      setPlaying(true);
      scheduleNext();
      return true;
    } catch {
      return false;
    }
  }, [scheduleNext]);

  const toggleMusic = () => {
    if (playing) {
      userMutedRef.current = true;
      stopMusic();
      return;
    }
    userMutedRef.current = false;
    void startMusic();
  };

  // Auto-start music when switching to Dark Mode, auto-stop on Light Mode
  React.useEffect(() => {
    if (!mounted) return;
    if (resolvedTheme === "dark") {
      if (userMutedRef.current) return;
      let unlockHandler: (() => void) | null = null;

      void startMusic().then((started) => {
        if (!started && !userMutedRef.current) {
          unlockHandler = () => {
            if (!userMutedRef.current && resolvedTheme === "dark") {
              void startMusic();
            }
            if (unlockHandler) {
              window.removeEventListener("pointerdown", unlockHandler);
              window.removeEventListener("keydown", unlockHandler);
            }
          };
          window.addEventListener("pointerdown", unlockHandler, { once: true });
          window.addEventListener("keydown", unlockHandler, { once: true });
        }
      });

      return () => {
        if (unlockHandler) {
          window.removeEventListener("pointerdown", unlockHandler);
          window.removeEventListener("keydown", unlockHandler);
        }
      };
    } else {
      userMutedRef.current = false;
      stopMusic();
    }
  }, [mounted, resolvedTheme, startMusic, stopMusic]);

  React.useEffect(() => {
    return () => {
      stopMusic();
    };
  }, [stopMusic]);

  if (!mounted || resolvedTheme !== "dark") {
    return null;
  }

  return (
    <Button
      variant={playing ? "default" : "outline"}
      size="sm"
      onClick={toggleMusic}
      title={playing ? "Tắt nhạc Noel" : "Bật nhạc Noel (Jingle Bells)"}
      className={cn(
        "h-9 gap-1.5 px-3 text-xs font-medium",
        playing && "bg-emerald-600 text-white hover:bg-emerald-700"
      )}
    >
      {playing ? (
        <>
          <Music className="h-3.5 w-3.5 animate-pulse" />
          <span className="hidden sm:inline">Đang phát Noel</span>
        </>
      ) : (
        <>
          <VolumeX className="h-3.5 w-3.5 text-muted-foreground" />
          <span className="hidden sm:inline">Nhạc Noel</span>
        </>
      )}
    </Button>
  );
}
