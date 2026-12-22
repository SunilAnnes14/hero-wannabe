import { useCallback, useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Crown, LoaderCircle, RefreshCw, Trophy } from 'lucide-react';

import Notice from '../components/Notice';
import PageHeader from '../components/PageHeader';
import { PageTransition } from '../components/Reveal';
import { api } from '../lib/api';
import { entryKey, formatDate, pad2 } from '../lib/format';
import type { LeaderboardEntry } from '../types';

export default function LeaderboardPage() {
  const [entries, setEntries] = useState<LeaderboardEntry[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    try {
      const response = await api.leaderboard(50);
      setEntries(response.leaderboard);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load the leaderboard.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void load();
  }, [load]);

  const champion = entries[0] ?? null;

  return (
    <PageTransition>
      <PageHeader
        scene="Scene 06"
        eyebrow="The marquee"
        title={
          <>
            The leaderboard.
            <br />
            <span className="gold-text shimmer-text">Legends only.</span>
          </>
        }
        lead="Every challenge run can be signed to the marquee. Scores rank by points, then accuracy. The board lives on your local API."
        aside={
          <button type="button" className="btn-ghost" onClick={() => void load()} disabled={loading}>
            <RefreshCw size={14} className={loading ? 'animate-spin' : ''} aria-hidden="true" /> Refresh board
          </button>
        }
      />

      <section className="mx-auto max-w-7xl px-6 pb-24 lg:px-10">
        <div className="grid gap-8 lg:grid-cols-[1.6fr_0.7fr] lg:items-start">
          <section className="overflow-hidden rounded-[4px] border border-gold/15 bg-coal/70">
            <div className="hidden grid-cols-[56px_1fr_88px_84px_96px_110px] gap-2 border-b border-gold/15 px-4 py-3 text-[9px] font-bold uppercase tracking-[0.2em] text-muted sm:grid">
              <span>Rank</span>
              <span>Player</span>
              <span className="text-right">Score</span>
              <span className="text-right">Accuracy</span>
              <span className="text-right">Rounds</span>
              <span className="text-right">Date</span>
            </div>

            {loading && entries.length === 0 ? (
              <div className="flex items-center gap-3 px-5 py-12 text-sm text-muted">
                <LoaderCircle size={16} className="animate-spin text-gold" aria-hidden="true" /> Reading the
                marquee…
              </div>
            ) : error && entries.length === 0 ? (
              <div className="p-5">
                <Notice
                  tone="error"
                  title="Leaderboard unavailable"
                  action={
                    <button
                      type="button"
                      className="btn-ghost !px-3.5 !py-2 text-[11px]"
                      onClick={() => void load()}
                    >
                      <RefreshCw size={13} aria-hidden="true" /> Retry
                    </button>
                  }
                >
                  {error}
                </Notice>
              </div>
            ) : entries.length === 0 ? (
              <div className="px-6 py-14 text-center">
                <span className="mx-auto grid h-14 w-14 place-items-center rounded-full border border-gold/35 bg-void/50">
                  <Trophy size={22} strokeWidth={1.5} className="text-gold" aria-hidden="true" />
                </span>
                <h2 className="mt-4 font-display text-2xl font-bold text-cream">
                  The marquee is waiting for its first star.
                </h2>
                <p className="mx-auto mt-2 max-w-md text-sm leading-relaxed text-cream/70">
                  No challenge scores have been signed yet. Play a five-round run and add your name to the
                  board.
                </p>
                <Link to="/challenge" className="btn-gold mt-6">
                  <Trophy size={15} aria-hidden="true" /> Take the challenge
                </Link>
              </div>
            ) : (
              <ol>
                {error ? (
                  <li className="p-4">
                    <Notice tone="warn">Could not refresh the board: {error}</Notice>
                  </li>
                ) : null}
                {entries.map((entry, index) => {
                  const place = entry.rank ?? index + 1;
                  return (
                    <li
                      key={entryKey(entry, index)}
                      className={`grid grid-cols-[42px_1fr] items-center gap-3 border-b border-gold/10 px-4 py-3.5 last:border-b-0 sm:grid-cols-[56px_1fr_88px_84px_96px_110px] sm:gap-2 ${
                        place === 1 ? 'bg-gradient-to-r from-gold/[0.14] via-gold/[0.05] to-transparent' : ''
                      }`}
                    >
                      <span
                        className={`font-poster text-2xl leading-none sm:text-3xl ${
                          place <= 3 ? 'text-gold' : 'text-muted/60'
                        }`}
                      >
                        {pad2(place)}
                      </span>
                      <div className="min-w-0">
                        <p className="flex items-center gap-2 truncate font-display text-[15px] font-semibold text-cream">
                          {entry.player_name}
                          {place === 1 ? (
                            <Crown size={14} className="shrink-0 text-gold" aria-hidden="true" />
                          ) : null}
                        </p>
                        <p className="mt-0.5 text-[11px] text-muted sm:hidden">
                          {entry.score} pts · {Math.round(entry.accuracy)}% accuracy · {entry.correct}/
                          {entry.rounds} rounds
                        </p>
                      </div>
                      <span className="hidden text-right font-poster text-2xl leading-none text-goldlight sm:block">
                        {entry.score}
                      </span>
                      <span className="hidden text-right text-sm tabular-nums text-cream/85 sm:block">
                        {entry.accuracy.toFixed(0)}%
                      </span>
                      <span className="hidden text-right text-sm tabular-nums text-muted sm:block">
                        {entry.correct}/{entry.rounds}
                      </span>
                      <span className="hidden text-right text-[11px] text-muted sm:block">
                        {formatDate(entry.created_at)}
                      </span>
                    </li>
                  );
                })}
              </ol>
            )}
          </section>

          <aside className="space-y-5">
            {champion ? (
              <div className="relative overflow-hidden rounded-[4px] border border-gold/30 bg-[radial-gradient(120%_120%_at_0%_0%,rgba(143,17,24,0.45),rgba(12,10,11,0.9)_65%)] p-5 sm:p-6">
                <p className="eyebrow flex items-center gap-2 text-[10px]">
                  <Crown size={13} aria-hidden="true" /> Current champion
                </p>
                <p className="poster-title gold-text shimmer-text mt-2 break-words text-5xl leading-[0.9]">
                  {champion.player_name}
                </p>
                <p className="mt-2 text-sm leading-relaxed text-cream/75">
                  {champion.score} points · {champion.accuracy.toFixed(0)}% accuracy · {champion.correct}/
                  {champion.rounds} rounds
                </p>
              </div>
            ) : null}

            <div className="rounded-[4px] border border-gold/15 bg-coal/60 p-5">
              <p className="eyebrow text-[10px] text-muted">How the board works</p>
              <ul className="mt-3 space-y-2.5 text-sm leading-relaxed text-cream/75">
                <li>Score ranks first. A correct round banks 100 points plus up to 50 speed bonus.</li>
                <li>Ties break on accuracy, then rounds won.</li>
                <li>
                  Scores are saved by the local API in <span className="text-cream/90">backend/data/leaderboard.json</span>.
                  Nothing leaves this machine.
                </li>
              </ul>
              <Link to="/challenge" className="btn-gold mt-5 w-full">
                <Trophy size={15} aria-hidden="true" /> Take the challenge
              </Link>
            </div>
          </aside>
        </div>
      </section>
    </PageTransition>
  );
}
