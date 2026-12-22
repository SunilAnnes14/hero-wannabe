export default function Footer() {
  return (
    <footer className="relative overflow-hidden border-t border-white/10 bg-ink px-5 py-16 sm:px-6 lg:px-10">
      <div className="mx-auto max-w-7xl">
        <h2 className="font-display text-[clamp(2.5rem,8vw,5rem)] font-extrabold leading-[0.9] tracking-tight text-cream">
          Strike a pose
        </h2>
        <p className="mt-4 max-w-md text-cream/70">
          KOLLYWOOD AI — a local-first stage. MediaPipe on device, FastAPI on localhost.
        </p>
        <div className="mt-8 space-y-2 text-xs text-muted">
          <p>Video never leaves your browser. Only landmark numbers reach the local API.</p>
          <p>
            Rights notice: the film audio clips (Rajini, Ajith, Kamal, Vijay) are copyrighted film audio supplied
            by the project owner. They are not free stock. Confirm you have the rights before any public or
            commercial use, or replace the clips with material you are licensed to use.
          </p>
        </div>
      </div>
    </footer>
  );
}