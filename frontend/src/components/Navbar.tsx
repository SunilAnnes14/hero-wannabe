import { useEffect, useState } from 'react';
import { Link, NavLink, useLocation } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { ArrowUpRight, Menu, X } from 'lucide-react';

import Brand from './Brand';

const LINKS = [
  { to: '/', label: 'Home', end: true },
  { to: '/live', label: 'Live' },
  { to: '/gallery', label: 'Gallery' },
  { to: '/challenge', label: 'Challenge' },
  { to: '/dataset', label: 'Dataset' },
  { to: '/leaderboard', label: 'Leaderboard' },
  { to: '/about', label: 'About' },
];

export default function Navbar() {
  const location = useLocation();
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    setOpen(false);
  }, [location.pathname]);

  useEffect(() => {
    if (!open) return;
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setOpen(false);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open]);

  const solid = scrolled || !(location.pathname === '/') || open;

  return (
    <header
      className={`fixed inset-x-0 top-0 z-50 transition-all duration-300 ${
        solid
          ? 'border-b border-white/10 bg-ink/85 backdrop-blur-xl'
          : 'border-b border-transparent bg-gradient-to-b from-navydeep/85 via-ink/35 to-transparent'
      }`}
    >
      <div className="mx-auto flex h-[72px] max-w-7xl items-center justify-between px-5 sm:px-6 lg:px-10">
        <Link to="/" aria-label="KOLLYWOOD AI — home" className="rounded-sm min-h-[44px] flex items-center">
          <Brand />
        </Link>

        <nav className="hidden items-center gap-0.5 lg:flex" aria-label="Primary">
          {LINKS.map((link) => (
            <NavLink
              key={link.to}
              to={link.to}
              end={link.end}
              className={({ isActive }) =>
                `group relative px-3 py-2 text-[11px] font-bold uppercase tracking-[0.19em] transition ${
                  isActive ? 'text-yellow' : 'text-cream/65 hover:text-cream'
                }`
              }
            >
              {({ isActive }) => (
                <>
                  {link.label}
                  <span
                    className={`absolute inset-x-3 -bottom-0.5 h-px origin-left bg-yellow transition-transform duration-300 ${
                      isActive ? 'scale-x-100' : 'scale-x-0 group-hover:scale-x-100'
                    }`}
                    aria-hidden="true"
                  />
                </>
              )}
            </NavLink>
          ))}
        </nav>

        <button
          type="button"
          className="grid h-11 w-11 place-items-center rounded-full border border-white/20 text-cream transition hover:border-yellow hover:text-yellow lg:hidden"
          onClick={() => setOpen((value) => !value)}
          aria-expanded={open}
          aria-controls="mobile-menu"
          aria-label={open ? 'Close menu' : 'Open menu'}
        >
          {open ? <X size={19} /> : <Menu size={19} />}
        </button>
      </div>

      <AnimatePresence>
        {open ? (
          <>
            <motion.button
              key="menu-backdrop"
              type="button"
              tabIndex={-1}
              aria-label="Close menu"
              className="fixed inset-0 top-[72px] z-40 cursor-default bg-ink/70 backdrop-blur-sm lg:hidden"
              onClick={() => setOpen(false)}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
            />
            <motion.nav
              key="menu-panel"
              id="mobile-menu"
              aria-label="Mobile"
              className="fixed inset-x-0 top-[72px] z-50 max-h-[calc(100vh-72px)] overflow-y-auto border-b border-white/10 bg-ink/97 px-6 pb-8 pt-2 backdrop-blur-xl lg:hidden"
              initial={{ opacity: 0, y: -10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.22, ease: 'easeOut' }}
            >
              {LINKS.map((link, index) => (
                <NavLink
                  key={link.to}
                  to={link.to}
                  end={link.end}
                  className={({ isActive }) =>
                    `flex items-center justify-between border-b border-white/10 py-4 transition ${
                      isActive ? 'text-yellow' : 'text-cream/80 hover:text-cream'
                    }`
                  }
                >
                  <span className="flex items-center gap-3.5">
                    <span className="font-display text-lg leading-none text-yellow/70">
                      {String(index + 1).padStart(2, '0')}
                    </span>
                    <span className="font-display text-lg font-semibold">{link.label}</span>
                  </span>
                  <ArrowUpRight size={16} className="text-yellow/70" aria-hidden="true" />
                </NavLink>
              ))}
              <p className="mt-6 text-[10px] font-bold uppercase tracking-[0.24em] text-muted/80">
                Perform the gesture. AI recognises the star.
              </p>
            </motion.nav>
          </>
        ) : null}
      </AnimatePresence>
    </header>
  );
}