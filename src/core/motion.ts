/**
 * Reduced-motion preference for animated renderers. False outside a browser.
 */
const QUERY = '(prefers-reduced-motion: reduce)';

let mql: MediaQueryList | null = null;
let current = false;

function media(): void {
  if (mql || typeof window === 'undefined' || typeof window.matchMedia !== 'function') return;
  mql = window.matchMedia(QUERY);
  current = mql.matches;
  mql.addEventListener('change', e => { current = e.matches; });
}

/** True when the OS asks for reduced motion. Cheap enough to read every frame. */
export function prefersReducedMotion(): boolean {
  media();
  return current;
}

/** Scale of the beat pulse under reduced motion. */
export const REDUCED_PULSE = 0.25;
