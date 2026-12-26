/**
 * Shared pan / zoom model for every fractal style.
 *
 * World units: at zoom 1, one world unit = half of the view's shorter side (so the region
 * [-1, 1]² is the largest centred square). `x, y` is the world point at the view centre
 * (y grows downwards, like the screen). Renderers map world units into their own space.
 *
 *   const vc = new ViewController({ maxZoom: 4000 });
 *   const detach = vc.attach(element, () => wake());   // pointer / wheel / pinch / dblclick
 *   vc.step(dt);                                          // eases animated zooms; true while moving
 *   vc.state  → { x, y, zoom }
 *
 * Two interaction modes (see `interaction`, set per style from src/render/registry.ts):
 *  - 'pan-zoom' (2D styles): drag pans, wheel / pinch / double-click zoom about the pointer.
 *  - 'orbit' (3D styles): the same gestures drive a camera instead. `state` is reinterpreted as
 *      x    = yaw input   (drag right → x decreases by dx / unit; NOT scaled by zoom; unbounded)
 *      y    = pitch input (drag down  → y decreases by dy / unit; clamped to ±ORBIT_PITCH_LIMIT)
 *      zoom = dolly       (wheel / pinch about the centre, never about the pointer)
 *    and double-click animates back to HOME_VIEW. `unit` = half the inset frame's shorter side in
 *    CSS px, so dragging across that half-side changes x or y by exactly 1. The renderer maps these
 *    to its camera (e.g. yaw = home + x·π, pitch = home − y·π/2, distance ∝ 1/√zoom).
 *
 * Rotation (pan-zoom styles that set `rotatable`, e.g. Julia): `rot` turns the drawing clockwise on
 * screen by that many radians about the view centre. A world offset d appears at the screen offset
 * s = R(rot)·d·unit·zoom (R the usual rotation matrix, applied in y-down coordinates). Renderers
 * that are not rotatable never see a non-zero `rot` (the controller keeps it at 0 for them).
 */

export interface ViewState {
  x: number;
  y: number;
  zoom: number;
  /** Clockwise rotation of the drawing on screen, radians (0 / absent = upright). */
  rot?: number;
}

/** Rotate a screen offset into world axes (undo the drawing's rotation): R(−rot)·(sx, sy). */
function unrotate(sx: number, sy: number, rot: number | undefined): { x: number; y: number } {
  if (!rot) return { x: sx, y: sy };
  const c = Math.cos(rot), s = Math.sin(rot);
  return { x: c * sx + s * sy, y: -s * sx + c * sy };
}

export const HOME_VIEW: Readonly<ViewState> = { x: 0, y: 0, zoom: 1 };

/** Space kept clear of the drawing (CSS px), e.g. for overlay chrome. */
export interface Insets {
  top: number;
  right: number;
  bottom: number;
  left: number;
}

export const NO_INSETS: Readonly<Insets> = { top: 0, right: 0, bottom: 0, left: 0 };

/**
 * The drawing frame inside a canvas: the world origin sits at (cx, cy) and one world unit is
 * `half` pixels at zoom 1 (half of the inset rectangle's shorter side). Units are whatever the
 * width / height / insets were given in (CSS or device px).
 */
export interface ViewFrame {
  cx: number;
  cy: number;
  half: number;
}

/** Frame for a `width × height` area with optional insets (all in the same units). */
export function frameFor(width: number, height: number, insets: Insets = NO_INSETS, scale = 1): ViewFrame {
  const l = Math.max(0, insets.left) * scale, r = Math.max(0, insets.right) * scale;
  const t = Math.max(0, insets.top) * scale, b = Math.max(0, insets.bottom) * scale;
  // never let the insets eat more than 70% of a side
  const w = Math.max(width * 0.3, width - l - r);
  const h = Math.max(height * 0.3, height - t - b);
  const ox = width - l - r < width * 0.3 ? (width - w) / 2 : l;
  const oy = height - t - b < height * 0.3 ? (height - h) / 2 : t;
  return { cx: ox + w / 2, cy: oy + h / 2, half: Math.max(1, Math.min(w, h) / 2) };
}

export type ViewInteraction = 'pan-zoom' | 'orbit';

/** Orbit mode: |y| never exceeds this (with pitch = −y·π/2 that is ±1.3 rad, short of the poles). */
export const ORBIT_PITCH_LIMIT = 0.83;
/** Orbit mode: yaw input is effectively unbounded (kept finite only so state stays sane). */
const ORBIT_YAW_LIMIT = 1e6;

export interface ViewOptions {
  minZoom?: number;
  maxZoom?: number;
  /** How far the centre may wander from the origin, in world units at zoom 1. */
  panLimit?: number;
  /** 'pan-zoom' (default) or 'orbit' (3D camera input, see the file comment). */
  interaction?: ViewInteraction;
}

interface Anchor {
  /** world point that must stay under `screen` */
  wx: number;
  wy: number;
  /** screen offset from the view centre in CSS px */
  sx: number;
  sy: number;
}

const ZOOM_EASE = 14; // 1/s
const PAN_EASE = 10;
const ROT_EASE = 12;

export class ViewController {
  /** Displayed state. */
  state: ViewState = { ...HOME_VIEW };
  /** Where an animation is heading. */
  private target: ViewState = { ...HOME_VIEW };
  private anchor: Anchor | null = null;
  private animating = false;
  minZoom: number;
  maxZoom: number;
  panLimit: number;
  /** How gestures map to the state (see the file comment). Change it via configure(). */
  interaction: ViewInteraction;
  /** True while a pointer is down or a wheel gesture is recent. */
  interacting = false;
  dragging = false;
  private wheelTimer = 0;
  private el: HTMLElement | null = null;
  private onChange: () => void = () => {};
  private pointers = new Map<number, { x: number; y: number }>();
  private lastPinch: { d: number; mx: number; my: number } | null = null;
  private moved = 0;
  /** Chrome insets (CSS px): the home view is fitted to the rectangle inside them. */
  insets: Insets = { ...NO_INSETS };
  /** Whether the current style draws `rot` (otherwise it is held at 0). */
  rotatable = false;
  /** Where the rotation is easing to (radians, unbounded so turns always go the short way chosen). */
  private rotTarget = 0;

  constructor(opts: ViewOptions = {}) {
    this.minZoom = opts.minZoom ?? 0.5;
    this.maxZoom = opts.maxZoom ?? 400;
    this.panLimit = opts.panLimit ?? 3;
    this.interaction = opts.interaction ?? 'pan-zoom';
  }

  /**
   * Switch style limits / interaction. When the interaction kind changes, the view jumps home
   * (a 2D pan offset means nothing to an orbit camera and vice versa); otherwise the current view is
   * kept and only clamped to the new limits.
   */
  configure(opts: { minZoom?: number; maxZoom: number; interaction: ViewInteraction; rotatable?: boolean }): void {
    const kindChanged = opts.interaction !== this.interaction;
    const rotChanged = !!opts.rotatable !== this.rotatable;
    this.interaction = opts.interaction;
    this.rotatable = !!opts.rotatable;
    this.minZoom = opts.minZoom ?? 0.5;
    this.maxZoom = opts.maxZoom;
    if (!this.rotatable) this.rotTarget = 0;
    if (kindChanged) { this.set(HOME_VIEW); return; }
    const c = this.clampState(this.state);
    if (rotChanged || c.zoom !== this.state.zoom || c.x !== this.state.x || c.y !== this.state.y) this.set(c);
  }

  /** Current rotation in radians (0 when the style is not rotatable). */
  get rotation(): number {
    return this.rotatable ? this.state.rot ?? 0 : 0;
  }

  /** The rotation being eased to (radians). */
  get rotationTarget(): number {
    return this.rotatable ? this.rotTarget : 0;
  }

  /** Turn the drawing clockwise by `rad` (animated). */
  rotateBy(rad: number): void {
    if (!this.rotatable) return;
    this.rotateTo(this.rotTarget + rad);
  }

  /** Turn to an absolute angle (radians, clockwise), the short way round. Animated. */
  rotateTo(rad: number): void {
    if (!this.rotatable) return;
    const cur = this.rotTarget;
    let d = (rad - cur) % (2 * Math.PI);
    if (d > Math.PI) d -= 2 * Math.PI;
    if (d < -Math.PI) d += 2 * Math.PI;
    this.rotTarget = cur + d;
    this.animating = true;
    this.onChange();
  }

  /** The drawing frame in CSS px relative to the element's top-left. */
  frame(): ViewFrame {
    if (!this.el) return { cx: 0, cy: 0, half: 1 };
    const r = this.el.getBoundingClientRect();
    return frameFor(r.width, r.height, this.insets);
  }

  /** Half the inset rectangle's shorter side in CSS px (the world→px scale at zoom 1). */
  private unit(): number {
    return this.frame().half;
  }

  /** Screen offset (CSS px from the frame centre) → world point, using the displayed state. */
  screenToWorld(sx: number, sy: number, s: ViewState = this.state): { x: number; y: number } {
    const u = this.unit() * s.zoom;
    const d = unrotate(sx, sy, s.rot);
    return { x: s.x + d.x / u, y: s.y + d.y / u };
  }

  private local(e: { clientX: number; clientY: number }): { sx: number; sy: number } {
    const r = this.el!.getBoundingClientRect();
    const f = frameFor(r.width, r.height, this.insets);
    return { sx: e.clientX - r.left - f.cx, sy: e.clientY - r.top - f.cy };
  }

  private clampState(s: ViewState): ViewState {
    const zoom = Math.min(this.maxZoom, Math.max(this.minZoom, s.zoom));
    const rot = this.rotatable && this.interaction === 'pan-zoom' ? s.rot ?? 0 : 0;
    if (this.interaction === 'orbit') {
      return {
        zoom,
        x: Math.max(-ORBIT_YAW_LIMIT, Math.min(ORBIT_YAW_LIMIT, s.x)),
        y: Math.max(-ORBIT_PITCH_LIMIT, Math.min(ORBIT_PITCH_LIMIT, s.y)),
      };
    }
    const lim = this.panLimit;
    return { zoom, rot, x: Math.max(-lim, Math.min(lim, s.x)), y: Math.max(-lim, Math.min(lim, s.y)) };
  }

  /** Set the state immediately (cancels animation). */
  set(s: ViewState): void {
    this.state = this.clampState(s);
    this.rotTarget = this.state.rot ?? 0;
    this.target = { ...this.state };
    this.anchor = null;
    this.animating = false;
    this.onChange();
  }

  /** Animate back to the home view. The rotation is kept (it has its own control). */
  reset(animated = true): void {
    const rot = this.rotation;
    if (!animated) { this.set({ ...HOME_VIEW, rot }); return; }
    this.anchor = null;
    this.target = { ...HOME_VIEW, rot };
    this.animating = true;
    this.onChange();
  }

  /**
   * Change coordinates without moving anything on screen: world point p becomes
   * scale·R(−turn)·(p − (x, y)), and the drawing turns by `turn` to compensate. The state, a running
   * animation and its anchor all go along. A host uses it to keep this controller's numbers near
   * {0, 0, 1} however deep the picture is (deepPilot.ts).
   */
  rechart(x: number, y: number, scale: number, turn = 0): void {
    const c = Math.cos(turn), s = Math.sin(turn);
    const map = (p: { x: number; y: number }) => {
      const dx = (p.x - x) * scale, dy = (p.y - y) * scale;
      return { x: c * dx + s * dy, y: c * dy - s * dx };
    };
    const view = (v: ViewState): ViewState => ({ ...map(v), zoom: v.zoom / scale, rot: (v.rot ?? 0) + turn });
    this.state = view(this.state);
    this.target = view(this.target);
    if (this.anchor) { const w = map({ x: this.anchor.wx, y: this.anchor.wy }); this.anchor = { ...this.anchor, wx: w.x, wy: w.y }; }
    if (turn) this.animating = true; // ease back to the rotation that was asked for
  }

  /** Move the centre by (dx, dy) world units and magnify, at once. Ends any animation. */
  nudge(dx: number, dy: number, zoom: number): void {
    this.anchor = null;
    this.state = this.clampState({ ...this.state, x: this.state.x + dx, y: this.state.y + dy, zoom: this.state.zoom * zoom });
    this.target = { ...this.state };
  }

  isHome(): boolean {
    const s = this.state;
    return Math.abs(s.x) < 1e-6 && Math.abs(s.y) < 1e-6 && Math.abs(s.zoom - 1) < 1e-6 && !this.animating;
  }

  /** Zoom by `factor` keeping the screen point (offset from centre, CSS px) fixed. Animated. */
  zoomAt(factor: number, sx = 0, sy = 0, animated = true): void {
    const base = this.animating ? this.target : this.state;
    const nz = Math.min(this.maxZoom, Math.max(this.minZoom, base.zoom * factor));
    if (this.interaction === 'orbit') {
      // dolly about the centre: the camera direction never changes with the pointer position
      this.anchor = null;
      this.target = this.clampState({ ...base, zoom: nz });
      if (animated) this.animating = true;
      else { this.state = { ...this.state, zoom: this.target.zoom }; this.target = { ...this.state }; this.animating = false; }
      this.onChange();
      return;
    }
    // anchor in terms of the displayed state, so the point under the cursor stays put
    const w = this.screenToWorld(sx, sy, this.state);
    this.anchor = { wx: w.x, wy: w.y, sx, sy };
    const u = this.unit();
    const d = unrotate(sx, sy, this.state.rot);
    this.target = this.clampState({ zoom: nz, rot: this.state.rot, x: w.x - d.x / (u * nz), y: w.y - d.y / (u * nz) });
    if (animated) {
      this.animating = true;
    } else {
      this.state = { ...this.target };
      this.anchor = null;
      this.animating = false;
    }
    this.onChange();
  }

  /** Pan by a screen delta (CSS px). Immediate. In orbit mode: rotate (not scaled by zoom). */
  panBy(dx: number, dy: number): void {
    const u = this.unit() * (this.interaction === 'orbit' ? 1 : this.state.zoom);
    this.anchor = null;
    this.animating = false;
    const d = this.interaction === 'orbit' ? { x: dx, y: dy } : unrotate(dx, dy, this.state.rot);
    this.state = this.clampState({ ...this.state, x: this.state.x - d.x / u, y: this.state.y - d.y / u });
    this.target = { ...this.state };
    this.onChange();
  }

  /** Advance animations by dt seconds. Returns true while the view is still moving. */
  step(dt: number): boolean {
    if (!this.animating) return false;
    dt = Math.min(dt, 0.1);
    const kr = 1 - Math.exp(-ROT_EASE * dt);
    const rot0 = this.state.rot ?? 0;
    let rot = rot0 + (this.rotTarget - rot0) * kr;
    const rotDone = Math.abs(this.rotTarget - rot) < 1e-3;
    if (rotDone) rot = this.rotTarget;
    const kz = 1 - Math.exp(-ZOOM_EASE * dt);
    const lz = Math.log(this.state.zoom);
    const tz = Math.log(this.target.zoom);
    const zoom = Math.exp(lz + (tz - lz) * kz);
    let x: number, y: number;
    if (this.anchor) {
      const u = this.unit() * zoom;
      const d = unrotate(this.anchor.sx, this.anchor.sy, rot);
      const c = this.clampState({ zoom, x: this.anchor.wx - d.x / u, y: this.anchor.wy - d.y / u });
      x = c.x;
      y = c.y;
      // The pan limit engaged: the anchored point can no longer stay under the cursor, so hand
      // over to plain easing towards the (clamped) target instead of chasing an unreachable spot.
      if (c.x !== this.anchor.wx - d.x / u || c.y !== this.anchor.wy - d.y / u) {
        this.anchor = null;
      }
    } else {
      const kp = 1 - Math.exp(-PAN_EASE * dt);
      x = this.state.x + (this.target.x - this.state.x) * kp;
      y = this.state.y + (this.target.y - this.state.y) * kp;
    }
    this.state = { x, y, zoom, rot };
    // Settled once the zoom has converged: an anchored zoom lands on its target by construction
    // (snap the last sub-pixel, also if the frame changed size mid-animation); a plain pan must be
    // within a quarter pixel too. Never animate forever.
    const zoomDone = Math.abs(tz - Math.log(zoom)) < 1e-3;
    const done = rotDone && zoomDone && (
      this.anchor !== null ||
      (Math.abs(this.target.x - x) * this.unit() * zoom < 0.25 &&
        Math.abs(this.target.y - y) * this.unit() * zoom < 0.25)
    );
    if (done) {
      this.state = { ...this.target, rot: this.rotTarget };
      this.animating = false;
      this.anchor = null;
    }
    return true;
  }

  get busy(): boolean {
    return this.animating || this.interacting;
  }

  /** Wire pointer, wheel, pinch and double-click on `el`. `onChange` fires on every view change. */
  attach(el: HTMLElement, onChange: () => void): () => void {
    this.el = el;
    this.onChange = onChange;

    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const { sx, sy } = this.local(e);
      // trackpad pinch arrives as ctrl+wheel with small deltas; mouse wheels give ~100 per notch
      const unit = e.deltaMode === 1 ? 33 : e.deltaMode === 2 ? 400 : 1;
      const dy = e.deltaY * unit;
      const k = e.ctrlKey ? 0.012 : 0.0022;
      const factor = Math.exp(-Math.max(-300, Math.min(300, dy)) * k);
      this.setInteracting(true);
      window.clearTimeout(this.wheelTimer);
      this.wheelTimer = window.setTimeout(() => this.setInteracting(false), 180);
      this.zoomAt(factor, sx, sy, true);
    };

    const onDown = (e: PointerEvent) => {
      if (e.pointerType === 'mouse' && e.button !== 0) return;
      el.setPointerCapture(e.pointerId);
      this.pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
      this.moved = 0;
      this.lastPinch = null;
      this.animating = false;
      this.anchor = null;
      this.target = { ...this.state };
      this.rotTarget = this.state.rot ?? 0; // a grab stops a turn where it is
      this.setInteracting(true);
    };

    const onMove = (e: PointerEvent) => {
      const prev = this.pointers.get(e.pointerId);
      if (!prev) return;
      const cur = { x: e.clientX, y: e.clientY };
      this.pointers.set(e.pointerId, cur);
      if (this.pointers.size === 1) {
        const dx = cur.x - prev.x, dy = cur.y - prev.y;
        this.moved += Math.abs(dx) + Math.abs(dy);
        if (this.moved > 3 && !this.dragging) { this.dragging = true; el.classList.add('is-dragging'); }
        if (this.dragging) this.panBy(dx, dy);
      } else if (this.pointers.size === 2) {
        const [a, b] = [...this.pointers.values()];
        const d = Math.hypot(a.x - b.x, a.y - b.y);
        const mid = this.local({ clientX: (a.x + b.x) / 2, clientY: (a.y + b.y) / 2 });
        if (this.lastPinch) {
          this.panBy(mid.sx - this.lastPinch.mx, mid.sy - this.lastPinch.my);
          if (this.lastPinch.d > 0) this.zoomAt(d / this.lastPinch.d, mid.sx, mid.sy, false);
        }
        this.lastPinch = { d, mx: mid.sx, my: mid.sy };
        this.moved += 10;
      }
    };

    const onUp = (e: PointerEvent) => {
      if (!this.pointers.has(e.pointerId)) return;
      this.pointers.delete(e.pointerId);
      if (el.hasPointerCapture(e.pointerId)) el.releasePointerCapture(e.pointerId);
      this.lastPinch = null;
      if (this.pointers.size === 0) {
        this.dragging = false;
        el.classList.remove('is-dragging');
        this.setInteracting(false);
      }
    };

    const onDbl = (e: MouseEvent) => {
      e.preventDefault();
      if (this.interaction === 'orbit') { this.reset(true); return; }
      const { sx, sy } = this.local(e);
      this.zoomAt(e.shiftKey || e.altKey ? 0.5 : 2, sx, sy, true);
    };

    el.addEventListener('wheel', onWheel, { passive: false });
    el.addEventListener('pointerdown', onDown);
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
    el.addEventListener('dblclick', onDbl);
    return () => {
      window.clearTimeout(this.wheelTimer);
      el.removeEventListener('wheel', onWheel);
      el.removeEventListener('pointerdown', onDown);
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('pointercancel', onUp);
      el.removeEventListener('dblclick', onDbl);
      el.classList.remove('is-dragging');
      this.pointers.clear();
      this.el = null;
      this.onChange = () => {};
    };
  }

  /** Bind to an element for coordinate math only (non-interactive views). */
  bind(el: HTMLElement | null): void {
    this.el = el;
  }

  private setInteracting(v: boolean) {
    if (this.interacting === v) return;
    this.interacting = v;
    this.onChange();
  }
}
