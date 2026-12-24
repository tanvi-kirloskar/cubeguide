import type { ExperimentSummary } from './types';

/**
 * Current Phase 0 experiment registry displayed on the engineering dashboard.
 * Status values must reflect verified progress only.
 */
export const PHASE_0_EXPERIMENTS: readonly ExperimentSummary[] = [
  {
    id: 'E1',
    title: 'Cube Detection & Tracking',
    status: 'in_progress',
    statusLabel: 'In progress (E1.1a Stage 2).',
    summary:
      'Evaluate whether classical browser-based computer vision can detect a cube face, localize its four corners, and maintain stable geometry across consecutive frames.',
    provisionalGate:
      'Provisional audit gate (not achieved): corner error < 10% of sticker-cell width on >= 90% of steady frames with near-zero confident false faces.',
    plannedInputs: 'Recorded clips, public datasets, and synthetic quad fixtures.',
  },
  {
    id: 'E2',
    title: 'Sticker Colour Recognition',
    status: 'not_started',
    statusLabel: 'Not started.',
    summary:
      'Evaluate whether robust central sampling, centre-sticker calibration, and CIELAB distance classification can distinguish all nine stickers across lighting conditions.',
    provisionalGate:
      'Provisional audit gate (not achieved): >= 98% per-sticker accuracy and 90% of scans needing <= 2 manual corrections.',
    plannedInputs: 'Labelled face images, lighting variants, and synthetic RGB/Lab fixtures.',
  },
];
