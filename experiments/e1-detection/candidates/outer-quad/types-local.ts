import type { Point2D, Quad } from '../../../../src/core/types';
import type { OuterQuadCandidate } from '../types';

/**
 * Shared local re-export helper so `scoring.ts` stays concise while importing
 * strictly from `../types`.
 */
export type { EdgeMapInput, GeometryCandidateScore, GridSupportMetrics, OuterQuadCandidate, OuterQuadSource } from '../types';
export type { Point2D, Quad };
export type OuterQuadCandidateList = readonly OuterQuadCandidate[];
