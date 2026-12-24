import type { Point2D } from '../../../src/core/types';
import { isFiniteNumber } from '../../../src/core/validation';
import type {
  AnnotatedPoint,
  AnnotationRecord,
  EvaluationTrack,
  PointVisibility,
} from '../annotation';
import {
  CAPTURE_SCHEMA_VERSION,
  validateCaptureAnnotationDocument,
  type CaptureAnnotationDocument,
  type CaptureAnnotationEntry,
  type CaptureMetadata,
} from './schema';

/**
 * Immutable annotation session state for CubeGuide Capture Lab.
 *
 * Key invariants:
 * - Saved annotation coordinates are always natural image pixels.
 * - Fully occluded points always store `point: null`.
 * - `isDirty` is computed strictly by comparing current `entries` against the
 *   last saved/exported/imported baseline snapshot, so undoing back to the
 *   baseline restores a clean (`isDirty === false`) state.
 * - Manual navigation (`selectEntry`, `setActiveSlot`, `setActiveVisibility`)
 *   is kept outside undo history. When an annotation edit itself moves the
 *   active slot or resets visibility (`autoAdvance: true`), that transition is
 *   captured on the `HistoryStep` so undo/redo restores the complete pre/post
 *   action state while always preserving `selectedEntryId` when still present.
 * - Malformed imports are rejected without mutating the current session.
 */

export type AnnotationSlot =
  | { readonly kind: 'corner'; readonly index: 0 | 1 | 2 | 3 }
  | { readonly kind: 'center'; readonly index: 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 };

/**
 * Single undo/redo step. Manual navigation stays out of history; optional
 * `slotTransition` and `visibilityTransition` are recorded ONLY when the
 * annotation action itself changed them (e.g., `autoAdvance: true`).
 */
export interface HistoryStep {
  readonly beforeEntries: readonly CaptureAnnotationEntry[];
  readonly afterEntries: readonly CaptureAnnotationEntry[];
  readonly slotTransition?: {
    readonly before: AnnotationSlot;
    readonly after: AnnotationSlot;
  };
  readonly visibilityTransition?: {
    readonly before: PointVisibility;
    readonly after: PointVisibility;
  };
}

export interface CaptureSessionState {
  readonly datasetId: string;
  readonly track: EvaluationTrack;
  readonly entries: readonly CaptureAnnotationEntry[];
  readonly selectedEntryId: string | null;
  readonly activeSlot: AnnotationSlot;
  readonly activeVisibility: PointVisibility;
  readonly past: readonly HistoryStep[];
  readonly future: readonly HistoryStep[];
  /** Canonical JSON snapshot of `entries` at the last saved/exported/imported baseline. */
  readonly savedBaselineSnapshot: string;
}

const MAX_UNDO_HISTORY = 100;

function emptyCorners(): NonNullable<AnnotationRecord['corners']> {
  return [
    { index: 0, visibility: 'occluded', point: null },
    { index: 1, visibility: 'occluded', point: null },
    { index: 2, visibility: 'occluded', point: null },
    { index: 3, visibility: 'occluded', point: null },
  ];
}

function emptyCenters(): NonNullable<AnnotationRecord['stickerCenters']> {
  return [
    { index: 0, visibility: 'occluded', point: null },
    { index: 1, visibility: 'occluded', point: null },
    { index: 2, visibility: 'occluded', point: null },
    { index: 3, visibility: 'occluded', point: null },
    { index: 4, visibility: 'occluded', point: null },
    { index: 5, visibility: 'occluded', point: null },
    { index: 6, visibility: 'occluded', point: null },
    { index: 7, visibility: 'occluded', point: null },
    { index: 8, visibility: 'occluded', point: null },
  ];
}

function serializeEntriesSnapshot(
  entries: readonly CaptureAnnotationEntry[],
): string {
  return JSON.stringify(entries);
}

/** Creates a fresh, clean session for a single dataset and evaluation track. */
export function createCaptureSession(
  datasetId: string,
  track: EvaluationTrack,
): CaptureSessionState {
  const entries: readonly CaptureAnnotationEntry[] = [];
  return {
    datasetId,
    track,
    entries,
    selectedEntryId: null,
    activeSlot: { kind: 'corner', index: 0 },
    activeVisibility: 'visible',
    past: [],
    future: [],
    savedBaselineSnapshot: serializeEntriesSnapshot(entries),
  };
}

/** True iff current `entries` differ from the last saved/exported/imported baseline. */
export function isSessionDirty(state: CaptureSessionState): boolean {
  return serializeEntriesSnapshot(state.entries) !== state.savedBaselineSnapshot;
}

export function getSelectedEntry(
  state: CaptureSessionState,
): CaptureAnnotationEntry | null {
  if (state.selectedEntryId === null) {
    return null;
  }
  return state.entries.find((e) => e.record.id === state.selectedEntryId) ?? null;
}

function pushHistory(
  state: CaptureSessionState,
  nextEntries: readonly CaptureAnnotationEntry[],
  nextSelectedEntryId: string | null = state.selectedEntryId,
  nextActiveSlot: AnnotationSlot = state.activeSlot,
  nextActiveVisibility: PointVisibility = state.activeVisibility,
  recordCursorTransition = false,
): CaptureSessionState {
  const step: HistoryStep = {
    beforeEntries: state.entries,
    afterEntries: nextEntries,
    ...(recordCursorTransition && nextActiveSlot !== state.activeSlot
      ? {
          slotTransition: {
            before: state.activeSlot,
            after: nextActiveSlot,
          },
        }
      : {}),
    ...(recordCursorTransition && nextActiveVisibility !== state.activeVisibility
      ? {
          visibilityTransition: {
            before: state.activeVisibility,
            after: nextActiveVisibility,
          },
        }
      : {}),
  };
  const nextPast = [...state.past, step];
  if (nextPast.length > MAX_UNDO_HISTORY) {
    nextPast.shift();
  }
  return {
    ...state,
    entries: nextEntries,
    selectedEntryId: nextSelectedEntryId,
    activeSlot: nextActiveSlot,
    activeVisibility: nextActiveVisibility,
    past: nextPast,
    future: [],
  };
}

/** Advances through Corner 0..3 -> Centre 0..8, staying at Centre 8 when reached. */
export function getNextSlot(slot: AnnotationSlot): AnnotationSlot {
  if (slot.kind === 'corner') {
    if (slot.index < 3) {
      return { kind: 'corner', index: (slot.index + 1) as 0 | 1 | 2 | 3 };
    }
    return { kind: 'center', index: 0 };
  }
  if (slot.index < 8) {
    return {
      kind: 'center',
      index: (slot.index + 1) as 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8,
    };
  }
  return slot;
}

export function selectEntry(
  state: CaptureSessionState,
  entryId: string | null,
): CaptureSessionState {
  if (entryId !== null && !state.entries.some((e) => e.record.id === entryId)) {
    return state;
  }
  return { ...state, selectedEntryId: entryId };
}

export function setActiveSlot(
  state: CaptureSessionState,
  slot: AnnotationSlot,
): CaptureSessionState {
  return { ...state, activeSlot: slot };
}

export function setActiveVisibility(
  state: CaptureSessionState,
  visibility: PointVisibility,
): CaptureSessionState {
  return { ...state, activeVisibility: visibility };
}

/** Adds a new entry matching the session's track (rejects duplicate IDs or wrong track). */
export function addEntry(
  state: CaptureSessionState,
  entry: CaptureAnnotationEntry,
): CaptureSessionState {
  if (entry.record.track !== state.track) {
    return state;
  }
  if (state.entries.some((e) => e.record.id === entry.record.id)) {
    return state;
  }
  return pushHistory(
    state,
    [...state.entries, entry],
    entry.record.id,
    { kind: 'corner', index: 0 },
  );
}

/** Removes an entry by ID, recording history so undo restores it cleanly. */
export function removeEntry(
  state: CaptureSessionState,
  entryId: string,
): CaptureSessionState {
  const idx = state.entries.findIndex((e) => e.record.id === entryId);
  if (idx === -1) {
    return state;
  }
  const nextEntries = state.entries.filter((e) => e.record.id !== entryId);
  let nextSelected = state.selectedEntryId;
  if (state.selectedEntryId === entryId) {
    const fallback = nextEntries[Math.min(idx, nextEntries.length - 1)];
    nextSelected = fallback?.record.id ?? null;
  }
  return pushHistory(state, nextEntries, nextSelected, state.activeSlot);
}

function updateSelectedEntry(
  state: CaptureSessionState,
  updater: (entry: CaptureAnnotationEntry) => CaptureAnnotationEntry,
  options?: {
    readonly nextSlot?: AnnotationSlot;
    readonly nextVisibility?: PointVisibility;
    readonly recordCursorTransition?: boolean;
  },
): CaptureSessionState {
  if (state.selectedEntryId === null) {
    return state;
  }
  const idx = state.entries.findIndex((e) => e.record.id === state.selectedEntryId);
  if (idx === -1) {
    return state;
  }
  const current = state.entries[idx]!;
  const updated = updater(current);
  if (updated === current) {
    return state;
  }
  const nextEntries = [...state.entries];
  nextEntries[idx] = updated;
  return pushHistory(
    state,
    nextEntries,
    state.selectedEntryId,
    options?.nextSlot ?? state.activeSlot,
    options?.nextVisibility ?? state.activeVisibility,
    options?.recordCursorTransition ?? false,
  );
}

function isValidNaturalPoint(
  point: Point2D,
  width: number,
  height: number,
): boolean {
  return (
    isFiniteNumber(point.x) &&
    isFiniteNumber(point.y) &&
    point.x >= 0 &&
    point.x < width &&
    point.y >= 0 &&
    point.y < height
  );
}

/**
 * Sets a corner (0..3) or sticker centre (0..8) in natural image coordinates.
 * When `visibility === 'occluded'`, `point` is forced to `null` (never invented).
 */
export function setAnnotatedSlot(
  state: CaptureSessionState,
  slot: AnnotationSlot,
  visibility: PointVisibility,
  point: Point2D | null,
  updatedAtIso: string,
  options?: { readonly autoAdvance?: boolean },
): CaptureSessionState {
  const autoAdvance = options?.autoAdvance ?? false;
  return updateSelectedEntry(
    state,
    (entry) => {
      if (!entry.record.isCubePresent) {
        return entry;
      }

      let storedPoint: Point2D | null = null;
      if (visibility === 'occluded') {
        storedPoint = null;
      } else {
        if (
          point === null ||
          !isValidNaturalPoint(point, entry.record.imageWidth, entry.record.imageHeight)
        ) {
          return entry;
        }
        storedPoint = { x: point.x, y: point.y };
      }

      if (slot.kind === 'corner') {
        const base = entry.record.corners ?? emptyCorners();
        const nextCorners = [...base] as [
          AnnotatedPoint,
          AnnotatedPoint,
          AnnotatedPoint,
          AnnotatedPoint,
        ];
        nextCorners[slot.index] = {
          index: slot.index,
          visibility,
          point: storedPoint,
        };
        return {
          record: { ...entry.record, corners: nextCorners },
          metadata: { ...entry.metadata, updatedAtIso },
        };
      }

      const base = entry.record.stickerCenters ?? emptyCenters();
      const nextCenters: [
        AnnotatedPoint,
        AnnotatedPoint,
        AnnotatedPoint,
        AnnotatedPoint,
        AnnotatedPoint,
        AnnotatedPoint,
        AnnotatedPoint,
        AnnotatedPoint,
        AnnotatedPoint,
      ] = [
        base[0],
        base[1],
        base[2],
        base[3],
        base[4],
        base[5],
        base[6],
        base[7],
        base[8],
      ];
      nextCenters[slot.index] = {
        index: slot.index,
        visibility,
        point: storedPoint,
      };
      return {
        record: { ...entry.record, stickerCenters: nextCenters },
        metadata: { ...entry.metadata, updatedAtIso },
      };
    },
    {
      nextSlot: autoAdvance ? getNextSlot(slot) : state.activeSlot,
      // When auto-advancing after an occluded or partial click, reset the next
      // slot's default visibility to 'visible' and record the cursor transition
      // on the HistoryStep so undo/redo restores the complete pre/post action state.
      nextVisibility: autoAdvance ? 'visible' : state.activeVisibility,
      recordCursorTransition: autoAdvance,
    },
  );
}

/** Toggles whether a cube is present on the active frame (clearing points on negative frames). */
export function setCubePresent(
  state: CaptureSessionState,
  isCubePresent: boolean,
  updatedAtIso: string,
): CaptureSessionState {
  return updateSelectedEntry(state, (entry) => {
    if (entry.record.isCubePresent === isCubePresent) {
      return entry;
    }
    return {
      record: {
        ...entry.record,
        isCubePresent,
        corners: isCubePresent ? emptyCorners() : null,
        stickerCenters: isCubePresent ? emptyCenters() : null,
      },
      metadata: { ...entry.metadata, updatedAtIso },
    };
  });
}

/** Updates mutable metadata fields (e.g., lightingNote, cubeProfile, conditionGroup). */
export function updateEntryMetadata(
  state: CaptureSessionState,
  patch: {
    readonly conditionGroup?: string;
    readonly notes?: string;
    readonly metadata?: Partial<
      Pick<
        CaptureMetadata,
        'lightingNote' | 'annotationPass' | 'cubeProfile' | 'updatedAtIso'
      >
    >;
  },
): CaptureSessionState {
  return updateSelectedEntry(state, (entry) => ({
    record: {
      ...entry.record,
      ...(patch.conditionGroup !== undefined
        ? { conditionGroup: patch.conditionGroup }
        : {}),
      ...(patch.notes !== undefined ? { notes: patch.notes } : {}),
    },
    metadata: {
      ...entry.metadata,
      ...(patch.metadata ?? {}),
    },
  }));
}

/**
 * Undo restores previous `entries` (plus `activeSlot` / `activeVisibility` if the
 * undone action itself moved them via `autoAdvance`). Manual navigation stays
 * outside history and is preserved on normal edits. `selectedEntryId` is
 * preserved whenever the selected entry still exists.
 */
export function undo(state: CaptureSessionState): CaptureSessionState {
  if (state.past.length === 0) {
    return state;
  }
  const step = state.past[state.past.length - 1]!;
  const nextPast = state.past.slice(0, -1);
  const previousEntries = step.beforeEntries;
  const stillSelected =
    state.selectedEntryId !== null &&
    previousEntries.some((e) => e.record.id === state.selectedEntryId)
      ? state.selectedEntryId
      : (previousEntries[0]?.record.id ?? null);

  return {
    ...state,
    entries: previousEntries,
    selectedEntryId: stillSelected,
    activeSlot: step.slotTransition?.before ?? state.activeSlot,
    activeVisibility: step.visibilityTransition?.before ?? state.activeVisibility,
    past: nextPast,
    future: [step, ...state.future],
  };
}

/**
 * Redo reapplies undone `entries` (plus `activeSlot` / `activeVisibility` if the
 * redone action itself moved them via `autoAdvance`). `selectedEntryId` is
 * preserved whenever the selected entry still exists.
 */
export function redo(state: CaptureSessionState): CaptureSessionState {
  if (state.future.length === 0) {
    return state;
  }
  const step = state.future[0]!;
  const nextFuture = state.future.slice(1);
  const nextEntries = step.afterEntries;
  const stillSelected =
    state.selectedEntryId !== null &&
    nextEntries.some((e) => e.record.id === state.selectedEntryId)
      ? state.selectedEntryId
      : (nextEntries[0]?.record.id ?? null);

  return {
    ...state,
    entries: nextEntries,
    selectedEntryId: stillSelected,
    activeSlot: step.slotTransition?.after ?? state.activeSlot,
    activeVisibility: step.visibilityTransition?.after ?? state.activeVisibility,
    past: [...state.past, step],
    future: nextFuture,
  };
}

/** Marks current `entries` as the clean saved/exported baseline. */
export function markSessionSaved(state: CaptureSessionState): CaptureSessionState {
  return {
    ...state,
    savedBaselineSnapshot: serializeEntriesSnapshot(state.entries),
  };
}

/** Exports current session into a versioned `CaptureAnnotationDocument`. */
export function exportCaptureDocument(
  state: CaptureSessionState,
  exportedAtIso: string,
): CaptureAnnotationDocument {
  return {
    schemaVersion: CAPTURE_SCHEMA_VERSION,
    datasetId: state.datasetId,
    track: state.track,
    exportedAtIso,
    entries: state.entries,
  };
}

/**
 * Imports and validates a `CaptureAnnotationDocument`.
 * On any validation failure, returns the original session state untouched.
 */
export function importCaptureDocument(
  state: CaptureSessionState,
  rawDocument: unknown,
):
  | { readonly ok: true; readonly state: CaptureSessionState }
  | { readonly ok: false; readonly errors: readonly string[]; readonly state: CaptureSessionState } {
  const result = validateCaptureAnnotationDocument(rawDocument);
  if (!result.ok) {
    return { ok: false, errors: result.errors, state };
  }
  const doc = result.value;
  return {
    ok: true,
    state: {
      datasetId: doc.datasetId,
      track: doc.track,
      entries: doc.entries,
      selectedEntryId: doc.entries[0]?.record.id ?? null,
      activeSlot: { kind: 'corner', index: 0 },
      activeVisibility: 'visible',
      past: [],
      future: [],
      savedBaselineSnapshot: serializeEntriesSnapshot(doc.entries),
    },
  };
}
