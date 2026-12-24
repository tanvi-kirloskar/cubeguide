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
 * - Undo/redo history is strictly scoped **per image entry** (`historyByEntryId`).
 *   Editing, undoing, redoing, or removing one image can never modify or discard
 *   another image's annotations or history. Switching images preserves each
 *   image's independent past/future stacks.
 * - Queue structural actions (`addEntry`, `removeEntry`) do not push onto any
 *   image's annotation history; removing an entry cleanly discards only its own
 *   history stack.
 * - Active annotation slot is stored **per image entry** (`activeSlotByEntryId`)
 *   so switching between images preserves each image's editing cursor rather than
 *   carrying one image's slot into another. `state.activeSlot` mirrors the
 *   selected entry's slot for backward compatibility.
 * - `activeVisibility` is intentionally a **tool preference** (like a brush mode),
 *   not an undoable history step on its own. Manual clicks on Visible/Partial
 *   stay outside history; only edits that reset visibility via `autoAdvance: true`
 *   record a `visibilityTransition` so undoing that edit restores the mode that
 *   produced it.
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
 * Single per-image annotation undo/redo step. Manual navigation stays out of
 * history; optional `slotTransition` and `visibilityTransition` are recorded
 * ONLY when the annotation action itself changed them (e.g., `autoAdvance: true`).
 */
export interface HistoryStep {
  readonly entryId: string;
  readonly beforeEntry: CaptureAnnotationEntry;
  readonly afterEntry: CaptureAnnotationEntry;
  readonly slotTransition?: {
    readonly before: AnnotationSlot;
    readonly after: AnnotationSlot;
  };
  readonly visibilityTransition?: {
    readonly before: PointVisibility;
    readonly after: PointVisibility;
  };
}

/** Independent undo/redo stacks for a single image entry. */
export interface EntryHistoryStack {
  readonly past: readonly HistoryStep[];
  readonly future: readonly HistoryStep[];
}

export interface CaptureSessionState {
  readonly datasetId: string;
  readonly track: EvaluationTrack;
  readonly entries: readonly CaptureAnnotationEntry[];
  readonly selectedEntryId: string | null;
  readonly activeSlot: AnnotationSlot;
  readonly activeVisibility: PointVisibility;
  /** Per-image active annotation slot keyed by `entry.record.id`. */
  readonly activeSlotByEntryId: Readonly<Record<string, AnnotationSlot>>;
  /** Per-image undo/redo stacks keyed by `entry.record.id`. */
  readonly historyByEntryId: Readonly<Record<string, EntryHistoryStack>>;
  /** Canonical JSON snapshot of `entries` at the last saved/exported/imported baseline. */
  readonly savedBaselineSnapshot: string;
}

const MAX_UNDO_HISTORY = 100;
const EMPTY_HISTORY: EntryHistoryStack = { past: [], future: [] };
const DEFAULT_ACTIVE_SLOT: AnnotationSlot = { kind: 'corner', index: 0 };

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
    activeSlot: DEFAULT_ACTIVE_SLOT,
    activeVisibility: 'visible',
    activeSlotByEntryId: {},
    historyByEntryId: {},
    savedBaselineSnapshot: serializeEntriesSnapshot(entries),
  };
}

/** Returns the remembered active slot for `entryId` (defaults to Corner 0). */
export function getEntryActiveSlot(
  state: CaptureSessionState,
  entryId: string | null = state.selectedEntryId,
): AnnotationSlot {
  if (
    entryId === null ||
    !Object.prototype.hasOwnProperty.call(state.activeSlotByEntryId, entryId)
  ) {
    return DEFAULT_ACTIVE_SLOT;
  }
  return state.activeSlotByEntryId[entryId] ?? DEFAULT_ACTIVE_SLOT;
}

/** Returns the independent undo/redo stack for `entryId` (default: selected entry). */
export function getEntryHistory(
  state: CaptureSessionState,
  entryId: string | null = state.selectedEntryId,
): EntryHistoryStack {
  if (
    entryId === null ||
    !Object.prototype.hasOwnProperty.call(state.historyByEntryId, entryId)
  ) {
    return EMPTY_HISTORY;
  }
  return state.historyByEntryId[entryId] ?? EMPTY_HISTORY;
}

/** True iff the currently selected image has an undo step available. */
export function canUndo(state: CaptureSessionState): boolean {
  return getEntryHistory(state).past.length > 0;
}

/** True iff the currently selected image has a redo step available. */
export function canRedo(state: CaptureSessionState): boolean {
  return getEntryHistory(state).future.length > 0;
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

function pushEntryHistory(
  state: CaptureSessionState,
  entryId: string,
  beforeEntry: CaptureAnnotationEntry,
  afterEntry: CaptureAnnotationEntry,
  nextEntries: readonly CaptureAnnotationEntry[],
  nextActiveSlot: AnnotationSlot = state.activeSlot,
  nextActiveVisibility: PointVisibility = state.activeVisibility,
  recordCursorTransition = false,
): CaptureSessionState {
  const step: HistoryStep = {
    entryId,
    beforeEntry,
    afterEntry,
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
  const currentHistory = getEntryHistory(state, entryId);
  const nextPast = [...currentHistory.past, step];
  if (nextPast.length > MAX_UNDO_HISTORY) {
    nextPast.shift();
  }
  return {
    ...state,
    entries: nextEntries,
    activeSlot: nextActiveSlot,
    activeVisibility: nextActiveVisibility,
    activeSlotByEntryId: {
      ...state.activeSlotByEntryId,
      [entryId]: nextActiveSlot,
    },
    historyByEntryId: {
      ...state.historyByEntryId,
      [entryId]: { past: nextPast, future: [] },
    },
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
  return {
    ...state,
    selectedEntryId: entryId,
    activeSlot: getEntryActiveSlot(state, entryId),
  };
}

export function setActiveSlot(
  state: CaptureSessionState,
  slot: AnnotationSlot,
): CaptureSessionState {
  if (state.selectedEntryId === null) {
    return { ...state, activeSlot: slot };
  }
  return {
    ...state,
    activeSlot: slot,
    activeSlotByEntryId: {
      ...state.activeSlotByEntryId,
      [state.selectedEntryId]: slot,
    },
  };
}

export function setActiveVisibility(
  state: CaptureSessionState,
  visibility: PointVisibility,
): CaptureSessionState {
  return { ...state, activeVisibility: visibility };
}

/**
 * Adds a new entry matching the session's track (rejects duplicate IDs or wrong track).
 * Initializes an empty per-image history stack without affecting other entries' histories.
 */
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
  return {
    ...state,
    entries: [...state.entries, entry],
    selectedEntryId: entry.record.id,
    activeSlot: DEFAULT_ACTIVE_SLOT,
    activeSlotByEntryId: {
      ...state.activeSlotByEntryId,
      [entry.record.id]: DEFAULT_ACTIVE_SLOT,
    },
    historyByEntryId: {
      ...state.historyByEntryId,
      [entry.record.id]: EMPTY_HISTORY,
    },
  };
}

/**
 * Removes an entry by ID and discards only that entry's undo/redo history and
 * remembered active slot. Other entries and their state are preserved untouched.
 */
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
  const nextHistoryByEntryId: Record<string, EntryHistoryStack> = {};
  for (const [id, stack] of Object.entries(state.historyByEntryId)) {
    if (id !== entryId) {
      nextHistoryByEntryId[id] = stack;
    }
  }
  const nextActiveSlotByEntryId: Record<string, AnnotationSlot> = {};
  for (const [id, slot] of Object.entries(state.activeSlotByEntryId)) {
    if (id !== entryId) {
      nextActiveSlotByEntryId[id] = slot;
    }
  }
  const nextActiveSlot =
    nextSelected !== null &&
    Object.prototype.hasOwnProperty.call(nextActiveSlotByEntryId, nextSelected)
      ? (nextActiveSlotByEntryId[nextSelected] ?? DEFAULT_ACTIVE_SLOT)
      : DEFAULT_ACTIVE_SLOT;
  return {
    ...state,
    entries: nextEntries,
    selectedEntryId: nextSelected,
    activeSlot: nextActiveSlot,
    activeSlotByEntryId: nextActiveSlotByEntryId,
    historyByEntryId: nextHistoryByEntryId,
  };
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
  return pushEntryHistory(
    state,
    current.record.id,
    current,
    updated,
    nextEntries,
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

/**
 * Atomically replaces all 4 corner annotations in a single undo step
 * (used by `Normalize CW Order` so reordering preserves per-corner visibility).
 */
export function replaceCorners(
  state: CaptureSessionState,
  corners: readonly [
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
    AnnotatedPoint,
  ],
  updatedAtIso: string,
): CaptureSessionState {
  return updateSelectedEntry(state, (entry) => {
    if (!entry.record.isCubePresent) {
      return entry;
    }
    const normalized: [
      AnnotatedPoint,
      AnnotatedPoint,
      AnnotatedPoint,
      AnnotatedPoint,
    ] = [
      {
        index: 0,
        visibility: corners[0].visibility,
        point:
          corners[0].visibility === 'occluded' || corners[0].point === null
            ? null
            : { x: corners[0].point.x, y: corners[0].point.y },
      },
      {
        index: 1,
        visibility: corners[1].visibility,
        point:
          corners[1].visibility === 'occluded' || corners[1].point === null
            ? null
            : { x: corners[1].point.x, y: corners[1].point.y },
      },
      {
        index: 2,
        visibility: corners[2].visibility,
        point:
          corners[2].visibility === 'occluded' || corners[2].point === null
            ? null
            : { x: corners[2].point.x, y: corners[2].point.y },
      },
      {
        index: 3,
        visibility: corners[3].visibility,
        point:
          corners[3].visibility === 'occluded' || corners[3].point === null
            ? null
            : { x: corners[3].point.x, y: corners[3].point.y },
      },
    ];
    return {
      record: { ...entry.record, corners: normalized },
      metadata: { ...entry.metadata, updatedAtIso },
    };
  });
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
 * Undo restores the **currently selected** entry's previous snapshot (plus
 * `activeSlot` / `activeVisibility` if the undone action itself moved them via
 * `autoAdvance`). Other images and their histories are never touched. Manual
 * navigation stays outside history and is preserved on normal edits.
 */
export function undo(state: CaptureSessionState): CaptureSessionState {
  const entryId = state.selectedEntryId;
  if (entryId === null) {
    return state;
  }
  const idx = state.entries.findIndex((e) => e.record.id === entryId);
  if (idx === -1) {
    return state;
  }
  const entryHistory = getEntryHistory(state, entryId);
  if (entryHistory.past.length === 0) {
    return state;
  }
  const step = entryHistory.past[entryHistory.past.length - 1]!;
  if (step.entryId !== entryId) {
    return state;
  }
  const nextPast = entryHistory.past.slice(0, -1);
  const nextEntries = [...state.entries];
  nextEntries[idx] = step.beforeEntry;

  const nextSlot = step.slotTransition?.before ?? state.activeSlot;
  return {
    ...state,
    entries: nextEntries,
    activeSlot: nextSlot,
    activeVisibility: step.visibilityTransition?.before ?? state.activeVisibility,
    activeSlotByEntryId: {
      ...state.activeSlotByEntryId,
      [entryId]: nextSlot,
    },
    historyByEntryId: {
      ...state.historyByEntryId,
      [entryId]: {
        past: nextPast,
        future: [step, ...entryHistory.future],
      },
    },
  };
}

/**
 * Redo reapplies the **currently selected** entry's undone snapshot (plus
 * `activeSlot` / `activeVisibility` if the redone action itself moved them via
 * `autoAdvance`). Other images and their histories are never touched.
 */
export function redo(state: CaptureSessionState): CaptureSessionState {
  const entryId = state.selectedEntryId;
  if (entryId === null) {
    return state;
  }
  const idx = state.entries.findIndex((e) => e.record.id === entryId);
  if (idx === -1) {
    return state;
  }
  const entryHistory = getEntryHistory(state, entryId);
  if (entryHistory.future.length === 0) {
    return state;
  }
  const step = entryHistory.future[0]!;
  if (step.entryId !== entryId) {
    return state;
  }
  const nextFuture = entryHistory.future.slice(1);
  const nextEntries = [...state.entries];
  nextEntries[idx] = step.afterEntry;

  const nextSlot = step.slotTransition?.after ?? state.activeSlot;
  return {
    ...state,
    entries: nextEntries,
    activeSlot: nextSlot,
    activeVisibility: step.visibilityTransition?.after ?? state.activeVisibility,
    activeSlotByEntryId: {
      ...state.activeSlotByEntryId,
      [entryId]: nextSlot,
    },
    historyByEntryId: {
      ...state.historyByEntryId,
      [entryId]: {
        past: [...entryHistory.past, step],
        future: nextFuture,
      },
    },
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
      activeSlot: DEFAULT_ACTIVE_SLOT,
      activeVisibility: 'visible',
      activeSlotByEntryId: {},
      historyByEntryId: {},
      savedBaselineSnapshot: serializeEntriesSnapshot(doc.entries),
    },
  };
}
