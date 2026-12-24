import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CUBE_PROFILE,
  type CaptureAnnotationEntry,
} from '../../experiments/e1-detection/capture-lab/schema';
import {
  addEntry,
  canRedo,
  canUndo,
  createCaptureSession,
  exportCaptureDocument,
  getEntryActiveSlot,
  getEntryHistory,
  getSelectedEntry,
  importCaptureDocument,
  isSessionDirty,
  markSessionSaved,
  redo,
  removeEntry,
  replaceCorners,
  selectEntry,
  setActiveSlot,
  setActiveVisibility,
  setAnnotatedSlot,
  setCubePresent,
  undo,
} from '../../experiments/e1-detection/capture-lab/state';

function makeEntry(
  id: string,
  track: 'S' | 'P' | 'R' = 'R',
  filename = `${id}.png`,
): CaptureAnnotationEntry {
  return {
    record: {
      id,
      track,
      conditionGroup: 'R1',
      imageWidth: 1280,
      imageHeight: 720,
      isCubePresent: true,
      corners: [
        { index: 0, visibility: 'occluded', point: null },
        { index: 1, visibility: 'occluded', point: null },
        { index: 2, visibility: 'occluded', point: null },
        { index: 3, visibility: 'occluded', point: null },
      ],
      stickerCenters: null,
    },
    metadata: {
      imageFilename: filename,
      source: 'local_upload',
      cubeProfile: DEFAULT_CUBE_PROFILE,
      updatedAtIso: '2026-12-23T06:00:00Z',
    },
  };
}

describe('CaptureSessionState dirty baseline and undo/redo', () => {
  it('restores clean state when undoing back to saved baseline and preserves selection/slot', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    expect(isSessionDirty(state)).toBe(false);

    state = addEntry(state, makeEntry('REC-1'));
    expect(isSessionDirty(state)).toBe(true);
    state = markSessionSaved(state);
    expect(isSessionDirty(state)).toBe(false);

    state = setActiveSlot(state, { kind: 'corner', index: 0 });
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 300, y: 200 },
      '2026-12-23T06:01:00Z',
    );
    expect(isSessionDirty(state)).toBe(true);
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toEqual({ x: 300, y: 200 });

    // For a normal edit (autoAdvance: false), manual navigation is preserved on undo/redo.
    state = setActiveSlot(state, { kind: 'center', index: 4 });
    state = undo(state);
    expect(isSessionDirty(state)).toBe(false);
    expect(state.selectedEntryId).toBe('REC-1');
    expect(state.activeSlot).toEqual({ kind: 'center', index: 4 });
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toBeNull();

    state = redo(state);
    expect(isSessionDirty(state)).toBe(true);
    expect(state.selectedEntryId).toBe('REC-1');
    expect(state.activeSlot).toEqual({ kind: 'center', index: 4 });
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toEqual({ x: 300, y: 200 });
  });

  it('undoes and redoes autoAdvance + visibility reset as one atomic step (Corner 2 occluded example)', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('REC-1'));
    state = addEntry(state, makeEntry('REC-2'));
    state = selectEntry(state, 'REC-1');

    // Seed Corner 2 with a previous visible point.
    state = setActiveSlot(state, { kind: 'corner', index: 2 });
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 2 },
      'visible',
      { x: 800, y: 500 },
      '2026-12-23T06:01:00Z',
    );
    state = markSessionSaved(state);

    // 1. Active slot is Corner 2, active visibility is 'occluded'.
    state = setActiveVisibility(state, 'occluded');
    // 2. Record occluded point with autoAdvance: true.
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 2 },
      'occluded',
      { x: 810, y: 510 }, // must be forced to null
      '2026-12-23T06:02:00Z',
      { autoAdvance: true },
    );
    expect(getSelectedEntry(state)?.record.corners?.[2]).toEqual({
      index: 2,
      visibility: 'occluded',
      point: null,
    });
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 3 });
    expect(state.activeVisibility).toBe('visible');
    expect(state.selectedEntryId).toBe('REC-1');
    expect(isSessionDirty(state)).toBe(true);

    // 3. Undo restores Corner 2's previous value, activeSlot=Corner 2, activeVisibility='occluded',
    //    keeps selectedEntryId='REC-1', and restores clean state.
    state = undo(state);
    expect(getSelectedEntry(state)?.record.corners?.[2]).toEqual({
      index: 2,
      visibility: 'visible',
      point: { x: 800, y: 500 },
    });
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 2 });
    expect(state.activeVisibility).toBe('occluded');
    expect(state.selectedEntryId).toBe('REC-1');
    expect(isSessionDirty(state)).toBe(false);

    // 4. Redo restores complete post-action state (point=null, Corner 3, visibility='visible').
    state = redo(state);
    expect(getSelectedEntry(state)?.record.corners?.[2]).toEqual({
      index: 2,
      visibility: 'occluded',
      point: null,
    });
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 3 });
    expect(state.activeVisibility).toBe('visible');
    expect(state.selectedEntryId).toBe('REC-1');
    expect(isSessionDirty(state)).toBe(true);
  });

  it('supports multiple sequential undo/redo steps and clears redo on new edit', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('REC-1'));
    state = markSessionSaved(state);

    // Step 1: place corner 0
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 100, y: 100 },
      '2026-12-23T06:01:00Z',
    );
    // Step 2: move corner 0
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 120, y: 110 },
      '2026-12-23T06:02:00Z',
    );
    // Step 3: place corner 1
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 1 },
      'visible',
      { x: 400, y: 110 },
      '2026-12-23T06:03:00Z',
    );

    state = undo(state);
    expect(getSelectedEntry(state)?.record.corners?.[1].point).toBeNull();
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toEqual({ x: 120, y: 110 });

    state = undo(state);
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toEqual({ x: 100, y: 100 });
    expect(isSessionDirty(state)).toBe(true);

    state = undo(state);
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toBeNull();
    expect(isSessionDirty(state)).toBe(false);

    // Redo two steps forward.
    state = redo(state);
    state = redo(state);
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toEqual({ x: 120, y: 110 });
    expect(getEntryHistory(state, 'REC-1').future).toHaveLength(1);

    // A new edit branches history and clears redo stack.
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 2 },
      'visible',
      { x: 400, y: 400 },
      '2026-12-23T06:04:00Z',
    );
    expect(getEntryHistory(state, 'REC-1').future).toHaveLength(0);
    expect(getSelectedEntry(state)?.record.corners?.[2].point).toEqual({ x: 400, y: 400 });
  });
});

describe('visibility transitions, queue management, and negative frames', () => {
  it('resets activeVisibility to visible when auto-advancing past occluded or partial slots', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('REC-1'));

    // Mark corner 0 occluded (even if caller passes a point, it must store null).
    state = setActiveVisibility(state, 'occluded');
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'occluded',
      { x: 250, y: 250 },
      '2026-12-23T06:01:00Z',
      { autoAdvance: true },
    );
    expect(getSelectedEntry(state)?.record.corners?.[0]).toEqual({
      index: 0,
      visibility: 'occluded',
      point: null,
    });
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 1 });
    expect(state.activeVisibility).toBe('visible');

    // Mark corner 1 partially_occluded; next auto-selected slot must reset to visible.
    state = setActiveVisibility(state, 'partially_occluded');
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 1 },
      'partially_occluded',
      { x: 700, y: 200 },
      '2026-12-23T06:02:00Z',
      { autoAdvance: true },
    );
    expect(getSelectedEntry(state)?.record.corners?.[1].visibility).toBe(
      'partially_occluded',
    );
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 2 });
    expect(state.activeVisibility).toBe('visible');

    // Undo restores corner 1 entry state cleanly.
    state = undo(state);
    expect(getSelectedEntry(state)?.record.corners?.[1]).toEqual({
      index: 1,
      visibility: 'occluded',
      point: null,
    });
  });

  it('handles add/remove/select, wrong-track rejection, and duplicate IDs', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('REC-1', 'R'));
    state = addEntry(state, makeEntry('REC-2', 'R'));
    state = addEntry(state, makeEntry('REC-3', 'R'));
    expect(state.entries).toHaveLength(3);
    expect(state.selectedEntryId).toBe('REC-3');

    // Duplicate ID and wrong track are ignored.
    expect(addEntry(state, makeEntry('REC-1', 'R'))).toBe(state);
    expect(addEntry(state, makeEntry('SYN-1', 'S'))).toBe(state);

    // Selecting nonexistent ID is a no-op.
    expect(selectEntry(state, 'MISSING')).toBe(state);
    state = selectEntry(state, 'REC-2');
    expect(state.selectedEntryId).toBe('REC-2');

    // Removing selected entry falls back deterministically to neighbour.
    state = removeEntry(state, 'REC-2');
    expect(state.entries.map((e) => e.record.id)).toEqual(['REC-1', 'REC-3']);
    expect(state.selectedEntryId).toBe('REC-3');

    // Removing unselected entry keeps current selection and discards only REC-1's history.
    state = removeEntry(state, 'REC-1');
    expect(state.entries.map((e) => e.record.id)).toEqual(['REC-3']);
    expect(state.selectedEntryId).toBe('REC-3');
    expect(state.historyByEntryId).not.toHaveProperty('REC-1');

    // Undo on REC-3 is a safe no-op and never resurrects removed entry REC-1.
    expect(canUndo(state)).toBe(false);
    expect(undo(state)).toBe(state);
    expect(state.entries.map((e) => e.record.id)).toEqual(['REC-3']);
  });

  it('clears points on negative frames, restores via undo, and blocks out-of-bounds clicks', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('REC-1'));
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 300, y: 200 },
      '2026-12-23T06:01:00Z',
    );
    expect(
      setAnnotatedSlot(
        state,
        { kind: 'corner', index: 1 },
        'visible',
        { x: 1500, y: 200 },
        '2026-12-23T06:01:30Z',
      ),
    ).toBe(state);

    state = setCubePresent(state, false, '2026-12-23T06:02:00Z');
    expect(getSelectedEntry(state)?.record.isCubePresent).toBe(false);
    expect(getSelectedEntry(state)?.record.corners).toBeNull();
    expect(getSelectedEntry(state)?.record.stickerCenters).toBeNull();

    // Undo restores original positive corners.
    state = undo(state);
    expect(getSelectedEntry(state)?.record.isCubePresent).toBe(true);
    expect(getSelectedEntry(state)?.record.corners?.[0].point).toEqual({ x: 300, y: 200 });

    // Toggling false -> true initializes fresh empty corner/centre arrays.
    state = setCubePresent(state, false, '2026-12-23T06:03:00Z');
    state = setCubePresent(state, true, '2026-12-23T06:04:00Z');
    expect(getSelectedEntry(state)?.record.isCubePresent).toBe(true);
    expect(getSelectedEntry(state)?.record.corners).toHaveLength(4);
    expect(getSelectedEntry(state)?.record.stickerCenters).toHaveLength(9);
    expect(getSelectedEntry(state)?.record.corners?.[0]).toEqual({
      index: 0,
      visibility: 'occluded',
      point: null,
    });
  });

  it('rejects malformed imports while preserving unsaved changes and selection', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('REC-1'));
    state = addEntry(state, makeEntry('REC-2'));
    state = selectEntry(state, 'REC-1');
    state = markSessionSaved(state);

    // Make an unsaved edit before attempting invalid import.
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 250, y: 180 },
      '2026-12-23T06:02:00Z',
    );
    expect(isSessionDirty(state)).toBe(true);

    const badImport = importCaptureDocument(state, { schemaVersion: 999 });
    expect(badImport.ok).toBe(false);
    expect(badImport.state).toBe(state);
    expect(isSessionDirty(badImport.state)).toBe(true);
    expect(badImport.state.selectedEntryId).toBe('REC-1');
    expect(getSelectedEntry(badImport.state)?.record.corners?.[0].point).toEqual({
      x: 250,
      y: 180,
    });

    // Valid export -> import produces clean state matching exported entries.
    const exported = exportCaptureDocument(state, '2026-12-23T06:05:00Z');
    const goodImport = importCaptureDocument(
      createCaptureSession('OTHER', 'S'),
      exported,
    );
    expect(goodImport.ok).toBe(true);
    if (goodImport.ok) {
      expect(goodImport.state.track).toBe('R');
      expect(goodImport.state.entries).toHaveLength(2);
      expect(isSessionDirty(goodImport.state)).toBe(false);
    }
  });

  it('replaces all 4 corners atomically while preserving per-corner visibility and single-step undo', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('REC-1'));
    state = replaceCorners(
      state,
      [
        { index: 0, visibility: 'visible', point: { x: 90, y: 50 } },
        { index: 1, visibility: 'visible', point: { x: 230, y: 50 } },
        { index: 2, visibility: 'partially_occluded', point: { x: 230, y: 190 } },
        { index: 3, visibility: 'visible', point: { x: 90, y: 190 } },
      ],
      '2026-12-24T04:40:00Z',
    );
    state = markSessionSaved(state);

    // Reorder cyclically by 1 step while keeping partial visibility attached to (230, 190).
    state = replaceCorners(
      state,
      [
        { index: 0, visibility: 'visible', point: { x: 230, y: 50 } },
        { index: 1, visibility: 'partially_occluded', point: { x: 230, y: 190 } },
        { index: 2, visibility: 'visible', point: { x: 90, y: 190 } },
        { index: 3, visibility: 'visible', point: { x: 90, y: 50 } },
      ],
      '2026-12-24T04:41:00Z',
    );
    expect(getSelectedEntry(state)?.record.corners?.[1]).toEqual({
      index: 1,
      visibility: 'partially_occluded',
      point: { x: 230, y: 190 },
    });
    expect(isSessionDirty(state)).toBe(true);

    // One undo restores all 4 corners and clean baseline simultaneously.
    state = undo(state);
    expect(getSelectedEntry(state)?.record.corners?.[2]).toEqual({
      index: 2,
      visibility: 'partially_occluded',
      point: { x: 230, y: 190 },
    });
    expect(isSessionDirty(state)).toBe(false);
  });
});

describe('per-image undo/redo isolation regression tests', () => {
  it('pressing Undo while R1_04 is selected never modifies R1_05 or R1_06', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('R1_04'));
    state = addEntry(state, makeEntry('R1_05'));
    state = addEntry(state, makeEntry('R1_06'));

    // Annotate R1_05 (corner + sticker centre)
    state = selectEntry(state, 'R1_05');
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 559, y: 130 },
      '2026-12-24T06:22:00Z',
    );
    state = setAnnotatedSlot(
      state,
      { kind: 'center', index: 4 },
      'visible',
      { x: 777, y: 365 },
      '2026-12-24T06:22:14Z',
    );

    // Annotate R1_06 (corner + sticker centre)
    state = selectEntry(state, 'R1_06');
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 601, y: 174 },
      '2026-12-24T06:23:00Z',
    );
    state = setAnnotatedSlot(
      state,
      { kind: 'center', index: 5 },
      'visible',
      { x: 932, y: 369 },
      '2026-12-24T06:24:03Z',
    );

    const r105Before = state.entries.find((e) => e.record.id === 'R1_05');
    const r106Before = state.entries.find((e) => e.record.id === 'R1_06');

    // Select R1_04 (which has zero edits of its own) and press Undo repeatedly.
    state = selectEntry(state, 'R1_04');
    expect(canUndo(state)).toBe(false);
    expect(canRedo(state)).toBe(false);
    state = undo(state);
    state = undo(state);
    state = undo(state);

    // R1_05 and R1_06 must remain byte-for-byte / reference identical.
    expect(state.entries.find((e) => e.record.id === 'R1_05')).toBe(r105Before);
    expect(state.entries.find((e) => e.record.id === 'R1_06')).toBe(r106Before);
    expect(getEntryHistory(state, 'R1_05').past).toHaveLength(2);
    expect(getEntryHistory(state, 'R1_06').past).toHaveLength(2);
  });

  it('keeps independent undo/redo stacks and redo branches when switching between images', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('R1_04'));
    state = addEntry(state, makeEntry('R1_06'));

    // Edit R1_04 twice (place then move S5).
    state = selectEntry(state, 'R1_04');
    state = setAnnotatedSlot(
      state,
      { kind: 'center', index: 5 },
      'visible',
      { x: 798, y: 378 },
      '2026-12-24T06:21:00Z',
    );
    state = setAnnotatedSlot(
      state,
      { kind: 'center', index: 5 },
      'visible',
      { x: 784, y: 375 },
      '2026-12-24T07:00:00Z',
    );

    // Edit R1_06 twice (place then move S5).
    state = selectEntry(state, 'R1_06');
    state = setAnnotatedSlot(
      state,
      { kind: 'center', index: 5 },
      'visible',
      { x: 932, y: 369 },
      '2026-12-24T06:24:00Z',
    );
    state = setAnnotatedSlot(
      state,
      { kind: 'center', index: 5 },
      'visible',
      { x: 917, y: 368 },
      '2026-12-24T07:05:00Z',
    );

    // Undo R1_06 once (leaving 1 redo step on R1_06).
    state = undo(state);
    expect(getSelectedEntry(state)?.record.stickerCenters?.[5].point).toEqual({
      x: 932,
      y: 369,
    });
    expect(canRedo(state)).toBe(true);

    // Switch to R1_04, undo once, then make a NEW edit on R1_04.
    state = selectEntry(state, 'R1_04');
    expect(canUndo(state)).toBe(true);
    expect(canRedo(state)).toBe(false);
    state = undo(state);
    expect(getSelectedEntry(state)?.record.stickerCenters?.[5].point).toEqual({
      x: 798,
      y: 378,
    });
    state = setAnnotatedSlot(
      state,
      { kind: 'center', index: 4 },
      'partially_occluded',
      { x: 658, y: 369 },
      '2026-12-24T07:10:00Z',
    );
    expect(canRedo(state)).toBe(false);

    // Switch back to R1_06 — its redo stack MUST still be intact!
    state = selectEntry(state, 'R1_06');
    expect(canRedo(state)).toBe(true);
    state = redo(state);
    expect(getSelectedEntry(state)?.record.stickerCenters?.[5].point).toEqual({
      x: 917,
      y: 368,
    });

    // R1_04 retained its own independent edits and visibility state.
    const r104 = state.entries.find((e) => e.record.id === 'R1_04');
    expect(r104?.record.stickerCenters?.[5].point).toEqual({ x: 798, y: 378 });
    expect(r104?.record.stickerCenters?.[4]).toEqual({
      index: 4,
      visibility: 'partially_occluded',
      point: { x: 658, y: 369 },
    });
  });

  it('keeps Normalize CW Order atomic per image and preserves visibility across undo/redo', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('R1_04'));
    state = addEntry(state, makeEntry('R1_06'));

    state = selectEntry(state, 'R1_06');
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 601, y: 174 },
      '2026-12-24T07:00:00Z',
    );
    const r106Snapshot = getSelectedEntry(state);

    // On R1_04, seed 4 corners with mixed visibilities and normalize CW in one step.
    state = selectEntry(state, 'R1_04');
    state = replaceCorners(
      state,
      [
        { index: 0, visibility: 'visible', point: { x: 858, y: 186 } },
        { index: 1, visibility: 'partially_occluded', point: { x: 837, y: 565 } },
        { index: 2, visibility: 'visible', point: { x: 470, y: 542 } },
        { index: 3, visibility: 'visible', point: { x: 480, y: 174 } },
      ],
      '2026-12-24T07:01:00Z',
    );
    state = replaceCorners(
      state,
      [
        { index: 0, visibility: 'visible', point: { x: 480, y: 174 } },
        { index: 1, visibility: 'visible', point: { x: 858, y: 186 } },
        { index: 2, visibility: 'partially_occluded', point: { x: 837, y: 565 } },
        { index: 3, visibility: 'visible', point: { x: 470, y: 542 } },
      ],
      '2026-12-24T07:02:00Z',
    );

    // Single undo restores pre-normalized order and visibility on R1_04 only.
    state = undo(state);
    expect(getSelectedEntry(state)?.record.corners?.[1]).toEqual({
      index: 1,
      visibility: 'partially_occluded',
      point: { x: 837, y: 565 },
    });
    expect(state.entries.find((e) => e.record.id === 'R1_06')).toBe(r106Snapshot);

    // Single redo reapplies normalized order and visibility cleanly.
    state = redo(state);
    expect(getSelectedEntry(state)?.record.corners?.[2]).toEqual({
      index: 2,
      visibility: 'partially_occluded',
      point: { x: 837, y: 565 },
    });
    expect(state.entries.find((e) => e.record.id === 'R1_06')).toBe(r106Snapshot);
  });

  it('drops only the removed entry history and resets cleanly on import and per-image cap', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('R1_01'));
    state = addEntry(state, makeEntry('R1_04'));

    // Record one edit on R1_04.
    state = selectEntry(state, 'R1_04');
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 0 },
      'visible',
      { x: 480, y: 174 },
      '2026-12-24T07:00:00Z',
    );
    const r104HistoryBefore = getEntryHistory(state, 'R1_04');

    // Exceed the 100-step cap on R1_01 — must NOT evict R1_04's history.
    state = selectEntry(state, 'R1_01');
    for (let i = 0; i < 105; i += 1) {
      state = setAnnotatedSlot(
        state,
        { kind: 'corner', index: 0 },
        'visible',
        { x: 100 + i, y: 100 },
        `2026-12-24T07:01:${String(i % 60).padStart(2, '0')}Z`,
      );
    }
    expect(getEntryHistory(state, 'R1_01').past).toHaveLength(100);
    expect(getEntryHistory(state, 'R1_04')).toBe(r104HistoryBefore);

    // Removing R1_01 discards only R1_01's history; R1_04 remains intact.
    state = removeEntry(state, 'R1_01');
    expect(state.historyByEntryId).not.toHaveProperty('R1_01');
    expect(getEntryHistory(state, 'R1_04')).toBe(r104HistoryBefore);

    // Re-adding R1_01 starts with an empty history (no zombie undo steps).
    state = addEntry(state, makeEntry('R1_01'));
    expect(getEntryHistory(state, 'R1_01').past).toHaveLength(0);
    expect(canUndo(state)).toBe(false);

    // Invalid import preserves R1_04 history; valid import resets all histories cleanly.
    const bad = importCaptureDocument(state, { schemaVersion: 99 });
    expect(bad.ok).toBe(false);
    expect(getEntryHistory(bad.state, 'R1_04')).toBe(r104HistoryBefore);

    const exported = exportCaptureDocument(state, '2026-12-24T07:10:00Z');
    const good = importCaptureDocument(state, exported);
    expect(good.ok).toBe(true);
    if (good.ok) {
      expect(good.state.historyByEntryId).toEqual({});
      expect(good.state.activeSlotByEntryId).toEqual({});
      expect(good.state.activeSlot).toEqual({ kind: 'corner', index: 0 });
      expect(canUndo(good.state)).toBe(false);
      expect(canRedo(good.state)).toBe(false);
    }
  });

  it('stores active annotation slot independently per image and preserves visibility preference', () => {
    let state = createCaptureSession('REC-E1-001-pilot', 'R');
    state = addEntry(state, makeEntry('IMG-A'));
    state = addEntry(state, makeEntry('IMG-B'));

    // Move IMG-A to Sticker Centre S0 via autoAdvance from Corner 3.
    state = selectEntry(state, 'IMG-A');
    state = setActiveSlot(state, { kind: 'corner', index: 3 });
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 3 },
      'visible',
      { x: 100, y: 400 },
      '2026-12-24T08:00:00Z',
      { autoAdvance: true },
    );
    expect(state.activeSlot).toEqual({ kind: 'center', index: 0 });
    expect(getEntryActiveSlot(state, 'IMG-A')).toEqual({ kind: 'center', index: 0 });

    // Switching to unedited IMG-B must start at Corner 0, NOT inherit S0 from IMG-A.
    state = selectEntry(state, 'IMG-B');
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 0 });

    // Advance IMG-B to Corner 2 manually.
    state = setActiveSlot(state, { kind: 'corner', index: 2 });
    state = selectEntry(state, 'IMG-A');
    expect(state.activeSlot).toEqual({ kind: 'center', index: 0 });

    // Manually changing activeVisibility is a tool preference and survives undo of a non-autoAdvance edit.
    state = setActiveVisibility(state, 'partially_occluded');
    state = undo(state); // autoAdvance edit restores Corner 3 + previous visibility='visible'
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 3 });
    expect(getEntryActiveSlot(state, 'IMG-A')).toEqual({ kind: 'corner', index: 3 });

    // Non-autoAdvance edit keeps manually chosen tool preference across undo.
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 3 },
      'partially_occluded',
      { x: 105, y: 405 },
      '2026-12-24T08:01:00Z',
      { autoAdvance: false },
    );
    state = setActiveVisibility(state, 'partially_occluded');
    state = undo(state);
    expect(state.activeVisibility).toBe('partially_occluded');

    // Removing IMG-A discards only IMG-A's remembered slot and restores IMG-B's Corner 2.
    state = removeEntry(state, 'IMG-A');
    expect(state.activeSlotByEntryId).not.toHaveProperty('IMG-A');
    expect(state.selectedEntryId).toBe('IMG-B');
    expect(state.activeSlot).toEqual({ kind: 'corner', index: 2 });
  });
});
