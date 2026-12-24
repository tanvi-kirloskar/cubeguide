import { describe, expect, it } from 'vitest';
import {
  DEFAULT_CUBE_PROFILE,
  type CaptureAnnotationEntry,
} from '../../experiments/e1-detection/capture-lab/schema';
import {
  addEntry,
  createCaptureSession,
  exportCaptureDocument,
  getSelectedEntry,
  importCaptureDocument,
  isSessionDirty,
  markSessionSaved,
  redo,
  removeEntry,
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
    expect(state.future).toHaveLength(1);

    // A new edit branches history and clears redo stack.
    state = setAnnotatedSlot(
      state,
      { kind: 'corner', index: 2 },
      'visible',
      { x: 400, y: 400 },
      '2026-12-23T06:04:00Z',
    );
    expect(state.future).toHaveLength(0);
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

    // Removing unselected entry keeps current selection.
    state = removeEntry(state, 'REC-1');
    expect(state.entries.map((e) => e.record.id)).toEqual(['REC-3']);
    expect(state.selectedEntryId).toBe('REC-3');

    // Undo restores removed entries.
    state = undo(state);
    expect(state.entries.map((e) => e.record.id)).toEqual(['REC-1', 'REC-3']);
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
});
