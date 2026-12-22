/**
 * Temporal smoothing + multi-frame verification for gesture predictions.
 *
 * - A class only becomes "stable" after `requiredFrames` consecutive frames
 *   above its confidence threshold.
 * - The stable class is held until `releaseFrames` consecutive frames disagree
 *   or no person is seen. This prevents flicker and prevents a held pose from
 *   firing twice.
 * - Unknown frames are tracked too, so an unknown prediction can release a
 *   previous gesture after a few frames.
 */

export interface SmootherInput {
  gestureId: string;
  confidence: number;
  threshold: number;
  requiredFrames: number;
}

export interface SmootherEmission {
  gestureId: string;
  confidence: number;
}

export interface SmootherState {
  stableId: string | null;
  stableConfidence: number;
  candidateId: string | null;
  candidateCount: number;
  candidateRequired: number;
  candidateConfidence: number;
  emitted: SmootherEmission | null;
  released: boolean;
}

export class GestureSmoother {
  private stableId: string | null = null;
  private stableConfidence = 0;
  private missCount = 0;
  private candidateId: string | null = null;
  private candidateCount = 0;
  private candidateConfidence = 0;
  private candidateRequired = 5;

  constructor(private readonly releaseFrames = 3) {}

  reset(): void {
    this.stableId = null;
    this.stableConfidence = 0;
    this.missCount = 0;
    this.candidateId = null;
    this.candidateCount = 0;
    this.candidateConfidence = 0;
    this.candidateRequired = 5;
  }

  private snapshot(emitted: SmootherEmission | null, released: boolean): SmootherState {
    return {
      stableId: this.stableId,
      stableConfidence: this.stableConfidence,
      candidateId: this.candidateId,
      candidateCount: this.candidateCount,
      candidateRequired: this.candidateRequired,
      candidateConfidence: this.candidateConfidence,
      emitted,
      released,
    };
  }

  /** Feed one prediction. Pass null when no person/landmarks are visible. */
  update(prediction: SmootherInput | null): SmootherState {
    let emitted: SmootherEmission | null = null;
    let released = false;

    if (!prediction) {
      this.candidateId = null;
      this.candidateCount = 0;
      this.candidateConfidence = 0;
      if (this.stableId !== null) {
        this.missCount += 1;
        if (this.missCount >= this.releaseFrames) {
          this.stableId = null;
          this.stableConfidence = 0;
          this.missCount = 0;
          released = true;
        }
      }
      return this.snapshot(emitted, released);
    }

    const id = prediction.confidence >= prediction.threshold ? prediction.gestureId : 'unknown';
    const required = Math.max(2, Math.round(prediction.requiredFrames));

    if (id === this.candidateId) {
      this.candidateCount += 1;
      // Running mean confidence for the current streak.
      this.candidateConfidence += (prediction.confidence - this.candidateConfidence) / this.candidateCount;
      this.candidateRequired = required;
    } else {
      this.candidateId = id;
      this.candidateCount = 1;
      this.candidateConfidence = prediction.confidence;
      this.candidateRequired = required;
    }

    // A different stable class only releases after several consecutive misses.
    if (this.stableId !== null) {
      if (id === this.stableId) {
        this.missCount = 0;
      } else {
        this.missCount += 1;
        if (this.missCount >= this.releaseFrames) {
          this.stableId = null;
          this.stableConfidence = 0;
          this.missCount = 0;
          released = true;
        }
      }
    }

    if (this.candidateCount >= this.candidateRequired && this.candidateConfidence >= prediction.threshold) {
      if (this.stableId !== id) {
        this.stableId = id;
        this.stableConfidence = this.candidateConfidence;
        this.missCount = 0;
        emitted = { gestureId: id, confidence: this.candidateConfidence };
      } else {
        this.stableConfidence = this.candidateConfidence;
      }
    }

    return this.snapshot(emitted, released);
  }
}
