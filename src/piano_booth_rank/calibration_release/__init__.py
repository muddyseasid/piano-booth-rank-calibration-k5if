"""Era-aware temperature calibration and version-switch evaluation workflow.

This package implements the release-evaluation loop described in the task brief:

1. Load annotated requests from the piano-booth evaluation entry format.
2. Keep ``fit`` and ``accept`` request ids strictly disjoint (no leakage).
3. Fit calibration temperature per repertoire era with the same shifted-softmax
   NLL grid used by :class:`AcousticsRankerService.calibrate_temperature`.
4. Decide era sharing from fit-sample counts, bootstrap stability and
   cross-validated NLL (cold eras pool a shared temperature).
5. Replay the acceptance set with the exact online scoring pipeline
   (:meth:`BoothOrchestrator.run_rank_pipeline`, also served by
   ``POST /api/piano/rank``) for the old and new policy versions.
6. Apply the legitimate-request false-rejection gate; publish through the
   conservatory vault with optimistic locking, or keep/roll back the old version.
7. Emit the item-by-item version-switch evaluation sheet (Markdown + JSON).
"""

from .release import ReleaseOutcome, run_release

__all__ = ["ReleaseOutcome", "run_release"]
