### Fixed
- **A session snapshot of a `qwen4exp` model carries the n-gram stage's conv
  history.** The image left it out, so a restore into another session failed
  at the next step ("n-gram history for position N is gone") or, where that
  session had been at those positions itself, continued on its own history
  and gave other logits. Images of earlier versions are refused (version 4).
