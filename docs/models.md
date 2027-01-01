# Model checkpoints

GEODE uses one decoder checkpoint and the shared positive-boundary
checkpoint. The paper configuration uses `geode-amodal.ckpt`. The
occluded-region-supervised decoder is available as `geode-invisible.ckpt`.
GEODE-Comp uses a completion checkpoint. The [checkpoint setup](../scripts/README.md#checkpoints)
lists the release files, their selected epochs, and the download command.

The [training guide](reproduce.md) shows how to produce these checkpoints.
