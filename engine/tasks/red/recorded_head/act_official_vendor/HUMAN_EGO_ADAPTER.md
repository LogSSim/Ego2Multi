# Pinned original ACT model

Upstream: https://github.com/tonyzhaozh/act

Pinned commit: `742c753c0d4a5d87076c8f69e5628c79a8cc5488` (detached HEAD).
The MIT license remains in `LICENSE`. `HUMAN_EGO_ADAPTER.patch` records our
changes to upstream. The training wrapper is
`scripts/act_rgb_standard_policy.py` in the HumanEgo repository.

The model is the official ResNet18 / FrozenBatchNorm + action CVAE + DETR
transformer. Its standard configuration follows the original repository's
example: hidden width 512, feed-forward 3200, four encoder layers, seven
decoder layers, eight heads, dropout 0.1, latent size 32, and L1 + 10 KL loss.
There is no depth encoder, environment-state input, or task-success head.

The adaptation decouples three hardcoded 14-dimensional projections from the
output. Current state is 10 Cartesian flange/grasp values plus 9 base-frame
camera extrinsic values per camera; output is always 10 values per query. Our
single ZED-left setup therefore has state dimension 19 and eight output queries.
The source patch also exposes the pretrained-backbone flag so inference from a
checkpoint does not require downloading ImageNet weights. These dimension
changes preserve the official CVAE, positional encodings, shared image backbone,
transformer, and heads. This is a Cartesian adaptation of original ACT, rather
than its original ALOHA joint-angle controller.

Inputs use only the current RGB image, current estimated flange/grasp state, and
current camera extrinsics. Future actions are used only by the training-time
CVAE posterior and regression objective. Inference omits future actions and uses
the original zero latent vector. Camera images are normalized with ImageNet RGB
statistics. State and action coordinate normalization is owned by the trainer,
which must fit statistics on the training split and keep grasp on [0, 1].

The gripper channel is the original ACT's unconstrained L1 regression. Deployment
clips its physical score to [0, 1] and uses >=0.5 for closed (1), <0.5 for open (0).
No real robot command is issued by the wrapper or its checks.

`adapter_cuda_smoke.json` records a two-example forward, backward, optimizer step,
and zero-latent inference check at the actual single-camera dimensions.
