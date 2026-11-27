# Implementation details

## One reasoning position

1. Read the visible prefix through the current position, including earlier
   continuous embeddings. Future CoT and answer tokens are not visible here.
2. Run the Emulator and predict one width-`d` thought for every layer. The
   Emulator uses a layerwise MLP, lexical component embedding, LSTM, and attention
   over earlier depth states. The vertical recurrent state resets each position.
3. Apply the Student's independent `d → 4d → d` MLPs to these predictions.
4. Replace the selected position's hidden state before each Student block.
5. Extract the Student's final normalized state and use it as the next continuous
   embedding in both backbones. Do not detach this vector.

With `K` allocated latent positions, interventions occur at the seed and all
`K` latent positions. Only `K` vectors need to be written into following slots.
The final Student pass replays all interventions and produces text logits.

Continuous reasoning currently recomputes the full visible prefix. Historical
Student and Emulator interventions are replayed separately. Answer decoding
uses the Student KV cache and has an uncached-token equivalence test.

## Tensor shapes

| Value | Shape |
|---|---|
| Token IDs, mask, labels | `[B,T]` |
| Text or continuous input embeddings | `[B,T,d]` |
| Emulator predictions | `L` tensors of `[B,d]` |
| Positions for one intervention | `[B]` |
| Text logits | `[B,T,V]` |

Training supports batches with different question lengths. Generation currently
expects one unpadded example. The GPT-2 context limit constrains prompt plus
generated answer length.

## Gradient and runtime behavior

`requires_grad=False` freezes weights. It does not prevent derivatives with
respect to continuous inputs. The optimizer receives only parameters with
`requires_grad=True`; no `no_grad` block is wrapped around frozen Emulator
computation during training.

Both coupled backbones run with dropout disabled. The single-layer,
dropout-free cuDNN LSTM retains its training reserve buffers whenever autograd
is enabled, including when its parameters are frozen. Gradient checkpointing
recomputes Student blocks and whole Emulator calls to reduce retained memory.

Three boundary/placeholder token embeddings are initialized from the existing
`<<` embedding. Their update policy follows their owning module. Frozen
parameter hashes are checked before and after Phase 2.

## Phase 1 targets

Teacher targets are normalized **pre-block** states. With fixed `delta=2`,
layer `l` reads position `min(question_separator + 2*l, CoT_end)`. The lexical
target is the token at the same position. The target extractor cannot see
answer tokens beyond the CoT separator.

The Emulator's loss is the sum across layers of half the squared Euclidean
state error plus lexical component cross-entropy. Lexical components are
teacher-forced in distillation; coupling and inference use a low-temperature
soft mixture, default `0.05`.

## Release compatibility

This release relocates imports to `lif_cot` and supplies a public `LIFCoT`
alias. The legacy class name and model state-dict keys remain unchanged.
The model equations, loss functions, and feedback graph are retained from the
working research implementation. The original experiment workspace is separate
from this release and is not modified by publication.
