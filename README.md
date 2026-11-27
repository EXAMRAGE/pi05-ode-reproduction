# π0.5 + ODE on LIBERO

The two commit files pin ODE-POLICY and OpenPI. The patch is relative to pristine
OpenPI at the recorded commit and already includes the upstream ODE patch plus
our local changes. Apply it once from the OpenPI checkout.

Use the pinned ODE-POLICY checkout as ODE-POLICY-pi05 under the experiment root.
Place the patched OpenPI checkout under vla/pi05_ode/openpi. Review the scripts
for absolute paths and GPU settings before running on a new machine. Setup and
data preparation are in scripts/setup-pi05.sh and scripts/prepare-pi05.sh.
For an already patched checkout use the environment installation steps from the
setup script without reapplying the upstream patch.

The run uses 5090, seed 42, batch 4, Gemma rank-16 LoRA with original Gemma
weights frozen, full SigLIP and training of query, ODE field and gripper head.
One epoch is 68,366 updates. Warmup is 9,602 updates and the cosine schedule
spans 683,660 updates. RK4 executes eight actions per chunk.
The midpoint uses two fixed states per task (80 episodes). The final evaluation
uses the first ten fixed states per task (400 episodes).

## Results

RTX 5090, one epoch, Gemma LoRA rank 16 and unfrozen SigLIP.

| LIBERO suite | Successes | Success rate |
|---|---:|---:|
| Spatial | 93/100 | 93% |
| Object | 99/100 | 99% |
| Goal | 91/100 | 91% |
| Long | 74/100 | 74% |
| Overall | 357/400 | 89.25% |

The result is 6.75 percentage points below the 96.0% reference in paper Table S2.
The paper uses full-parameter training and a global batch of 384.
The frozen-backbone baseline was 94/400 (23.5%). The midpoint probe for this
run was 61/80 (76.25%), versus 20/80 for the frozen baseline on the same states.
