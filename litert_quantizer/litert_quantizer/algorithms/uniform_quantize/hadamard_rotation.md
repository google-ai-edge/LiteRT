<!-- disableFinding(LINE_OVER_80) -->

# Guide to Hadamard & Kronecker Rotation Schemes and Recipe Parameters

This document explains how the orthogonal rotation schemes in
`hadamard_rotation.py` work, how to configure them in quantization recipes, and
how to compare rotation configurations quickly using offline weight quantization
error.

--------------------------------------------------------------------------------

## 1. Mental Model: How Orthogonal Rotation Works

Low-bit symmetric uniform quantization (`int4` / `int2`) suffers when a weight
row or activation channel has large outlier spikes: a single outlier forces a
wide per-channel quantization step size (`scale`), compressing all normal values
into only a few quantization bins.

Multiplying by an orthogonal rotation matrix $$R\in\mathbb{R}^{D\times{D}}$$
($$RR^T=I_D$$) mixes features across the reduction dimension $$D$$, turning
sharp channel spikes into a near-Gaussian distribution with a much smaller
peak-to-RMS ratio:

-   **Linear layers (`FULLY_CONNECTED`, $$Y=XW^T$$)**:
    -   **Offline (during quantization)**: Weight rows are rotated
        $$W_{\text{rot}}=WR$$ and symmetrically quantized (`int8` or `int4` with
        `zero_point = 0`, `int2` with `zero_point = 0` when `centered=false`, or
        centered `int2` with `zero_point = -0.5` when `centered=true`).
    -   **Online (at inference time)**: Input activations are rotated
        $$X_{\text{rot}}=XR$$ before the matrix multiply, so
        $$(XR)(WR)^T=XRR^TW^T=XW^T$$.
-   **Token embeddings (`EMBEDDING_LOOKUP`, $$Y=E[\text{ids}]$$)**:
    -   **Offline (during quantization)**: Embedding rows are rotated
        $$E_{\text{rot}}=ER$$ and symmetrically quantized (`int8` or `int4` with
        `zero_point = 0`, `int2` with `zero_point = 0` when `centered=false`, or
        centered `int2` with `zero_point = -0.5` when `centered=true`).
    -   **Online (at inference time)**: Looked-up embedding rows are un-rotated
        $$Y=E_{\text{rot}}[\text{ids}]R^T$$ immediately after the lookup.

### 1-Stage Block-Hadamard vs. 2-Stage Kronecker Rotation

Sylvester Hadamard matrices $$H_d$$ only exist when $$d$$ is a power of 2
($$d=2^k$$). When a layer dimension $$D$$ is not a power of 2—such as
$$D=2560=10\times{256}$$ or $$D=10240=40\times{256}$$—we factor $$D=m\cdot{d}$$
(where $$d$$ is a power of 2 that evenly divides $$D$$, and $$m=D/d$$) and
choose between two structures:

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| Structure                      | Mathematical Form        | Runtime Ops Inserted per Layer                                                           | Outlier Mixing Scope                                                                   |
| :----------------------------- | :----------------------- | :--------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------- |
| **1-Stage Block-Hadamard**     | $$R = I_m \otimes H_d$$  | 3: `RESHAPE`, **1** `FULLY_CONNECTED` (`[d, d]`), `RESHAPE`                              | Mixes only **within** each $$d$$-element block ($$m$$ independent blocks).             |
| **2-Stage Kronecker Rotation** | $$R = Q_m \otimes H_d$$  | 6: `RESHAPE`, **2** `FULLY_CONNECTED` (`[d, d]`, `[m, m]`), **2** `TRANSPOSE`, `RESHAPE` | Mixes **within** $$d$$-blocks via $$H_d$$ AND **across** all $$m$$ blocks via $$Q_m$$. |
<!-- mdformat on -->

--------------------------------------------------------------------------------

## 2. Quantization Recipe Parameters (`algorithm_key` & `algorithm_params`)

### 2.1 Top-Level `algorithm_key` Options

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| `algorithm_key`                  | What It Does                                                                                               | Hardware / Delegate Support                                                                                                   |
| :------------------------------- | :--------------------------------------------------------------------------------------------------------- | :---------------------------------------------------------------------------------------------------------------------------- |
| `"min_max_uniform_quantize"`     | Naive per-channel symmetric min/max quantization (`scale = max(\|w\|) / q_max`). No clipping, no rotation. | Standard TFLite (`CPU`, `XNNPACK`, `GPU`); see `centered` in Section 2.2 for `INT2` delegate support.                         |
| `"OCTAV"`                        | Iterative L2-optimal clipping threshold (10 Newton-like steps) without rotation.                           | Standard TFLite (`CPU`, `XNNPACK`, `GPU`); see `centered` in Section 2.2 for `INT2` delegate support.                         |
| `"HADAMARD_ROTATION"`            | Rotates weights offline and inserts custom op `aeq.hadamard_rotation` online.                              | **CPU custom kernel only** (not supported on `XNNPACK` / `GPU`); centered `INT2` needs TFLite 2.23+.                          |
| `"DECOMPOSED_HADAMARD_ROTATION"` | Rotates weights offline and inserts standard `RESHAPE -> FULLY_CONNECTED -> RESHAPE` ops online.           | Standard TFLite (`CPU`, `XNNPACK`, `GPU`); see `centered` in Section 2.2 for `INT2` delegate support.                         |
<!-- mdformat on -->

### 2.2 `algorithm_params` Options (for `"DECOMPOSED_HADAMARD_ROTATION"`)

```json
"algorithm_params": {
  "q_init_mode": "none",          // "none" | "auto"
  "sizing_mode": "min_compute",   // "min_compute" | "max_power_of_two"
  "max_hadamard_size": 256,       // power-of-2 cap on d, or null
  "scale_refinement": "mse_grid", // "none" | "mse_grid"
  "centered": true,               // true | false (default true for OCTAV/Hadamard symmetric signed num_bits=2)
  "int2_in_int4": false,          // true | false (symmetric num_bits=4 only)
  "randomize": false,             // true | false
  "q_seed": 0
}
```

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| Parameter           | Type / Default           | Allowed Values                                 | What It Controls                                                                                                                               |
| :------------------ | :----------------------- | :--------------------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------- |
| `q_init_mode`       | `str` (`"none"`)         | `"none"`, `"auto"`                             | `"none"` uses 1-stage Block-Hadamard ($$I_m \otimes H_d$$). `"auto"` enables 2-stage Kronecker rotation ($$Q_m \otimes H_d$$).                 |
| `sizing_mode`       | `str` (`"min_compute"`)  | `"min_compute"`, `"max_power_of_two"`          | How $$D = m \cdot d$$ is factored into block count $$m$$ and Hadamard block size $$d$$ when `q_init_mode="auto"`.                              |
| `max_hadamard_size` | `int` or `None` (`None`) | Power of 2 (`64`, `128`, `256`, ...) or `None` | Upper bound $$d_{\max}$$ on the Hadamard block size $$d$$.                                                                                     |
| `scale_refinement`  | `str` (`"none"`)         | `"none"`, `"mse_grid"`                         | Post-OCTAV per-channel scale refinement to minimize discrete rounding MSE $$\lVert w - s \cdot (q - z) \rVert_2^2$$.                           |
| `centered`          | `bool` (`True` for symmetric signed `num_bits=2` weights under `OCTAV` / `HADAMARD_ROTATION` / `DECOMPOSED_HADAMARD_ROTATION`; `False` for `min_max_uniform_quantize` and otherwise) | `true`, `false` | Uses the 4-level centered `INT2` mid-riser grid $$\{-1.5, -0.5, +0.5, +1.5\}\cdot{s}$$ (`zero_point = -0.5`, `scale = clip / 2`, stored as `INT2` with `BlockwiseQuantization`) for symmetric signed `num_bits=2` weights (default `true` for `OCTAV` and Hadamard; `false` for `min_max_uniform_quantize`). Needs TFLite 2.23+, and `XNNPACK` doesn't delegate it. Pass `"centered": false` to opt out to legacy `zero_point = 0` mid-tread `INT2` (`AffineQuantization`), where `XNNPACK` runs `"CHANNELWISE"` dynamic-range `FULLY_CONNECTED` if the number of input channels is a multiple of 4. |
| `int2_in_int4`      | `bool` (`False`)         | `true`, `false`                                | Restricts symmetric `num_bits=4` weights to the odd codes `{-3, -1, +1, +3}` (`scale = clip / 4`): the same 4 levels as centered `INT2`, in an `INT4` container, for runtimes without centered `INT2` support such as `XNNPACK`. No size reduction over `INT4`. |
| `randomize`         | `bool` (`False`)         | `true`, `false`                                | Multiplies $$H_d$$ by a deterministic random $$\pm 1$$ sign diagonal ($$\text{diag}(s) H_d$$) to break coherent alignment with weights.        |
| `q_seed`            | `int` (`0`)              | Integer seed                                   | Deterministic RNG seed used when `randomize=true` or `q_init_mode="auto"`.                                                                     |
<!-- mdformat on -->

#### How `q_init_mode` Constructs the Rotation

-   **`"none"` (1-Stage Block-Hadamard, $$R=I_m\otimes{H_d}$$)**:
    -   Inserts a single `[d, d]` `FULLY_CONNECTED` op per rotated tensor, where
        $$d$$ is the largest power-of-2 divisor of $$D$$ (up to
        `max_hadamard_size`).
-   **`"auto"` (2-Stage Kronecker, $$R=Q_m\otimes{H_d}$$)**:
    -   Inserts two `FULLY_CONNECTED` ops (`[d, d]` for $$H_d$$ and `[m, m]` for
        $$Q_m$$, with a `TRANSPOSE` before and after the `[m, m]` op),
        selecting the cross-block orthogonal matrix $$Q_m\in{O(m)}$$
        automatically based on $$m=D/d$$:
        1.  **$$m$$ is a power of 2**: Uses an exact Sylvester Hadamard matrix
            $$H_m$$.
        2.  **$$m\le{48}$$ (not a power of 2)**: Uses the Cayley transform
            $$Q_m=(I-A)(I+A)^{-1}$$ of a skew-symmetric Rademacher matrix
            $$A_{ij}=\pm\frac{1}{\sqrt{m}+1}$$, which produces near-uniform
            off-diagonal entries without small-dimension SVD tail spikes.
        3.  **$$m>{48}$$ (not a power of 2)**: Uses the orthogonal polar factor
            $$Q_m=UV^T$$ from the SVD of a random Rademacher matrix
            $$S\in\{\pm{1}\}^{m\times{m}}$$, which has zero diagonal bias and
            $$O(\sqrt{\ln(m)/m})$$ peak magnitude as $$m$$ grows.

#### How `sizing_mode` Selects $$(m,d)$$ When `q_init_mode="auto"`

Let $$d_{\max}$$ be the largest power of 2 that evenly divides $$D$$, capped at
`max_hadamard_size` (if set).

-   When `q_init_mode="none"`, `sizing_mode` is not used: $$d$$ is always
    $$d_{\max}$$.
-   When `q_init_mode="auto"`, `sizing_mode` chooses $$d$$ from the candidate
    powers of 2 $$\{2,4,8,\dots,d_{\max}\}$$.

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| `sizing_mode`        | Which Power-of-2 $$d \in \{2, 4, \dots, d_{\max}\}$$ Is Chosen                                                                                                                                         | Example on $$D = 2560$$ (`max_hadamard_size=256`) | Runtime Compute ($$m + d$$ MACs/elem) |
| :------------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :------------------------------------------------ | :------------------------------------ |
| `"min_compute"`      | Searches all powers of 2 $$d \in \{2, 4, \dots, d_{\max}\}$$ and picks the $$d$$ that minimizes runtime MACs $$(D/d) + d$$ (so $$d \approx m \approx \sqrt{D}$$; ties broken toward the larger $$d$$). | $$d = 64, m = 40$$                                | $$40 + 64 = 104$$ MACs/elem           |
| `"max_power_of_two"` | Always picks $$d = d_{\max}$$ (the largest power-of-2 divisor of $$D$$ up to `max_hadamard_size`), minimizing $$m = D / d_{\max}$$.                                                                    | $$d = 256, m = 10$$                               | $$10 + 256 = 266$$ MACs/elem          |
<!-- mdformat on -->

These MAC counts include only the two `FULLY_CONNECTED` ops. They do not
include the activation memory traffic of the two `TRANSPOSE` ops that the
2-stage rotation inserts, and runtime latency has not been benchmarked yet.

#### How `scale_refinement` Works

OCTAV estimates per-channel clipping scales under a continuous uniform-noise
approximation, which is accurate at `int8` but can be refined at low bit-widths
(`int4` and `int2`) where discrete rounding boundaries matter.

<!-- mdformat off(reason: standard GFM table rendering in Critique and Code Search) -->
| `scale_refinement` | What It Does                                                                                                                                                                                                                                                                                                                                                                                                                                                                               |
| :----------------- | :----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `"none"`           | Uses the analytical OCTAV scale directly.                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| `"mse_grid"`       | 1. **Grid search**: Tests 25 candidate multipliers $$\alpha \in [0.80, 1.20]$$ around each channel's OCTAV scale ($$s = \alpha \cdot s_{\text{octav}}$$) and keeps the $$\alpha$$ with lowest rounding MSE $$\lVert w - s \cdot (q - z) \rVert_2^2$$.<br>2. **Alternating least-squares refinement (2 steps)**: Holding the rounded codes $$q$$ (with effective levels $$q_{\text{eff}} = q - z$$, i.e., $$q + 0.5$$ for centered `INT2` and $$q$$ when $$z = 0$$) fixed, updates the scale to $$s^* = \frac{w \cdot q_{\text{eff}}}{q_{\text{eff}} \cdot q_{\text{eff}}}$$ and re-rounds. |
<!-- mdformat on -->

Tensors with more than 16384 rows, such as large embedding tables, test 15
candidate multipliers instead of 25 to bound quantization time.

#### 2-Bit Mid-Riser Quantization (Centered `INT2` and `int2_in_int4`) and Interaction with `scale_refinement="mse_grid"`

-   **Why 4-level 2-bit mid-riser is needed over uncentered `zero_point = 0`
    `INT2`**: Uncentered symmetric 2-bit quantization (`num_bits=2`,
    `symmetric=true`, `centered=false`) uses the grid
    $$\{-2, -1, 0, +1\}\cdot{s}$$ with $$s = \text{clip}$$ (so $$-2$$ is only
    reached below $$-1.5\cdot\text{clip}$$, leaving effectively 3 levels
    $$\{-1, 0, +1\}\cdot{s}$$ within $$[-\text{clip}, \text{clip}]$$ to preserve
    `zero_point = 0`). That places a wide deadzone bin at zero where
    Hadamard/Kronecker-rotated weights are densest, resulting in higher
    quantization error than the 4-level symmetric mid-riser grid
    $$\{-1.5, -0.5, +0.5, +1.5\}\cdot\Delta$$.
-   **Native centered `INT2` (`num_bits=2`, `symmetric=true`, `centered=true`,
    default for symmetric signed 2-bit weights under `OCTAV`,
    `HADAMARD_ROTATION`, and `DECOMPOSED_HADAMARD_ROTATION`; `false` by default
    for `min_max_uniform_quantize`; pass `"centered": false` to opt out)**:
    -   **Codebook & storage**: $$q\in\{-2,-1,0,+1\}$$ stored as
        `TensorType.INT2` (4 weights per byte) using
        `QuantizationDetails.BlockwiseQuantization` with `FLOAT32` scales and
        `FLOAT32` zero points set to $$-0.5$$.
    -   **Step size & reconstruction**: $$s=\text{clip}/2$$, so dequantized
        values are
        $$\widehat{w}=(q+0.5)\cdot{s}\in\{-1.5s,-0.5s,+0.5s,+1.5s\}$$.
    -   **Rounding rule**:
        $$q=\text{clip}\!\left(\text{round}\!\left(\frac{w}{s}-0.5\right),-2,1\right)$$.
    -   **Runtime support**: Needs TFLite 2.23+, and `XNNPACK` doesn't delegate
        it (see `centered` in the `algorithm_params` table above for `INT2`
        delegate conditions).
-   **`INT4` mid-riser emulation (`num_bits=4`, `symmetric=true`,
    `int2_in_int4=true`)**: For runtimes without centered `INT2` support (see
    `centered` in the `algorithm_params` table above for `INT2` delegate
    conditions), setting `"int2_in_int4": true` on a symmetric 4-bit
    configuration emulates the exact same 4-level reconstruction inside a
    standard signed `INT4` container:
    -   **Codebook**: $$q\in\{-3,-1,+1,+3\}$$ (`zero_point = 0`).
    -   **Effective step size**: $$\Delta=2s_{\text{int4}}$$, where
        $$s_{\text{int4}}=\text{clip}/4$$ is the stored `INT4` scale, giving
        identical dequantized values $$\widehat{w}=s_{\text{int4}}\cdot{q}$$.
    -   **Rounding rule**:
        $$q=2\cdot\text{clip}\!\left(\text{round}\!\left(\frac{w}{2s_{\text{int4}}}-0.5\right),-2,1\right)+1$$.
    -   **Storage caveat**: Because the weights remain stored in `INT4`
        containers during emulation, `"int2_in_int4": true` provides **no
        FlatBuffer file size or runtime memory reduction over `INT4`**.
-   **Why `scale_refinement="mse_grid"` preserves the 4-level mid-riser grid**:
    When `scale_refinement="mse_grid"` is enabled with either centered `INT2`
    (`centered=true`, `zero_point = -0.5`) or `int2_in_int4=true`, both the
    $$\alpha\in[0.80,1.20]$$ multiplier grid search and the two alternating
    least-squares (`ALS`) steps optimize against the mid-riser reconstruction
    ($$(q+0.5)\cdot{s}$$ for centered `INT2`, or $$q\cdot{s_{\text{int4}}}$$ on
    $$\{-3,-1,+1,+3\}$$ for `int2_in_int4=true`).

### 2.3 Two-Pass Quantization Pattern (Model Weights vs. Inserted Rotation Matrices)

When `"DECOMPOSED_HADAMARD_ROTATION"` is applied to a `FULLY_CONNECTED` or
`EMBEDDING_LOOKUP` op, `litert_quantizer` rotates and quantizes that op's weight
table offline, and inserts 1 or 2 new `FULLY_CONNECTED` ops into the graph to
perform the online rotation ($$H_d$$ and $$Q_m$$). Those newly inserted rotation
ops are created with **`float32` constant weights**.

To quantize both the model weights and the newly inserted rotation matrices
cleanly in two passes:

1.  **Pass 1 Recipe (All Model Weights: Transformer Linear Layers +
    Embeddings)**:
    -   Applies `"DECOMPOSED_HADAMARD_ROTATION"` (or `"OCTAV"`) to all
        transformer `FULLY_CONNECTED` layers (e.g., `int4` weights, `int8`
        dynamic activations) **and** to `EMBEDDING_LOOKUP` ops (`int8`, `int4`,
        or `int2`).
    -   Output of Pass 1: All transformer and embedding weights are rotated and
        quantized; all newly inserted rotation matrices
        (`<tensor>_hadamard_matrix` and `<tensor>_cross_block_matrix`, on both
        linear layers and embeddings) have `float32` weights.
2.  **Pass 2 Recipe (Inserted Rotation Matrices Only)**:
    -   Targets only the inserted rotation ops via regex
        `_(?:hadamard_|cross_)?rotated;` with `"min_max_uniform_quantize"` and
        dynamic `int8` activations, setting the **rotation matrix weight
        precision** to:
        -   **8-bit rotation weights** (`num_bits: 8` on rotation matrix
            weights, `int8` dynamic activations), or
        -   **4-bit rotation weights** (`num_bits: 4` on rotation matrix
            weights, `int8` dynamic activations).
    -   Recipe regexes are matched with `re.search` against an op's scope,
        which is its output tensor names joined by `;` (with a trailing `;`).
        The inserted rotation `FULLY_CONNECTED` ops output `<tensor>_rotated`
        (1-stage) or `<tensor>_hadamard_rotated` and `<tensor>_cross_rotated`
        (2-stage), where `<tensor>` is the name of the rotated tensor.

--------------------------------------------------------------------------------

## 3. Exploring and Comparing Schemes Quickly via Offline Weight RMSE

Full end-to-end model quantization, validation, and downstream benchmarking is
slow for large models. Instead of running full model quantization for every
candidate configuration, rotation schemes can be explored and ranked in **three
progressively narrower stages**:

### Stage 1: Stratified Offline Weight Relative RMSE

1.  **Sample 1 representative weight tensor per shape class** directly from the
    float `.tflite` model (e.g., from Layer 0 and a middle transformer layer,
    plus the token embedding table):
    -   `q_proj`: `[4096, 2560]` ($$D=2560$$)
    -   `o_proj`: `[2560, 2048]` ($$D=2048$$, power of 2)
    -   `gate_proj`: `[10240, 2560]` ($$D=2560$$)
    -   `down_proj`: `[2560, 10240]` ($$D=10240$$)
    -   `embedder`: `[262144, 2560]` ($$D=2560$$)
2.  **Rotate, quantize, and dequantize each sample tensor in memory**:
    -   Rotate the weight matrix along its reduction axis:
        $$W_{\text{rot}}=WR$$.
    -   Compute per-channel symmetric quantization scales via OCTAV (+ optional
        `scale_refinement`) and quantize to `int4` or `int2` integers $$Q$$.
    -   Because `hadamard_rotation.py` enforces **symmetric quantization**
        (`symmetric=True` for all rotated weight and embedding tensors),
        dequantization is $$\widehat{W}_{\text{rot}}=\text{scale}\cdot{Q}$$ for
        `zero_point = 0` (`int8`, `int4`, or `centered=False` `int2`) and
        $$\widehat{W}_{\text{rot}}=\text{scale}\cdot(Q + 0.5)$$ for centered
        `int2` (`centered=True`, `zero_point = -0.5`).
    -   *(In code, `hadamard_rotation.get_tensor_quant_params()`—the standard
        `litert_quantizer` per-tensor entry point implemented by every
        quantization algorithm module—performs this exact rotation + OCTAV +
        refinement step and returns `scale` and `quantized_data`.)*
3.  **Compute Relative Frobenius RMSE**:

    -   **When rotation matrices are kept in `float32` ($$\widehat{R}=R$$)**:

        $$\text{RelRMSE}=\frac{\|WR-\widehat{W}_{\text{rot}}\|_F}{\|WR\|_F}$$

        *(Note: Because $$R$$ is orthogonal, $$\|WR\|_F=\|W\|_F$$ and
        $$\|WR-\widehat{W}_{\text{rot}}\|_F=\|W-\widehat{W}_{\text{rot}}R^T\|_F$$,
        so measuring error in the rotated domain or un-rotated domain gives the
        exact same value.)*
    -   **When rotation matrices are quantized to 8-bit or 4-bit weights
        ($$\widehat{R}=\text{dequant}(\text{quant}(R))$$)**:

        $$\text{RelRMSE}_{\text{effective}}=\frac{\|W-\widehat{W}_{\text{rot}}\widehat{R}^T\|_F}{\|W\|_F}$$

        This unified metric reduces to
        $$\frac{\|WR-\widehat{W}_{\text{rot}}\|_F}{\|WR\|_F}$$ when
        $$\widehat{R}=R$$, while also capturing any error introduced by
        quantizing $$H_d$$ and $$Q_m$$ to `int8` or `int4`.

### Stage 2: Forward-Pass Subgraph & Logits Validation

Offline weight RMSE only sees static weights $$W$$; it does not see **input
activation outliers** in $$X$$ or how errors accumulate across transformer
layers. For the top 3–5 survivors from Stage 1:

-   **Fast Embedding Subgraph Check**: A `.litertlm` bundle packages the token
    embedding table as a separate TFLite flatbuffer subgraph
    (`tf_lite_embedder`, exported as `embedder.tflite`) alongside the main
    transformer flatbuffer (`model.tflite`). Because `embedder.tflite` contains
    only the `EMBEDDING_LOOKUP` op (plus its online un-rotation ops after
    quantization), `qt.validate()` can run `embedder.tflite` by itself to
    measure exact output embedding MSE and Cosine Similarity before touching the
    multi-GB transformer backbone.
-   **Single-Pass Prompt Logits Check (`qt.validate()`)**: Feeds a
    fixed set of calibration prompt token IDs through both the float model and
    the quantized model in a single forward pass (without autoregressive
    token-by-token generation) and compares their output logit vectors using
    **SNR**, **Cosine Similarity**, and **KL Divergence**.

### Stage 3: Autoregressive Generation Benchmark

In real usage, the model generates tokens autoregressively (feeding each
predicted token back in as the next input), which can amplify small biases over
hundreds of steps. Running a small sample of a downstream generation benchmark
on the final Pareto-optimal `.litertlm` bundles verifies end-to-end task
accuracy.
