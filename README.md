# Deep Learning for Time-Series Forecasting and Chest X-Ray Classification

This repository documents two deep-learning coursework experiments: exchange-rate forecasting with Transformer-based models (Q1) and binary chest X-ray classification using a convolutional neural network (Q2). The explanations, code excerpts and experimental outputs are based on the supplied notebook. Q2 is inspired by the CNN architecture of Reshi et al. (2021), with implementation differences explicitly identified below.

## Contents

- [Q1 — Forecasting results and implementation](#q1--forecasting-results-and-implementation)
- [Q2 — Chest X-ray classification](#q2--chest-x-ray-classification)
- [Q2 results and interpretation](#q2-results-and-interpretation)
- [Reproducibility and limitations](#reproducibility-and-limitations)
- [References](#references)

## Q1 — Forecasting results and implementation

### 1. Training curves and predictions

The following figures are extracted directly from the saved notebook outputs, without retraining or modifying the reported curves. They represent different experiments; their losses should not be compared as if the data scaling, prediction task and partitioning were identical.

![Q1.1 — Training and test MSE for the attention experiment (cell 12).](assets/cell_12_output_01.png)

*Q1.1 — Training and test MSE for the attention experiment (cell 12).*

The saved log reports training loss decreasing to 0.1433 and test loss to 0.1444 at epoch 100. The class named `FlashAttention` computes explicit attention scores; it is not evidence that the hardware-optimized FlashAttention algorithm was executed. The stored cell also depends on definitions from preceding cells and contains an embedding-interface mismatch.

![Q1.2 — Average training and evaluation losses across five shuffled folds (cell 13).](assets/cell_13_output_01.png)

*Q1.2 — Average training and evaluation losses across five shuffled folds (cell 13).*

The curves decline rapidly and then plateau. The experiment uses one currency series per input sequence and a 96-step forecasting horizon. Overlapping windows are shuffled across folds, so these curves do not constitute leakage-free chronological forecasting validation.

![Q1.3 — Saved actual-versus-predicted values (cell 15).](assets/cell_15_output_00.png)

*Q1.3 — Saved actual-versus-predicted values (cell 15).*

The forecast broadly follows the plotted observations, but the plot alone does not establish accuracy on unseen future periods. The cell uses the current `model` and `test_loader` in notebook memory; the precise run that produced the saved figure cannot be independently established from that cell alone.

![Q1.4 — Loss curves for the 720-step direct forecasting experiment (cell 34).](assets/cell_34_output_01.png)

*Q1.4 — Loss curves for the 720-step direct forecasting experiment (cell 34).*

Training MSE decreased from 0.3047 to 0.0055 over 70 epochs. Test MSE decreased from 0.2425 to a minimum recorded value of 0.0287 at epoch 49, before ending at 0.0352. The increasing gap between training and test losses suggests possible overfitting. The class is called `iTransformer` in this cell, but its attention operates over time tokens; despite the notebook heading “TransformerFFT”, no FFT is performed in the saved implementation.

### 2. Dataset and forecasting formulation

The exchange-rate file contains 7,588 observations and eight numeric variables according to the notebook’s descriptive statistics (cell 36). Let $x_t\in\mathbb{R}^{C}$, with $C=8$, denote a multivariate observation. For lookback $L$ and horizon $H$, a supervised example is

$$
X_i=[x_i,\ldots,x_{i+L-1}]\in\mathbb{R}^{L\times C},\qquad
Y_i=[x_{i+L},\ldots,x_{i+L+H-1}]\in\mathbb{R}^{H\times C}.
$$

Min–max scaling used in some cells is $x'=(x-x_{\min})/(x_{\max}-x_{\min})$ for a nonconstant variable. Other cells use standardization $x'=(x-\mu)/\sigma$. For a defensible evaluation, these statistics must be fitted to training observations only. The original code sometimes fits the scaler before partitioning.

```python
# Cell 3: original window construction
class TimeSeriesDataset(Dataset):
    def __init__(self, sequences):
        self.sequences = sequences
    def __len__(self):
        return len(self.sequences)
    def __getitem__(self, index):
        return self.sequences[index]

def create_sequences(data, input_length=96, horizon=96):
    sequences = []
    for i in range(len(data) - input_length - horizon):
        x = torch.tensor(data[i:i+input_length], dtype=torch.float32)
        y = torch.tensor(data[i+input_length:i+input_length+horizon],
                         dtype=torch.float32)
        sequences.append((x, y))
    return sequences
```

The original loop omits the final valid window; adding `+1` would include it. The original experiment partitions windows 70:30, which allows raw observations to overlap across the boundary. A recommended improvement is to split raw observations chronologically before constructing windows, then fit the scaler only on training data.

### 3. Transformer versus inverted Transformer

In a conventional Transformer for time series, each time step is embedded into a token. In a multivariate iTransformer, the entire history of each variable becomes a token. Thus, for batch size $B$ and embedding size $D$,

$$
X\in\mathbb{R}^{B\times L\times C}\xrightarrow{\mathrm{transpose}}X^\top\in\mathbb{R}^{B\times C\times L}\xrightarrow{W_e,b_e}Z\in\mathbb{R}^{B\times C\times D}.
$$

A shared linear projection maps $L$ historical values into $D$ features. Self-attention can then operate across the $C$ variables, and a shared projection from $D$ to $H$ provides the forecast for each variable. The attention matrix changes from $L\times L$ to $C\times C$. This is a conceptual distinction; not all experiments in the notebook implement genuine cross-variable attention.

![Original Transformer versus iTransformer illustration](https://github.com/user-attachments/assets/6cad2778-2dc2-48a4-849b-cf8308fa3502)

*Architecture illustration retained from the original README.*

![Original exchange-rate data preview](https://github.com/user-attachments/assets/f513530a-dd10-478a-bc47-86d502394fde)

For each attention head with dimension $d_h=D/h$,

$$Q=ZW_Q,\quad K=ZW_K,\quad V=ZW_V,$$

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}\right)V.$$

$$\operatorname{MHA}(Z)=\operatorname{Concat}(A_1,\ldots,A_h)W_O.$$

The feed-forward network acts independently on each token:

$$\operatorname{FFN}(z)=W_2\operatorname{ReLU}(W_1z+b_1)+b_2.$$

The post-normalization encoder used in cell 13 computes

$$U=\operatorname{LN}(Z+\operatorname{MHA}(Z)),\qquad Z'=\operatorname{LN}(U+\operatorname{FFN}(U)).$$

The following embedding is the actual single-variable version from the notebook. Its token count is one, so attention has no other variable token to attend to.

```python
class DataEmbedding_inverted(nn.Module):
    def __init__(self, time_steps, d_model, dropout=0.1):
        super(DataEmbedding_inverted, self).__init__()
        self.value_embedding = nn.Linear(time_steps, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        x = x.squeeze(-1)
        x = self.value_embedding(x)
        x = x.unsqueeze(1)
        return self.dropout(x)
```

```python
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        self.linear_k = nn.Linear(d_model, d_model)
        self.linear_v = nn.Linear(d_model, d_model)
        self.linear_q = nn.Linear(d_model, d_model)
        self.softmax = nn.Softmax(dim=-1)
        self.output_layer = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, mask=None):
        batch_size = q.size(0)

        # Transform Q, K, V
        q = self.linear_q(q).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.linear_k(k).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.linear_v(v).view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)

        # Attention score calculation
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attention = self.softmax(scores)

        # Attention application on V
        context = torch.matmul(attention, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)

        # Final output layer
        output = self.output_layer(context)
        return output
```

```python
class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        super().__init__()
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, src):
        src2 = self.attention(src, src, src)
        src = self.norm1(src + src2)
        src2 = self.ff(src)
        src = self.norm2(src + src2)
        return src


class Transformer(nn.Module):
    def __init__(self, feature_size, d_model, num_layers, num_heads, d_ff, dropout=0.1):
        super().__init__()
        # Initialize the embedding module using DataEmbedding_inverted
        self.embedding = DataEmbedding_inverted(feature_size, d_model, dropout=dropout)
        self.pos_encoder = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([TransformerEncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, pred_length)

    def forward(self, src):
        # Apply embedding to the source data
        src = self.embedding(src)
        # Apply positional encoding to the embedded data
        src = self.pos_encoder(src)
        for layer in self.layers:
            src = layer(src)
        src = self.norm(src)
        # The output layer to predict the sequence
        output = self.output_layer(src[:, 0, :])  # Adjust to take the output of the first time step only
        return output
```

**Implementation notes.** Cell 13 defines `Transformer` but instantiates `ITransformer`, which is not defined in that cell. Its sinusoidal positional encoding indexes the first dimension of a batch-first tensor, so the offset depends on batch position rather than token position. Consequently, the saved output should not be presented as a verified reproduction of the published iTransformer architecture. Full source snapshots are provided in [`source/cell_13.py`](source/cell_13.py) and [`source/cell_34.py`](source/cell_34.py).

### 4. Training objective and additional experiments

$$\mathcal L_{\mathrm{MSE}}=\frac{1}{BHC}\sum_{b=1}^{B}\sum_{j=1}^{H}\sum_{c=1}^{C}(\widehat Y_{bjc}-Y_{bjc})^2.$$

The notebook uses Adam and MSE for forecasting. Cell 17 uses five shuffled folds, only 20% of each fold's training indices, and a scalar target `y[:, 0, 0]`; the reported average $R^2=0.5989$ therefore pertains to the first future observation of the first variable, not a 336-step multivariate forecast.

$$R^2=1-\frac{\sum_i(y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.$$

| Notebook cell (zero-based) | Experiment | Saved evidence |
|---|---|---|
| 3 | Custom temporal Transformer; intended horizons 96, 192, 336, 720 | Partial log for horizon 96 only |
| 10 | Attempted inverted-embedding encoder | No saved outputs; incompatible embedding call |
| 12 | Attention experiment, 500-step lookback, 192-step forecast in window code | Loss plot; runtime dependencies/mismatched embedding interface |
| 13 | Single-variable embedding, 96-step lookback/forecast, five folds | Average loss plot; unresolved model class name |
| 17 | Reduced training fraction, scalar forecast | Mean fold $R^2=0.5989$ |
| 34 | 10-step lookback, 720-step forecast, four encoder layers, two heads | Saved 70-epoch curve |

<details>
<summary>Additional Q1 figures from the original README</summary>

The original external image links are preserved below in their original order. Their run-specific settings cannot be verified from the supplied notebook; use the notebook-derived figures above for traceable numerical discussion.

![Original Q1 figure 1](https://github.com/user-attachments/assets/00adaac8-45b8-4e1d-94bd-1146d7b356f1)

![Original Q1 figure 2](https://github.com/user-attachments/assets/b4270d3e-6390-422e-a994-f189c9a89c13)

![Original Q1 figure 3](https://github.com/user-attachments/assets/332fc35d-bea8-496d-b312-5e15552ade6f)

![Original Q1 figure 4](https://github.com/user-attachments/assets/2a89453b-7bb8-4a17-a6c6-a8f191d96d53)

![Original Q1 figure 5](https://github.com/user-attachments/assets/a259f86f-5486-4d5c-a380-55bd8cce933e)

![Original Q1 figure 6](https://github.com/user-attachments/assets/747f9510-23d8-4d53-9828-88b19d83f7e7)

![Original Q1 figure 7](https://github.com/user-attachments/assets/d54ddce5-2744-4483-a1b7-8aefe64c584f)

![Original Q1 figure 8](https://github.com/user-attachments/assets/1482ebc2-ee58-4fdd-9992-e58ce315f2df)

![Original Q1 figure 9](https://github.com/user-attachments/assets/8fe4bb7f-8bd5-4efd-b1da-e379af92a8dd)

![Original Q1 figure 10](https://github.com/user-attachments/assets/abe2c371-3c11-418e-a5ca-655f09fb515c)

![Original Q1 figure 11](https://github.com/user-attachments/assets/8c5a633c-c54f-4bd0-8a62-1588ec8b4e81)

![Original Q1 figure 12](https://github.com/user-attachments/assets/787ad0c2-ab04-4ef3-84b3-bed2f600af22)

![Original Q1 figure 13](https://github.com/user-attachments/assets/80f9b184-f9f8-4aa6-a104-4bc6654864b5)

</details>

## Q2 — Chest X-ray classification

### 1. Research objective and reference paper

Q2 investigates a binary classification problem: distinguish images labeled COVID from images labeled NORMAL. The reference is Reshi et al., *An Efficient CNN Model for COVID-19 Disease Detection Based on X-Ray Image Classification*, Complexity (2021), Article 6621607, [DOI: 10.1155/2021/6621607](https://doi.org/10.1155/2021/6621607).

The paper uses a balanced dataset, expert image screening, augmentation by horizontal flipping and rotations, and six convolutional layers. It reports 800 training images, 100 held-out images and 200 images for independent validation. The notebook instead uses 148 original training images and 40 test images. The paper's results must not be attributed to this implementation.

```mermaid
flowchart TD
    A[Original training images] --> B[Read image and assign class]
    B --> C[Resize]
    C --> D[Training-only augmentation]
    D --> E[Normalize pixels]
    E --> F[Six convolutional blocks]
    F --> G[Flatten and dense classifier]
    G --> H[Sigmoid probability]
    I[Separate test archive] --> J[Matching resize and normalization]
    J --> G2[Trained CNN inference]
    H --> K[Training-set metrics]
    G2 --> L[Test confusion matrix and classification report]
```

### 2. Dataset structure and label encoding

The original notebook (cell 19) reads the files from the following class directories:

```text
train/
├── COVID/    # 74 readable originals
└── NORMAL/   # 74 readable originals
test/
├── COVID/    # 20 test images
└── NORMAL/   # 20 test images
```

The actual nested archive paths differ between cells 27 and 28; the dataset is not included in the uploaded materials. The source of the archives and patient identifiers are not documented. The class order is significant: `COVID = 0`, `NORMAL = 1`. Consequently, the sigmoid output represents the estimated score for NORMAL, rather than COVID.

| Dataset | COVID | NORMAL | Total | Input shape |
|---|---:|---:|---:|---|
| Original training images | 74 | 74 | 148 | 150 × 150 grayscale preview |
| Random flip variant | 148 | 148 | 296 | 224 × 224 × 1 |
| Flip + rotation variant | 592 | 592 | 1,184 | 150 × 150 × 3 |
| Separate test archive | 20 | 20 | 40 | 150 × 150 × 3 |

The counts after augmentation refer to image instances, not additional independent patients. The training sample count is balanced; no additional class balancing was necessary for these arrays.

```python
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

CATEGORIES = ["COVID", "NORMAL"]
# Set these to the actual extracted directory paths.
TRAIN_DIR = Path("train")
TEST_DIR = Path("test")
```

### 3. Image augmentation: horizontal flip and rotation

For an image $I$ of width $W$, horizontal reflection maps the pixel at $(x,y)$ to $(W-1-x,y)$:

$$I_{\mathrm{flip}}(x,y)=I(W-1-x,y).$$

A rotation of angle $\theta$ about image center $(c_x,c_y)$ is represented in OpenCV by the affine transformation

$$
M_\theta=\begin{bmatrix}
\cos\theta & \sin\theta & (1-\cos\theta)c_x-\sin\theta c_y\\
-\sin\theta & \cos\theta & \sin\theta c_x+(1-\cos\theta)c_y
\end{bmatrix}.
$$

The following functions reproduce the transformation logic of cell 23. Unlike the paper's five versions per original image, the notebook also rotates each horizontally flipped image and produces eight versions per original:

$$N_{\mathrm{aug}}=2\times4\times148=1184.$$

The 90°, 180° and 270° rotations are historical coursework choices. They can create anatomically unrealistic radiograph orientations; their suitability must be assessed rather than assumed.

```python
def rotate_image(img, angle):
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))

def augment_image(img):
    flipped = cv2.flip(img, 1)
    aug_images = [img, flipped]
    for angle in [90, 180, 270]:
        aug_images.append(rotate_image(img, angle))
        aug_images.append(rotate_image(flipped, angle))
    return aug_images

def augment_random_flip(img):
    # Cell 25: the second instance may be identical to the original.
    return [img, cv2.flip(img, 1) if np.random.rand() > 0.5 else img]
```

### 4. Reading, resizing and normalizing the images

The full-augmentation branch loads three-channel images with OpenCV. `IMREAD_COLOR` produces BGR channel order, not RGB; consistent channel ordering is maintained during training and testing. The flip-only branch reads grayscale images. Intensities are scaled to $[0,1]$ using

$$I_{\mathrm{norm}}=\frac{I}{255}.$$

The following consolidated loader is a documentation refactor of cells 23, 25 and 28. It applies augmentation only when requested, keeps test images unchanged except for resize and normalization, and adds a channel dimension to grayscale arrays.

```python
def load_images_labels(base_dir, size, channels, augment=None):
    images, labels = [], []
    flag = cv2.IMREAD_COLOR if channels == 3 else cv2.IMREAD_GRAYSCALE
    for label, category in enumerate(CATEGORIES):
        for path in sorted((Path(base_dir) / category).iterdir()):
            img = cv2.imread(str(path), flag)
            if img is None:
                continue
            img = cv2.resize(img, (size, size))
            variants = augment(img) if augment else [img]
            for v in variants:
                if channels == 1:
                    v = v[..., None]
                images.append(v)
                labels.append(label)
    return np.asarray(images, dtype=np.float32) / 255.0, np.asarray(labels)

X_train, y_train = load_images_labels(TRAIN_DIR, 150, 3, augment_image)
X_test, y_test = load_images_labels(TEST_DIR, 150, 3)
print(X_train.shape, y_train.shape, X_test.shape, y_test.shape)
```

Expected shapes based on the saved notebook counts are `(1184, 150, 150, 3)`, `(1184,)`, `(40, 150, 150, 3)` and `(40,)`.

### 5. CNN architecture and mathematical formulation

The architecture uses convolutional filter counts of 64, 64, 128, 128, 256 and 256, each followed by batch normalization and 2 × 2 max pooling. After flattening, two dense layers of 512 and 256 units precede a single sigmoid output. The paper includes dropout layers at a 20% rate; the notebook imports `Dropout` but does not instantiate it. Cell 23 also inserts an extra batch-normalization layer after the final pooling operation.

#### 5.1 Convolution and ReLU

For the $k$-th output channel, with $C_{in}$ input channels and a 3 × 3 kernel, the cross-correlation operation implemented by Keras is

$$z_{i,j,k}=b_k+\sum_{c=1}^{C_{in}}\sum_{u=0}^{2}\sum_{v=0}^{2}W_{u,v,c,k}x_{i+u,j+v,c}.$$

ReLU introduces nonlinearity:

$$a_{i,j,k}=\max(0,z_{i,j,k}).$$

The spatial output size for one axis is

$$n_{out}=\left\lfloor\frac{n_{in}+2p-k}{s}\right\rfloor+1,$$

where $p$ denotes padding, $k$ kernel size and $s$ stride. The convolutional trainable parameter count including bias is $(k_hk_wC_{in}+1)C_{out}$.

#### 5.2 Batch normalization

For each channel, batch normalization computes training-batch statistics (including spatial positions for convolutional activations):

$$\mu_B=\frac{1}{m}\sum_{i=1}^{m}a_i,\qquad\sigma_B^2=\frac{1}{m}\sum_{i=1}^{m}(a_i-\mu_B)^2,$$

$$\widehat a_i=\frac{a_i-\mu_B}{\sqrt{\sigma_B^2+\epsilon}},\qquad y_i=\gamma\widehat a_i+\beta.$$

The learned scale and shift are $\gamma$ and $\beta$. At inference, moving statistics are used rather than the current mini-batch statistics. The notebook applies ReLU inside `Conv2D` before batch normalization.

#### 5.3 Max pooling

A 2 × 2 pool with stride two selects the maximum value of a local region in each channel:

$$p_{i,j,c}=\max_{u,v\in\{0,1\}}y_{2i+u,2j+v,c}.$$

Pooling reduces spatial dimensions without introducing trainable weights.

#### 5.4 Flatten, dense layers and sigmoid

Flattening maps $F\in\mathbb{R}^{h\times w\times c}$ to $f\in\mathbb{R}^{hwc}$. Dense layers compute $h=\operatorname{ReLU}(Wf+b)$, followed by batch normalization. The final scalar logit $z=w^Th+b$ is transformed by

$$\hat p=\sigma(z)=\frac{1}{1+e^{-z}}.$$

Since NORMAL has label 1, the prediction rule is NORMAL if $\hat p>0.5$, otherwise COVID. The COVID score is $1-\hat p$.

#### 5.5 Spatial dimension audit and corrected model

**Important reproducibility issue:** the original 150 × 150 implementation does not explicitly set convolutional padding. Keras defaults to `valid`, and six consecutive convolution/pooling blocks would reduce the spatial size as follows:

$$150\to74\to36\to17\to7\to2\to\text{invalid}.$$

A 3 × 3 convolution cannot operate on a 2 × 2 feature map with valid padding. Thus, the saved cell 23 outputs cannot be reproduced from its currently visible architecture alone. The following proposed revision sets `padding="same"` on the six convolutions in the 150-pixel branch. This is a mathematical correction, not the architecture verified to have produced the saved metrics. The 224-pixel branch is dimensionally valid with its original `valid` padding.

| Block | Filters | Corrected 150-pixel conv → pool | Original 224-pixel conv → pool |
|---|---:|---|---|
| Input | — | 150 × 150 × 3 | 224 × 224 × 1 |
| 1 | 64 | 150 → 75 | 222 → 111 |
| 2 | 64 | 75 → 37 | 109 → 54 |
| 3 | 128 | 37 → 18 | 52 → 26 |
| 4 | 128 | 18 → 9 | 24 → 12 |
| 5 | 256 | 9 → 4 | 10 → 5 |
| 6 | 256 | 4 → 2 | 3 → 1 |
| Flatten | — | 1,024 | 256 |
| Dense + BN | 512 | 512 | 512 |
| Dense + BN | 256 | 256 | 256 |
| Sigmoid | 1 | 1 | 1 |

Each spatial size in the table denotes both height and width. For the proposed corrected 150-pixel model, the convolutional blocks have 1,145,408 convolutional parameters and the flatten-to-dense layer has 524,800 parameters (including biases). Batch normalization and the remaining dense layers add further parameters; `model.summary()` reports the complete count.

```python
def build_cnn(size=150, channels=3):
    padding = "same" if size == 150 else "valid"
    model = models.Sequential([layers.Input(shape=(size, size, channels))])
    for filters in [64, 64, 128, 128, 256, 256]:
        model.add(layers.Conv2D(filters, (3, 3), padding=padding,
                                activation="relu"))
        model.add(layers.BatchNormalization(axis=-1))
        model.add(layers.MaxPooling2D((2, 2)))
    if size == 150:
        model.add(layers.BatchNormalization(axis=-1))
    model.add(layers.Flatten())
    for units in [512, 256]:
        model.add(layers.Dense(units, activation="relu"))
        model.add(layers.BatchNormalization(axis=-1))
    model.add(layers.Dense(1, activation="sigmoid"))
    return model

model = build_cnn(150, 3)
model.summary()
```

The exact original model definitions can be inspected in [`source/cell_23.py`](source/cell_23.py) and [`source/cell_25.py`](source/cell_25.py). They are preserved without silently repairing the source or assigning new results to it.

### 6. Training: binary cross-entropy and Adam

The network is trained using binary cross-entropy, where $y_i\in\{0,1\}$ and $\hat p_i$ is the predicted probability for label 1:

$$\mathcal L_{\mathrm{BCE}}=-\frac{1}{N}\sum_{i=1}^{N}\left[y_i\log\hat p_i+(1-y_i)\log(1-\hat p_i)\right].$$

Adam updates each parameter $\theta$ using exponentially weighted gradient moments. At step $t$,

$$g_t=\nabla_\theta\mathcal L_t,\quad m_t=\beta_1m_{t-1}+(1-\beta_1)g_t,\quad v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2,$$

$$\widehat m_t=\frac{m_t}{1-\beta_1^t},\qquad\widehat v_t=\frac{v_t}{1-\beta_2^t},\qquad \theta_t=\theta_{t-1}-\eta\frac{\widehat m_t}{\sqrt{\widehat v_t}+\epsilon}.$$

Both notebook CNN runs specify Adam, 50 epochs and batch size 32. The original code does not specify a validation split, early stopping or an explicit learning rate; Keras defaults apply.

```python
model.compile(optimizer="adam", loss="binary_crossentropy",
              metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=50, batch_size=32)

# Repeat the flip-only branch with the matching input shape if desired:
# X_flip, y_flip = load_images_labels(TRAIN_DIR, 224, 1, augment_random_flip)
# flip_model = build_cnn(224, 1)
# flip_model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
# flip_model.fit(X_flip, y_flip, epochs=50, batch_size=32)
```

### 7. Evaluation on a separate test archive

The test loader must use exactly the same resize, channel count and pixel scaling as the selected trained model. In cell 28, the test data are three-channel 150 × 150 images. However, the immediately preceding training cell overwrites `model` with a 224 × 224 grayscale model. The notebook does not explicitly reload the three-channel model before testing. The saved test confusion matrix is therefore reported below as a historical output with uncertain model provenance, not as a verified result of the corrected model.

```python
# Evaluate the matching 150-pixel model explicitly.
def evaluate(model, X, y):
    p = model.predict(X, verbose=0).ravel()
    pred = (p > 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    print(classification_report(y, pred, labels=[0, 1],
                                target_names=CATEGORIES, digits=4,
                                zero_division=0))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CATEGORIES, yticklabels=CATEGORIES)
    plt.xlabel("Predicted class")
    plt.ylabel("Actual class")
    plt.title("Confusion matrix")
    plt.show()
    return cm

train_cm = evaluate(model, X_train, y_train)
test_cm = evaluate(model, X_test, y_test)
```

Treating COVID as the positive clinical class, the matrix in the notebook's class order is

$$CM=\begin{bmatrix}TP&FN\\FP&TN\end{bmatrix}.$$

$$\mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\qquad\mathrm{Precision}=\frac{TP}{TP+FP},$$

$$\mathrm{Sensitivity}=\frac{TP}{TP+FN},\qquad\mathrm{Specificity}=\frac{TN}{TN+FP},$$

$$F_1=\frac{2\,\mathrm{Precision}\,\mathrm{Sensitivity}}{\mathrm{Precision}+\mathrm{Sensitivity}}.$$

## Q2 results and interpretation

The following confusion matrices are original notebook outputs. Training and test evidence are deliberately kept separate.

![Q2.1 — Training-set confusion matrix for the full-augmentation run (cell 23).](assets/cell_23_output_01.png)

*Q2.1 — Training-set confusion matrix for the full-augmentation run (cell 23).*

The saved matrix contains 592 correctly classified instances per class, with no observed training errors. Its 100% training accuracy is not a test result. The current cell architecture has the dimension inconsistency described above.

![Q2.2 — Training-set confusion matrix for the random-flip run (cell 25).](assets/cell_25_output_02.png)

*Q2.2 — Training-set confusion matrix for the random-flip run (cell 25).*

All 148 COVID instances are classified correctly, but only 53 of the 148 NORMAL instances are classified correctly. The remaining 95 NORMAL instances are predicted as COVID. Training-set accuracy calculated from the matrix is 201/296 = 67.91%. The final training log (0.9904 accuracy) conflicts with the later inference report; the exact cause cannot be established from the notebook. Batch-normalization inference behavior and notebook state would be relevant points to investigate, not confirmed explanations.

![Q2.3 — Saved test-archive confusion matrix (cell 28).](assets/cell_28_output_01.png)

*Q2.3 — Saved test-archive confusion matrix (cell 28).*

The matrix contains $TP=20$, $FN=0$, $FP=1$, and $TN=19$ when COVID is treated as positive.

$$\mathrm{Accuracy}=\frac{20+19}{40}=0.975=97.5\%.$$

$$\mathrm{Precision}_{COVID}=\frac{20}{21}=95.24\%,\quad \mathrm{Sensitivity}=100\%,\quad\mathrm{Specificity}=95\%.$$

$$F_{1,COVID}=\frac{40}{41}=97.56\%.$$

The saved classification report displays accuracy as 0.97; the exact ratio derived from the confusion matrix is 0.975. Only one of the 40 images was misclassified. This small test sample and unresolved model identity limit the inference that can be drawn from the reported value.

| Recorded evaluation | COVID TP | COVID FN | COVID FP | COVID TN | Accuracy from counts |
|---|---:|---:|---:|---:|---:|
| Full augmentation, training | 592 | 0 | 0 | 592 | 100% |
| Random flip, training | 148 | 0 | 95 | 53 | 67.91% |
| Test archive, saved output | 20 | 0 | 1 | 19 | 97.50% |

The two augmentation runs differ in image size, channel count, augmentation protocol and architecture details. Their training accuracies therefore cannot establish a causal benefit of one augmentation strategy. A controlled comparison would use the same patient-level split, architecture, normalization and model-selection protocol, changing only augmentation.

## Reproducibility and limitations

### Running the code

The notebook uses Google Colab paths. Extract the training and test archives to separate directories, check the exact class-folder paths, and install the dependencies in a dedicated environment:

```bash
pip install numpy pandas matplotlib scikit-learn torch tensorflow opencv-python seaborn
```

The `source/` directory contains unmodified snapshots of relevant original notebook cells (zero-based numbering). The snippets in Q2 form a consolidated, dimension-corrected example; they are not a new experiment. No dataset archives, model checkpoints, or verified package-version lockfile were provided. The models have not been retrained for this README.

Before reporting new results, use patient-level train/validation/test partitions wherever patient identifiers are available, ensure augmented images remain exclusively within the training partition, check duplicates across archives, select hyperparameters on validation data only, and record seeds, model checkpoints, class order and software versions. For Q1, use chronological splits with no overlapping target periods and train-only scaling; a persistence forecast should be included as a baseline. For Q2, both augmentation methods should be re-evaluated with identical preprocessing and architecture. The study is a coursework exercise, not a clinically validated diagnostic tool. Raw radiograph screenshots are not included in the documentation bundle because the original images may contain embedded annotations and their redistribution status is unverified.

## References

1. Reshi, A. A., Rustam, F., Mehmood, A., et al. (2021). An Efficient CNN Model for COVID-19 Disease Detection Based on X-Ray Image Classification. *Complexity*, 2021, 6621607. https://doi.org/10.1155/2021/6621607
2. Liu, Y., Hu, T., Zhang, H., et al. (2024). iTransformer: Inverted Transformers Are Effective for Time Series Forecasting. *ICLR 2024*. https://arxiv.org/abs/2310.06625
3. Supplied `Jupiter NoteBook.ipynb` and original `README(6).md`: implementation and saved experimental evidence.

