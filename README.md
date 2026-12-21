# Brain Tumor Classification with VGG16

Binary classifier that reads a brain MRI and says whether a tumor is present, with a confidence score. Trained with transfer learning on VGG16, served in Streamlit.

**Live demo:** https://mostafa-3bdelaal--brain-tumor-classification.streamlit.app (free tier, first load can take ~30 seconds while the app wakes)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![VGG16](https://img.shields.io/badge/VGG16-ImageNet%20weights-8A2BE2)

## Results on the held-out test set

| Metric | Value |
|---|---|
| Test accuracy | **78.9%** (30 of 38 correct) |
| Precision, no tumor | 0.77 |
| Precision, tumor | 0.80 |
| Recall, no tumor | 0.67 |
| Recall, tumor | 0.87 |
| Macro F1 | 0.77 |

Per-class report from the notebook:

```
              precision    recall  f1-score   support
     no          0.77      0.67      0.71        15
    yes          0.80      0.87      0.83        23
```

The split is small (253 images total, 38 in the test set), so treat the numbers as a signal that the pipeline works, not as a benchmark. Recall on the tumor class is the higher of the two, which is the direction that matters for screening: it misses fewer positive cases than it falsely flags.

## Dataset

[Brain Tumor Dataset on Kaggle](https://www.kaggle.com/datasets/ardnas123/brain-tumor-dataset): 253 MRI images in two folders, `yes` and `no`.

Split stratified on the label, 70 / 15 / 15:

| Split | Images |
|---|---|
| Train | 177 |
| Validation | 38 |
| Test | 38 |

## Model

Transfer learning, not training from scratch:

```
VGG16 (ImageNet, include_top=False, frozen)
  -> Flatten
  -> Dense(256, relu)
  -> Dropout(0.5)
  -> Dense(64, relu)
  -> Dense(2, softmax)
```

Training choices that matter:

- **Frozen convolutional base.** 253 images cannot fine-tune 14M VGG16 parameters without overfitting; the ImageNet features already separate MRI texture well.
- **Augmentation:** rotation 20 degrees, width and height shift 0.1, horizontal flip, zoom 0.1, rescale 1/255. Horizontal flip is safe here: a tumor does not only appear on one side.
- **`ModelCheckpoint` on `val_loss`, `save_best_only`.**
- **`EarlyStopping`, patience 5, `restore_best_weights`.** Best validation loss landed at epoch 11 (0.257); training ran to a 25-epoch maximum.
- **Batch size 16, input 224x224**, which is what VGG16 expects.

## Run it

```bash
git clone https://github.com/mostafa-3bdelaal/Brain-Tumor-Classification.git
cd Brain-Tumor-Classification
pip install -r requirements.txt
streamlit run app.py
```

`app.py` expects `brain_tumor_vgg16.h5` in the working directory. If it is missing, it downloads the trained weights from the Hugging Face model repo [mostafa-3bdelaal/brain-tumor-vgg16](https://huggingface.co/mostafa-3bdelaal/brain-tumor-vgg16) on first launch, then caches the model with `st.cache_resource` so a prediction does not reload it.

Upload a JPG or PNG MRI; the app resizes to 224x224, normalises to 0-1, and prints the class with its confidence.

`train.ipynb` is the full training notebook: data frame construction from folders, stratified split, generators, model, callbacks, accuracy and loss curves, confusion matrix, classification report.

## Limitations

- **Binary only.** It answers tumor / no tumor. It does not grade, localise, or say what kind.
- **Small dataset.** 253 images is enough to show the method, not enough to claim clinical performance.
- **No Grad-CAM yet.** A heatmap would show where the model looked, which is the first thing a medical reviewer asks for.
- **Not a medical device.** Research and learning use only.

## Author

Mostafa Ahmed, AI engineer.
