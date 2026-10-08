# Own photos (real-world test set)

Put your own leaf photos here, one folder per class. The folder name must be one of the 38 class
names in `models/labels.json` (matching ignores case, spaces and punctuation, so
`tomato healthy` or `Tomato___healthy` both work):

```
data/own_photos/
  Tomato___healthy/        IMG_0001.jpg ...
  Tomato___Early_blight/
  Apple___healthy/
  Grape___healthy/
  Pepper,_bell___healthy/
  Potato___healthy/
  Strawberry___healthy/
  Cherry_(including_sour)___healthy/
```

Then run `make own` (re-exports, evaluates the photos with the TFLite model and redraws figure 14).
See the main README, section "Real-world test set", for what and how to photograph.
These photos are git-ignored by default.
