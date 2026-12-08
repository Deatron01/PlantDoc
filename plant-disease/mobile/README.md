# Mobile integration notes

**Status:** the Android app in `android/` builds (`gradlew assembleDebug`) and was run on a Samsung SM-S926B (Android 17).
It uses LiteRT 1.4.2 (16 KB page-size compatible) and a Pillow-compatible bilinear resize (`Resample.kt`, unit-tested against Pillow).
Verified on a laptop CPU: the `.tflite` file gives the same predictions as the Keras model
(see `reports/tables/export_verification.csv`).

## What to ship

| file | purpose |
|---|---|
| `models/plant_disease_fp16.tflite` | recommended for phones: half the size of float32, same predictions |
| `models/plant_disease.tflite` | float32 reference |
| `models/plant_disease_int8.tflite` | smallest; check `export_verification.csv` for its accuracy before using |
| `models/labels.json` | class order (index → class name) |
| `app/disease_info.json` | Hungarian/English names, descriptions and care tips |

## Input / output contract (identical for every runtime)

* input: `float32[1, H, W, 3]`, RGB, values **0…255** (do NOT divide by 255 - the normalisation layer is inside the model). `H = W =` the `img_size` in `models/model_card.json`.
* preprocessing: apply EXIF rotation → centre-crop to a square → bilinear resize to `H×W`.
* output: `float32[1, 38]` softmax probabilities; show top-3; warn when top-1 < 0.60 or (top-1 − top-2) < 0.15.

## Flutter (shortest path)

`pubspec.yaml`:

```yaml
dependencies:
  tflite_flutter: ^0.11.0
  image: ^4.2.0
  image_picker: ^1.1.2
flutter:
  assets:
    - assets/plant_disease_fp16.tflite
    - assets/labels.json
```

```dart
import 'dart:convert';
import 'dart:typed_data';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

class LeafClassifier {
  late final Interpreter _interpreter;
  late final List<String> labels;
  late final int size;

  Future<void> load() async {
    _interpreter = await Interpreter.fromAsset('assets/plant_disease_fp16.tflite',
        options: InterpreterOptions()..threads = 4);
    size = _interpreter.getInputTensor(0).shape[1];
    labels = List<String>.from(jsonDecode(await rootBundle.loadString('assets/labels.json'))['class_names']);
  }

  /// Returns the top-3 (label, probability) pairs.
  List<MapEntry<String, double>> classify(Uint8List jpegBytes) {
    var im = img.bakeOrientation(img.decodeImage(jpegBytes)!);          // EXIF rotation
    final side = im.width < im.height ? im.width : im.height;          // centre crop
    im = img.copyCrop(im, x: (im.width - side) ~/ 2, y: (im.height - side) ~/ 2, width: side, height: side);
    im = img.copyResize(im, width: size, height: size, interpolation: img.Interpolation.linear);
    final input = [List.generate(size, (y) => List.generate(size, (x) {
      final p = im.getPixel(x, y);
      return [p.r.toDouble(), p.g.toDouble(), p.b.toDouble()];          // 0..255, no scaling
    }))];
    final output = [List<double>.filled(labels.length, 0)];
    _interpreter.run(input, output);
    final ranked = List.generate(labels.length, (i) => MapEntry(labels[i], output[0][i]))
      ..sort((a, b) => b.value.compareTo(a.value));
    return ranked.take(3).toList();
  }
}
```

Steps: `flutter create plantdoc_app` → copy the two assets → add the class above → call
`image_picker` (camera or gallery) and pass the bytes to `classify`.

## Android (Kotlin, without Flutter)

Gradle: `implementation("com.google.ai.edge.litert:litert:1.0.1")` (or
`org.tensorflow:tensorflow-lite:2.16.1`). Put the model in `app/src/main/assets/`.

```kotlin
val interpreter = Interpreter(FileUtil.loadMappedFile(context, "plant_disease_fp16.tflite"),
                              Interpreter.Options().setNumThreads(4))
val size = interpreter.getInputTensor(0).shape()[1]
val bmp = Bitmap.createScaledBitmap(centerCropSquare(photo), size, size, true)
val input = ByteBuffer.allocateDirect(4 * size * size * 3).order(ByteOrder.nativeOrder())
val px = IntArray(size * size); bmp.getPixels(px, 0, size, 0, 0, size, size)
for (p in px) { input.putFloat(((p shr 16) and 0xFF).toFloat()); input.putFloat(((p shr 8) and 0xFF).toFloat()); input.putFloat((p and 0xFF).toFloat()) }
val output = Array(1) { FloatArray(38) }
interpreter.run(input, output)
```

## iOS

* TensorFlowLiteSwift (`pod 'TensorFlowLiteSwift'`): same contract; fill a `Data` buffer with
  `Float32` RGB values 0…255 and call `interpreter.copy(_:toInputAt:)` / `invoke()`.
* or convert `models/plant_disease.onnx` with `coremltools` to Core ML (not attempted here).

## Before trusting it on a phone - checklist

1. Run the app's preprocessing on 20 images from `app/examples/` + your own photos and compare the
   top-1 class with `python edge/raspberry_pi_infer.py --image-dir <folder>` on a laptop.
2. Measure latency on the device (expect it to differ from the laptop numbers in the report).
3. Camera photos are the hard case (domain gap, see the report): keep the low-confidence warning.
