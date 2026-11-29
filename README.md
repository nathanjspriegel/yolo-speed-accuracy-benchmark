# YOLO11 Speed vs. Accuracy Benchmark

Benchmarking all five YOLO11 object detection models (nano, small, medium, large, extra-large) on inference speed and accuracy, then testing them on a real-world crowd photo at two input resolutions (640, 1280) to see how model size and image resolution affect what gets detected.

**Tools:** Python, Ultralytics YOLO11, pandas, Matplotlib, Google Colab (T4 GPU)

## 1. Benchmark on COCO128

Each model was evaluated with `model.val()` on the COCO128 dataset.

| Model | mAP50-95 | mAP50 | Inference (ms/image) |
|---|---|---|---|
| yolo11n | 0.506 | 0.674 | 4.3 |
| yolo11s | 0.577 | 0.755 | 7.8 |
| yolo11m | 0.625 | 0.800 | 21.2 |
| yolo11l | 0.635 | 0.803 | 26.7 |
| yolo11x | 0.696 | 0.857 | 54.5 |

![Speed vs accuracy](images/speed_vs_accuracy.png)

**Findings**
- **nano to small is the best upgrade:** about 7.1 points of mAP50-95 more for only 3.5 ms longer per image.
- **Large adds little over medium:** only 1.0 point more mAP50-95 for 5.5 ms longer per image.
- **x-large is the most accurate but ~13x slower than nano:** it gains 19 points of mAP50-95 over nano but takes 54.5 ms per image vs. 4.3 ms.

## 2. Real-World Test: Marathon Crowd Photo

On a simple sample image (a bus and 4 people on a sidewalk), all five models detected exactly the same objects, so easy images don't show a difference. I then tested a photo I took at a marathon, which has a crowd of runners at different distances.

Times below are for a single image, so they're higher than the COCO128 batch averages above.

**Input resolution 640 (default)**

| Model | People detected | Other detections | Inference (ms) |
|---|---|---|---|
| nano | 11 | — | 10.0 |
| small | 14 | 1 clock | 14.0 |
| medium | 14 | 1 clock | 29.1 |
| large | 15 | 1 clock | 37.2 |
| x-large | 15 | 1 clock | 66.2 |

**Input resolution 1280**

| Model | People detected | Other detections | Inference (ms) |
|---|---|---|---|
| nano | 22 | 2 clocks | 17.6 |
| small | 27 | 1 clock | 36.7 |
| medium | 25 | 2 clocks | 80.4 |
| large | 27 | 2 backpacks | 100.5 |
| x-large | 30 | — | 180.5 |

| | nano | x-large |
|---|---|---|
| **640** | ![](images/marathon_640_yolo11n.jpg) | ![](images/marathon_640_yolo11x.jpg) |
| **1280** | ![](images/marathon_1280_yolo11n.jpg) | ![](images/marathon_1280_yolo11x.jpg) |

**Findings**
- **Resolution mattered more than model size for distant people.** Doubling the input size roughly doubled detections for every model. **Nano at 1280 found more people (22) than extra-large at 640 (15) while running ~3.8x faster.**
- **Small at 1280 was the best balance:** 27 people in 36.7 ms, matching large while running almost 3x faster.
- **Bigger isn't always better on a single image:** medium found fewer people than small at 1280.
- **False positives:** several models labeled the globe sculptures on top of the bridge towers as a "clock", x-large at 640 with 80% confidence. Large and x-large at 1280 avoided this mistake, suggesting that more image detail helps larger models tell the sculptures apart from clocks. It also shows that a high confidence score doesn't guarantee a correct label.
- **Real-time limits:** x-large at 1280 took ~180 ms per image (~5 FPS), too slow for real-time video, which is why smaller models are often used on products such as drones.

## Limitations
- COCO128 is a subset of COCO train2017, which these models were trained on, so absolute mAP is inflated. However, the relative comparison between model sizes is still meaningful.
- The real-world test uses a single image, and detection counts are not verified against hand-labeled ground truth so some detections may be false positives.
- Times are from a single run on a free, shared Colab T4 GPU and varied by up to ~15% between runs. Detection counts were identical across repeated runs.

## How to Run
1. Open `yolo_benchmark.ipynb` in Google Colab.
2. Set **Runtime > Change runtime type > T4 GPU**.
3. Run all cells. Models and the COCO128 dataset download automatically.
4. For the real-world test, upload your own image to Colab (folder icon on the left) and change `"marathon.jpg"` in the notebook to your filename.
