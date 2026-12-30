# Motorcycle Forward Collision Warning on the OpenMV N6

A forward collision warning (FCW) system for motorcycles that runs on a single OpenMV N6 camera board. It detects the vehicles ahead with one camera, estimates the time-to-collision (TTC), and gives a two-level warning on the board's LED when a collision is close. Detection, tracking, TTC estimation and warning all run on the board in real time, so no phone or computer is needed. The same method is used by day and at night.

This is an undergraduate research project at the Department of Electrical Engineering, National Taiwan University. See the [report (PDF)](report/A_Forward_Collision_Warning_System_for_Motorcycles_on_the_OpenMV_N6.pdf) for the full description.

![Warnings by day and at night](report/figures/examples.jpg)

*Green: the riding path. Dark green: the warning zone. Yellow box: Level 1. Red box: Level 2.*

## How it works

Camera → YOLOv8n detection → SORT tracking → TTC estimation → lead-vehicle (CIPV) selection → warning

1. **Detection:** an int8-quantized YOLOv8n with a 256×160 input recognizes cars, motorcycles, buses, trucks, bicycles and people.
2. **Tracking:** a tracker based on SORT keeps the same ID for a vehicle from frame to frame.
3. **TTC estimation:** a Kalman filter computes the TTC directly from how fast the detection box grows, without the distance or the vehicle width.
4. **Lead-vehicle selection:** the closest object in the riding path is selected (CIPV, closest in-path vehicle). The camera angle is estimated while riding.
5. **Warning:** a conservative TTC below 3 s gives Level 1 (caution), and below 2 s Level 2 (warning). The condition must hold for 0.2 s.

## Main results

| Item | Result |
|---|---|
| Speed on the board, including video recording | 6.9–8.0 frames per second |
| Detection mAP50 on the test set, before and after retraining | 0.351 → 0.528 (night: 0.279 → 0.588) |
| Approaches to a parked car in a garage | all 6 runs gave a warning and reached Level 2 |
| 125 minutes on the road, 58 of them at night | 78 warnings, 52 of them for a vehicle ahead that the rider was closing in on |

**Known limitations:** the final model gave no warning for motorcycles in the garage tests, and on the road, vehicles passed at the side or crossing ahead can also trigger a warning. The report discusses this in detail. This is a research prototype and does not replace the rider's own judgment.

## Repository layout

The documents in the subfolders are written in Traditional Chinese, except for the report.

| Folder | Content |
|---|---|
| [code/](code/README.md) | Board scripts and desktop replay scripts, organized by module (M0–M7) |
| [deploy/openmv_n6/](deploy/openmv_n6/) | Model files for the board |
| [training/](training/) | Training, quantization and evaluation of each YOLO version; the latest is [model_04](training/model_04/README.md) |
| [videos/](videos/) | Logs of the road and garage tests (the original videos are too large for git) |
| [report/](report/README.md) | Project report: PDF, LaTeX source, figure scripts and the review of the warnings |
| [docs/](docs/FCW_TTC_design.md) | Design document: system overview and module specifications |
| [images/](images/) | Early photos and labeled images |
| [slides/](slides/), [paper/](paper/) | Meeting slides and reference papers |

## Usage

**Download:** some large files are stored with Git LFS, so install [Git LFS](https://git-lfs.com/) before cloning.

**Run on the board:**

1. In OpenMV IDE, use Tools → ROM File System to add [yolo_model_256x160.bin](deploy/openmv_n6/yolo_model_256x160.bin) to the ROMFS. Do not rename the file.
2. Open [m6_warning_256.py](code/M6%20Warning/m6_warning_256.py) and save it to the board with Tools → Save open script to OpenMV Cam (as main.py).
3. Insert a microSD card and power the board on again. The script starts by itself and saves the video and logs to the card.

**Replay on a computer:** this runs the same code as the board on recorded logs and lists every warning. From the root of the repository:

```bash
pip install opencv-python imageio-ffmpeg numpy
python "code/M7 Replay/m6_warning_replay.py" videos/openmv_n6/1121_m2_tracker_256 --no-video
```

Without `--no-video` it also renders a video with the overlay, which needs the original recordings. See [code/README.md](code/README.md) for the details of each module and the unit tests.

## Links

- [OpenMV](https://openmv.io/) and the [OpenMV firmware](https://github.com/openmv/openmv/blob/master/README.md)
- [Introduction to the OpenMV N6 (ST Blog)](https://blog.st.com/openmv-n6/)
- [STM32N657L0 product page](https://www.st.com/en/microcontrollers-microprocessors/stm32n657l0.html)
