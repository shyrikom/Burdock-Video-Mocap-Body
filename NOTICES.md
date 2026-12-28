# Burdock Video Mocap · Body

The Body beta is free to install and test. Source and components retain their respective rights and terms. The repository does not grant a general open-source licence to Burdock code. Keep the notices with the software. Work on a copy of your scene and use only material you may process.

## What runs locally

BVM runs video capture and retargeting on the computer where Maya is installed. Setup downloads the runtime and selected components over HTTPS. Checking for updates contacts GitHub. The installer and updater need no GitHub sign-in. Links to support open only on request. When reporting a problem, omit private footage, names, file paths, scene files and access credentials.

## Runtime and dependencies

- [NVIDIA GEM-X](https://github.com/NVlabs/GEM-X/tree/4aef1452e5df171deff4f293c08e643eb450981e) is used for body pose. The CPU package includes source and configuration with its Apache 2.0 licence, [attributions including SAM 3D Body](https://github.com/NVlabs/GEM-X/blob/main/ATTRIBUTIONS.md) and OpenMDW notices. See `BVM_Runtime/MHA_Reference_Pose_0.15.0/engines/GEM-X`. The installer gets the pinned [Body Pose checkpoint](https://huggingface.co/nvidia/GEM-X/tree/b111f2dcf3ebcf57965fd53499cb645dfa5ba25c) from NVIDIA's published repository. Licensed by NVIDIA Corporation under the [NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/). See `Model_Licenses`, including the [DINOv3 terms](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
- [SOMA-X](https://huggingface.co/nvidia/SOMA-X) assets are used under the [Apache License 2.0](Examples/LICENSE-SOMA.txt). Internal directory names are retained for compatibility with older captures.
- The Windows runtime includes CPython, [MediaPipe](https://github.com/google-ai-edge/mediapipe) landmarks for body, hands and head orientation, [RTMLib](https://github.com/Tau-J/rtmlib), ONNX Runtime, PyTorch, NumPy, SciPy, OpenCV and other libraries. Keep the library-specific notices and licences in the Python distributions and package directories. The installer gets the RTMW 384×288 SDK model directly from [OpenMMLab](https://github.com/open-mmlab/mmpose/tree/main/projects/rtmpose). Check the applicable model terms for uses outside testing.
- NVIDIA acceleration is optional. Setup obtains Windows wheels from [PyTorch](https://download.pytorch.org/whl/cu128/torch/) and [ONNX Runtime GPU](https://pypi.org/project/onnxruntime-gpu/1.23.2/) directly. Their respective terms apply, including the applicable [NVIDIA CUDA](https://docs.nvidia.com/cuda/archive/12.8.1/eula/index.html) and [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/backend/latest/reference/eula.html) terms. The wheels are installed privately for BVM. System Python and drivers are left alone.
- The installer contains a Burdock retarget adapter, not the standalone Workbench application. Maya and its host Qt bindings are supplied by the user's Maya installation. The solver uses [Clarabel](https://github.com/oxfordcontrol/Clarabel.rs) with its licence in `BVM/research/conic_runtime`.

## Example and guides

The annotated running study uses [Track, Pexels video 8533913](https://www.pexels.com/video/8533913/) under the [Pexels licence](https://www.pexels.com/license/). The edit adds timing and contact tracks. The guides compare the footage with an editable Maya layer. The example character is adapted from NVIDIA SOMA-X with remapped skin weights, articulated hands and new materials. See the [example credits](Examples/ATTRIBUTION.md).

Бесплатная версия предназначена для тестирования. Условия сторонних компонентов сохраняются. Установка загружает файлы с GitHub и с сайтов поставщиков. Видео обрабатывается локально. Для отчётов об ошибках исключите конфиденциальные материалы и личные данные.
