# Adapting BENDR for ECG Beat Representation

## Overview & Current Status
Explores adapting BENDR (DN3 / dn3_ext), built for multi-channel EEG, to 1D ECG beat windows (512 samples, downsampled by 96 with a 143-sample receptive field and 47-sample overlap into 5 encoded steps).

- Implemented assign6_ecg_bendr.py with --adapter-mode repeat and --adapter-mode conv1x1 (Conv1d(in_channels, 20, kernel_size=1)).
- Extracted intermediate encoder/contextualizer representations ([128, 512]) separately from final classification logits ([128, 2]), evaluated a linear probe, and ran a SimpleECG1DCNN baseline.
- Executed on PACE ICE (cebra-env, Python 3.10.10, PyTorch 2.14.1) using --cpu fallback due to sm_120 CUDA kernel limits on cu126.
- Saved JSON summaries and .npz artifacts in assign6_results/.

## Known Limitations
- Used synthetic_fallback beats rather than real clinical ECG recordings (--data-path omitted).
- Ran with random_init_no_checkpoints because pretrained BENDR checkpoints were not loaded.
- Repeating a single ECG channel across 20 channels adds no independent lead/spatial information; conv1x1 learns channel weights but still starts from a single channel unless multi-lead ECG is supplied.
- Required CPU execution (--cpu) on sm_120 with cu126.

## Dependencies & Execution
- Environment: cebra-env (torch, numpy, mne, parse, moabb, pyyaml-include<2) plus DN3 on PYTHONPATH.
- Run commands:
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$(pwd):/home/hice1/rkrishnan72/scratch/DN3:${PYTHONPATH}" python assign6_ecg_bendr.py --adapter-mode repeat --cpu
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$(pwd):/home/hice1/rkrishnan72/scratch/DN3:${PYTHONPATH}" python assign6_ecg_bendr.py --adapter-mode conv1x1 --cpu

## Future Work & Handoff
- Load real ECG beat datasets (such as MIT-BIH) via --data-path.
- Load pretrained BENDR encoder and contextualizer checkpoints to compare pretrained vs. random initialization.
- Evaluate multi-lead ECG inputs, fine-tuning, and additional baselines.
