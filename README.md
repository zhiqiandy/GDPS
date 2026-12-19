## Getting started

#### 1. Prepare the Environment

- python 3.8
- PyTorch 2.3
- CUDA 12.1

Lower version of PyTorch with proper CUDA should work but not be fully tested.

```
# in GDPS folder

conda create -n GDPS python=3.8
conda activate GDPS

pip install -r requirements.txt

# (optional) install PyTorch with proper CUDA
conda install pytorch==2.3.0 torchvision==0.18.0 torchaudio==2.3.0 pytorch-cuda=12.1 -c pytorch -c nvidia
```

We use [bkse](https://github.com/VinAIResearch/blur-kernel-space-exploring) for nonlinear blurring and [motionblur](https://github.com/LeviBorodenko/motionblur) for motion blur. **No further action required then**.



#### 2. Prepare the pretrained checkpoint

Download the public available FFHQ checkpoint (ffhq_10m.pt) [here](https://drive.google.com/drive/folders/1jElnRoFv7b31fG0v6pTSQkelbSX3xGZh).

```
# in GDPS folder

mkdir checkpoint
mv {DOWNLOAD_DIR}/ffqh_10m.pt checkpoint/ffhq256.pt
```



**(Optional)** For nonlinear deblur task, we need the pretrained model from [bkse](https://github.com/VinAIResearch/blur-kernel-space-exploring) at [here](https://drive.google.com/file/d/1vRoDpIsrTRYZKsOMPNbPcMtFDpCT6Foy/view?usp=drive_link):

```
# in GDPS folder

mv {DOWNLOAD_DIR}/GOPRO_wVAE.pth forward_operator/bkse/experiments/pretrained
```



#### 3.  (Optional) Prepare the dataset (or use provided examples)

You can add any FFHQ256 images you like to `dataset/demo` folder



#### 4. Sample

Make a folder to save results:

```
mkdir results
```

##### Sampling settings

[Appendix C of the GDPS paper](https://arxiv.org/html/2412.00664v2) specifies the number of annealing steps `N`, the number of reverse steps per annealing step `n`, and the guidance step size `γ`. Selecting a task sets these values automatically. All standard tasks use measurement noise with standard deviation 0.05.

| Task | Measurement | N | n | γ (FFHQ) |
| --- | --- | ---: | ---: | ---: |
| `down_sampling` | Bicubic, 256 × 256 to 64 × 64 | 200 | 5 | 2 |
| `inpainting` | Centered 128 × 128 mask | 200 | 5 | 3 |
| `inpainting_rand` | 70% of pixels masked | 200 | 5 | 5 |
| `gaussian_blur` | 61 × 61 kernel, standard deviation 3.0 | 200 | 5 | 10 |
| `motion_blur` | 61 × 61 kernel, intensity 0.5 | 200 | 5 | 8 |
| `phase_retrieval` | Oversampling parameter 2.0 | 400 | 10 | 7 |
| `nonlinear_blur` | BKSE defaults | 400 | 10 | 1 |
| `hdr` | Dynamic range scaled by 2 | 200 | 5 | 2 |

For the challenging tasks in Section 4.3, choose `down_sampling_x16`, `inpainting_192` or `inpainting_rand_90`. These presets inherit the corresponding standard task's guidance step size. For phase retrieval, set `task.operator.oversample` to `1.5`, `1.0`, `0.5` or `0.0`.

##### Phase Retrieval

This example uses the five bundled images and the paper's 400 × 10 sampling schedule.

```
python posterior_sample.py \
+data=demo \
+model=ffhq256ddpm \
+task=phase_retrieval \
+sampler=edm_daps \
save_dir=results \
num_runs=1 \
batch_size=5 \
data.start_id=0 data.end_id=5 \
name=phase_retrieval_demo \
gpu=0
```

##### Other Tasks

Replace `{TASK_NAME}` with a task from the table or a challenging preset. Results are saved under `results/{SUB_FOLDER_NAME}`.

```
python posterior_sample.py \
+data=demo \
+model=ffhq256ddpm \
+task={TASK_NAME} \
+sampler=edm_daps \
save_dir=results \
num_runs=1 \
batch_size=5 \
data.start_id=0 data.end_id=5 \
name={SUB_FOLDER_NAME} \
gpu=0
```

Use `sampler.annealing_scheduler_config.num_steps` and `sampler.diffusion_scheduler_config.num_steps` only to override the task defaults, for example in the ablations in Table 13.

