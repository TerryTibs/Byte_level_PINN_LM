Byte_Level_PINN_LM
shared regime-switching multi-scale controller + active closed-loop physics head on raw bytes

Byte_Level_PINN_LM25_wave_to_pinn

.\Byte_Level_PINN_LM25_wave_to_pinn.py --data data_10domain_2g.txt --cpu-data --norm-wave-tap --modern-blocks --multiscale-stem --controller-bottleneck --delta-feedback --free-dynamics-bounds --ortho-ops --coeff-sparsity 0.002 --d-model 672 --layers 12 --n-scales 4 --attn-every 3 --attn-heads 8 --batch-size 8 --seq-len 1024 --lr 5e-4 --weight-decay 0.05 --dropout 0.10 --grad-clip 1.0 --pinn-modes 8 --n-operators 8 --pinn-weight 0.05 --thermo-weight 0.01 --quantum-weight 0.02 --log-gamma-scale 4.0 --adaptive-every 1 --steps 230405 --eval-windows 128 --log-every 1000 --prompt "<|DOMAIN:PHYSICS|>\nAbstract: In this paper, we propose " --gen-bytes 640 --save-path model_63m_lm25_d672_1ep.pt --log-file model_63m_lm25_d672_1ep.txt

Byte_Level_PINN_LM24_wave_to_pinn_revised

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM24_wave_to_pinn_revised.py --data data_10domain_2g.txt --cpu-data --norm-wave-tap --d-model 640 --layers 12 --n-scales 4 --attn-every 3 --attn-heads 8 --batch-size 8 --seq-len 1024 --lr 5e-4 --weight-decay 0.05 --dropout 0.10 --grad-clip 1.0 --pinn-modes 8 --n-operators 8 --pinn-weight 0.05 --thermo-weight 0.01 --quantum-weight 0.02 --log-gamma-scale 4.0 --adaptive-every 1 --steps 230405 --log-every 1000 --prompt "<|DOMAIN:PHYSICS|>\nAbstract: In this paper, we propose " --gen-bytes 640 --save-path model_63m_lm24_norm_1ep.pt --log-file model_63m_lm24_norm_1ep.txt

=== Run started 2026-12-28 16:36:13 | log_file=model_63m_lm24_norm_1ep.txt | argv=--data data_10domain_2g.txt --cpu-data --norm-wave-tap --d-model 640 --layers 12 --n-scales 4 --attn-every 3 --attn-heads 8 --batch-size 8 --seq-len 1024 --lr 5e-4 --weight-decay 0.05 --dropout 0.10 --grad-clip 1.0 --pinn-modes 8 --n-operators 8 --pinn-weight 0.05 --thermo-weight 0.01 --quantum-weight 0.02 --log-gamma-scale 4.0 --adaptive-every 1 --steps 230405 --log-every 1000 --prompt <|DOMAIN:PHYSICS|>\nAbstract: In this paper, we propose  --gen-bytes 640 --save-path model_63m_lm24_norm_1ep.pt --log-file model_63m_lm24_norm_1ep.txt ===
=== Running Full Self-Test Suite ===
PASS: 56 conv/FFT/associative-scan checks on cuda | max_abs_diff=5.75e-05
PASS: PINN Duffing system ID on cuda | zeta 0.2500 (true 0.25) | omega0 2.0000 (true 2.0) | c_u3 +0.3000 (true +0.30, max_other=0.0000) | pde 1.197e+00 -> 2.995e-10
PASS: 16 causality checks on cuda | max_prefix_diff=0.00e+00
PASS: 12 recurrent & batch-independence checks (T=320) on cuda | max_abs_diff=3.10e-06
PASS: training safety/data edge tests (independent split, short-corpus rejection, finite-gradient guard, resume LR boundary, Nyquist wrapping, coupled wave-to-PINN forward/backward)
=== All Self-Tests Passed ===

HW: NVIDIA GeForce RTX 5060 Ti (15.9 GB) | torch 2.15.0+cu132 | cuda 13.2 | scan_backend: triton_compiled | raw_ws: True | lr: 5.00e-04 | wd: 0.05 | warmup: 6000 | planned: 1.00 ep
Device: cuda | amp: bf16 | data: data_10domain_2g.txt (cpu) | scales: 4 | conv_mode: auto | adaptive: True (every=1, lg_scale=4.0) | short_conv: True | feedback: True (modes=8) | attn_every: 3 (h=8) | dropout: 0.1 | seq_len: 1024 | batch: 8 | Corpus bytes: 2097200770 (train 1887480684, val 209720076) | Params: 63,284,040 (decay 63,153,152, no_decay 130,888)
step    1/230405 (ep 0.00) | lr 8.33e-08 | loss 5.8846 | ce 5.8659 (tr 8.463) | gnorm 17.71 (max 17.71, clip 100%) | val 8.514* (gap +0.051, best 8.514@1) | 921 tok/s | vram 10.20/10.31G | 0d 00h 00m 09s (eta 23d 17h 09m 47s)
  phys: pde 0.30691 aux 0.0003 th 0.00000 q 0.01708 osc 0.0607 (0.32% ce) | ode/pers 2.32x | z [0.21..0.61] w0 [0.30..2.40] | K 0.0125 |G| 0.0417 blkK 0.0249 blk|G| 0.0620 fw/fb 0.67x | u_std [0.26..0.34] sat 0 corr 0.080/0.151 | sat z=0 c=0 ema0=0 | c [ 0.  0. -0.  0.  0. -0. -0.  0.]
step 1000/230405 (ep 0.00) | lr 8.33e-05 | loss 1.7618 | ce 2.4145 (tr 3.483) | gnorm 0.91 (max 20.46, clip 50%) | val 2.534* (gap -0.950, best 2.534@1000) | 18,221 tok/s | vram 11.40/11.55G | 0d 00h 07m 38s (eta 1d 05h 11m 17s)
  phys: pde 0.03293 aux 0.0190 th 0.00000 q 0.00997 osc 0.0545 (0.23% ce) | ode/pers 1.20x | z [0.22..0.62] w0 [0.30..2.38] | K 0.0129 |G| 0.0420 blkK 0.0250 blk|G| 0.0646 fw/fb 0.26x | u_std [0.11..0.31] sat 0 corr 0.042/0.100 | sat z=0 c=0 ema0=0 | c [-0.025  0.04   0.039  0.038  0.048  0.024  0.037  0.043]
step 2000/230405 (ep 0.01) | lr 1.67e-04 | loss 1.3237 | ce 1.5951 (tr 2.301) | gnorm 0.62 (max 1.98, clip 6%) | val 2.079* (gap -0.222, best 2.079@2000) | 18,356 tok/s | vram 11.40/11.55G | 0d 00h 15m 04s (eta 1d 04h 41m 17s)
  phys: pde 0.03741 aux 0.0134 th 0.00000 q 0.01176 osc 0.0481 (0.32% ce) | ode/pers 0.76x | z [0.23..0.62] w0 [0.31..2.37] | K 0.0144 |G| 0.0411 blkK 0.0249 blk|G| 0.0679 fw/fb 0.30x | u_std [0.12..0.34] sat 0 corr 0.036/0.095 | sat z=0 c=0 ema0=0 | c [-0.004  0.124  0.146  0.122  0.138 -0.001  0.055  0.131]
step 3000/230405 (ep 0.01) | lr 2.50e-04 | loss 1.3241 | ce 1.3095 (tr 1.889) | gnorm 0.54 (max 3.67, clip 1%) | val 1.817* (gap -0.072, best 1.817@3000) | 18,157 tok/s | vram 11.40/11.55G | 0d 00h 22m 36s (eta 1d 04h 32m 30s)
  phys: pde 0.04348 aux 0.0026 th 0.00000 q 0.01073 osc 0.0450 (0.36% ce) | ode/pers 0.77x | z [0.26..0.59] w0 [0.32..2.35] | K 0.0161 |G| 0.0485 blkK 0.0248 blk|G| 0.0702 fw/fb 0.30x | u_std [0.21..0.39] sat 0 corr 0.031/0.116 | sat z=0 c=0 ema0=0 | c [ 0.038  0.226  0.278  0.23   0.173 -0.036  0.06   0.202]
step 4000/230405 (ep 0.02) | lr 3.33e-04 | loss 1.1227 | ce 1.1824 (tr 1.706) | gnorm 0.50 (max 1.04, clip 0%) | val 1.727* (gap +0.021, best 1.727@4000) | 18,361 tok/s | vram 11.40/11.55G | 0d 00h 30m 02s (eta 1d 04h 19m 37s)
  phys: pde 0.04079 aux 0.0037 th 0.00000 q 0.01266 osc 0.0443 (0.40% ce) | ode/pers 0.80x | z [0.30..0.59] w0 [0.33..2.35] | K 0.0189 |G| 0.0563 blkK 0.0248 blk|G| 0.0736 fw/fb 0.38x | u_std [0.17..0.41] sat 0 corr 0.049/0.156 | sat z=0 c=0 ema0=0 | c [ 0.08   0.349  0.374  0.364  0.162 -0.07   0.077  0.271]
step 5000/230405 (ep 0.02) | lr 4.17e-04 | loss 1.1056 | ce 1.1227 (tr 1.620) | gnorm 0.39 (max 1.02, clip 0%) | val 1.648* (gap +0.029, best 1.648@5000) | 18,203 tok/s | vram 11.40/11.55G | 0d 00h 37m 32s (eta 1d 04h 11m 49s)
  phys: pde 0.04256 aux 0.0033 th 0.00000 q 0.01155 osc 0.0447 (0.42% ce) | ode/pers 0.83x | z [0.35..0.61] w0 [0.34..2.29] | K 0.0235 |G| 0.0559 blkK 0.0252 blk|G| 0.0792 fw/fb 0.27x | u_std [0.21..0.53] sat 0 corr 0.036/0.090 | sat z=0 c=0 ema0=0 | c [ 0.107  0.487  0.355  0.514  0.126 -0.088  0.051  0.35 ]
step 6000/230405 (ep 0.03) | lr 5.00e-04 | loss 1.0308 | ce 1.0858 (tr 1.566) | gnorm 0.39 (max 1.60, clip 0%) | val 1.607* (gap +0.040, best 1.607@6000) | 18,257 tok/s | vram 11.40/11.55G | 0d 00h 45m 00s (eta 1d 04h 03m 17s)
  phys: pde 0.03512 aux 0.0065 th 0.00000 q 0.01079 osc 0.0454 (0.42% ce) | ode/pers 0.79x | z [0.43..0.63] w0 [0.36..2.13] | K 0.0297 |G| 0.0513 blkK 0.0261 blk|G| 0.0853 fw/fb 0.44x | u_std [0.09..0.53] sat 0 corr 0.040/0.117 | sat z=0 c=0 ema0=0 | c [ 0.084  0.586  0.396  0.638  0.097 -0.054  0.051  0.457]
step 7000/230405 (ep 0.03) | lr 5.00e-04 | loss 1.0775 | ce 1.0553 (tr 1.523) | gnorm 0.60 (max 1.04, clip 0%) | val 1.578* (gap +0.056, best 1.578@7000) | 18,240 tok/s | vram 11.40/11.55G | 0d 00h 52m 30s (eta 1d 03h 55m 17s)
  phys: pde 0.04938 aux 0.0011 th 0.00000 q 0.01672 osc 0.0457 (0.49% ce) | ode/pers 0.88x | z [0.51..0.65] w0 [0.37..1.99] | K 0.0366 |G| 0.0427 blkK 0.0268 blk|G| 0.0926 fw/fb 0.37x | u_std [0.25..0.89] sat 1 corr 0.064/0.251 | sat z=0 c=0 ema0=0 | c [-0.057  0.645  0.422  0.727  0.059  0.085  0.109  0.559]
step 8000/230405 (ep 0.03) | lr 5.00e-04 | loss 0.9475 | ce 1.0268 (tr 1.481) | gnorm 0.28 (max 0.89, clip 0%) | val 1.534* (gap +0.053, best 1.534@8000) | 18,217 tok/s | vram 11.40/11.55G | 0d 00h 59m 59s (eta 1d 03h 47m 40s)
  phys: pde 0.04045 aux 0.0007 th 0.00000 q 0.01153 osc 0.0462 (0.45% ce) | ode/pers 0.82x | z [0.56..0.71] w0 [0.37..1.94] | K 0.0443 |G| 0.0349 blkK 0.0272 blk|G| 0.0961 fw/fb 0.41x | u_std [0.25..0.79] sat 0 corr 0.041/0.159 | sat z=0 c=0 ema0=0 | c [-0.23   0.669  0.351  0.783  0.035  0.244  0.117  0.644]
step 9000/230405 (ep 0.04) | lr 5.00e-04 | loss 0.9315 | ce 1.0074 (tr 1.453) | gnorm 0.31 (max 0.51, clip 0%) | val 1.504* (gap +0.051, best 1.504@9000) | 18,238 tok/s | vram 11.40/11.55G | 0d 01h 07m 28s (eta 1d 03h 39m 53s)
  phys: pde 0.04463 aux 0.0018 th 0.00000 q 0.01242 osc 0.0472 (0.49% ce) | ode/pers 0.90x | z [0.59..0.76] w0 [0.38..1.91] | K 0.0525 |G| 0.0392 blkK 0.0276 blk|G| 0.0889 fw/fb 0.53x | u_std [0.23..0.56] sat 0 corr 0.047/0.150 | sat z=0 c=0 ema0=0 | c [-0.377  0.684  0.422  0.827  0.015  0.377  0.167  0.712]
step 10000/230405 (ep 0.04) | lr 5.00e-04 | loss 0.9284 | ce 0.9859 (tr 1.422) | gnorm 0.29 (max 0.72, clip 0%) | val 1.486* (gap +0.064, best 1.486@10000) | 18,318 tok/s | vram 11.40/11.55G | 0d 01h 14m 56s (eta 1d 03h 31m 25s)
  phys: pde 0.03598 aux 0.0082 th 0.00000 q 0.01491 osc 0.0473 (0.49% ce) | ode/pers 0.85x | z [0.63..0.80] w0 [0.38..1.90] | K 0.0614 |G| 0.0503 blkK 0.0283 blk|G| 0.0894 fw/fb 0.48x | u_std [0.12..0.85] sat 1 corr 0.043/0.400 | sat z=0 c=0 ema0=0 | c [-0.509  0.689  0.39   0.859 -0.01   0.497  0.208  0.766]
step 11000/230405 (ep 0.05) | lr 4.99e-04 | loss 1.0375 | ce 0.9758 (tr 1.408) | gnorm 0.27 (max 1.94, clip 0%) | val 1.465* (gap +0.057, best 1.465@11000) | 18,290 tok/s | vram 11.40/11.55G | 0d 01h 22m 23s (eta 1d 03h 23m 23s)
  phys: pde 0.03976 aux 0.0063 th 0.00000 q 0.01701 osc 0.0478 (0.52% ce) | ode/pers 0.79x | z [0.66..0.83] w0 [0.38..1.89] | K 0.0706 |G| 0.0577 blkK 0.0288 blk|G| 0.0835 fw/fb 0.50x | u_std [0.15..0.90] sat 1 corr 0.061/0.282 | sat z=0 c=0 ema0=0 | c [-0.6    0.691  0.396  0.885 -0.024  0.577  0.252  0.809]
step 12000/230405 (ep 0.05) | lr 4.99e-04 | loss 1.0218 | ce 0.9623 (tr 1.388) | gnorm 0.28 (max 0.48, clip 0%) | val 1.452* (gap +0.064, best 1.452@12000) | 18,275 tok/s | vram 11.40/11.55G | 0d 01h 29m 52s (eta 1d 03h 15m 32s)
  phys: pde 0.03528 aux 0.0022 th 0.00000 q 0.01191 osc 0.0478 (0.47% ce) | ode/pers 0.82x | z [0.68..0.85] w0 [0.38..1.88] | K 0.0793 |G| 0.0675 blkK 0.0290 blk|G| 0.0841 fw/fb 0.53x | u_std [0.21..0.87] sat 1 corr 0.044/0.225 | sat z=0 c=0 ema0=0 | c [-0.679  0.688  0.404  0.903 -0.036  0.646  0.288  0.844]
step 13000/230405 (ep 0.06) | lr 4.99e-04 | loss 1.0974 | ce 0.9507 (tr 1.372) | gnorm 0.25 (max 0.49, clip 0%) | val 1.438* (gap +0.067, best 1.438@13000) | 18,263 tok/s | vram 11.40/11.55G | 0d 01h 37m 20s (eta 1d 03h 07m 50s)
  phys: pde 0.02856 aux 0.0071 th 0.00000 q 0.00885 osc 0.0474 (0.46% ce) | ode/pers 0.77x | z [0.69..0.87] w0 [0.38..1.88] | K 0.0876 |G| 0.0731 blkK 0.0291 blk|G| 0.0875 fw/fb 0.49x | u_std [0.16..0.86] sat 1 corr 0.027/0.114 | sat z=0 c=0 ema0=0 | c [-0.737  0.691  0.377  0.919 -0.05   0.694  0.323  0.873]
step 14000/230405 (ep 0.06) | lr 4.98e-04 | loss 0.9461 | ce 0.9500 (tr 1.371) | gnorm 0.25 (max 0.47, clip 0%) | val 1.423* (gap +0.052, best 1.423@14000) | 18,204 tok/s | vram 11.40/11.55G | 0d 01h 44m 50s (eta 1d 03h 00m 33s)
  phys: pde 0.03556 aux 0.0020 th 0.00000 q 0.01442 osc 0.0470 (0.48% ce) | ode/pers 0.78x | z [0.70..0.89] w0 [0.38..1.88] | K 0.0945 |G| 0.0761 blkK 0.0293 blk|G| 0.0837 fw/fb 0.54x | u_std [0.23..0.85] sat 1 corr 0.053/0.239 | sat z=0 c=0 ema0=0 | c [-0.783  0.689  0.314  0.93  -0.066  0.729  0.359  0.894]
step 15000/230405 (ep 0.07) | lr 4.98e-04 | loss 0.9432 | ce 0.9327 (tr 1.346) | gnorm 0.26 (max 0.49, clip 0%) | val 1.410* (gap +0.065, best 1.410@15000) | 18,284 tok/s | vram 11.40/11.55G | 0d 01h 52m 18s (eta 1d 02h 52m 45s)
  phys: pde 0.03482 aux 0.0006 th 0.00000 q 0.01220 osc 0.0465 (0.47% ce) | ode/pers 0.78x | z [0.70..0.89] w0 [0.38..1.87] | K 0.1004 |G| 0.0799 blkK 0.0295 blk|G| 0.0845 fw/fb 0.58x | u_std [0.26..0.71] sat 0 corr 0.052/0.250 | sat z=0 c=0 ema0=0 | c [-0.822  0.708  0.259  0.941 -0.076  0.756  0.383  0.912]
step 16000/230405 (ep 0.07) | lr 4.98e-04 | loss 0.8999 | ce 0.9272 (tr 1.338) | gnorm 0.25 (max 0.94, clip 0%) | val 1.409* (gap +0.071, best 1.409@16000) | 18,299 tok/s | vram 11.40/11.55G | 0d 01h 59m 46s (eta 1d 02h 44m 55s)
  phys: pde 0.03518 aux 0.0044 th 0.00000 q 0.00985 osc 0.0460 (0.48% ce) | ode/pers 0.77x | z [0.71..0.90] w0 [0.38..1.87] | K 0.1052 |G| 0.0828 blkK 0.0298 blk|G| 0.0858 fw/fb 0.49x | u_std [0.18..0.90] sat 1 corr 0.031/0.153 | sat z=0 c=0 ema0=1 | c [-0.851  0.733  0.241  0.949 -0.08   0.772  0.408  0.928]
step 17000/230405 (ep 0.07) | lr 4.97e-04 | loss 0.7807 | ce 0.9163 (tr 1.322) | gnorm 0.22 (max 0.74, clip 0%) | val 1.394* (gap +0.072, best 1.394@17000) | 18,195 tok/s | vram 11.40/11.55G | 0d 02h 07m 16s (eta 1d 02h 37m 40s)
  phys: pde 0.02977 aux 0.0046 th 0.00000 q 0.01120 osc 0.0456 (0.46% ce) | ode/pers 0.76x | z [0.72..0.91] w0 [0.38..1.87] | K 0.1090 |G| 0.0852 blkK 0.0298 blk|G| 0.0799 fw/fb 0.47x | u_std [0.18..0.89] sat 1 corr 0.041/0.282 | sat z=0 c=1 ema0=3 | c [-0.877  0.748  0.221  0.954 -0.095  0.785  0.431  0.938]
step 18000/230405 (ep 0.08) | lr 4.96e-04 | loss 0.9815 | ce 0.9138 (tr 1.318) | gnorm 0.23 (max 0.48, clip 0%) | val 1.382* (gap +0.063, best 1.382@18000) | 18,301 tok/s | vram 11.40/11.55G | 0d 02h 14m 44s (eta 1d 02h 29m 52s)
  phys: pde 0.03471 aux 0.0060 th 0.00000 q 0.01397 osc 0.0452 (0.50% ce) | ode/pers 0.77x | z [0.72..0.92] w0 [0.38..1.87] | K 0.1121 |G| 0.0882 blkK 0.0301 blk|G| 0.0803 fw/fb 0.52x | u_std [0.13..0.89] sat 1 corr 0.062/0.283 | sat z=0 c=1 ema0=5 | c [-0.897  0.769  0.2    0.958 -0.094  0.789  0.456  0.949]
step 19000/230405 (ep 0.08) | lr 4.96e-04 | loss 0.7602 | ce 0.9070 (tr 1.309) | gnorm 0.23 (max 0.68, clip 0%) | val 1.382 (gap +0.074, best 1.382@18000) | 18,213 tok/s | vram 11.40/11.55G | 0d 02h 22m 14s (eta 1d 02h 22m 31s)
  phys: pde 0.03749 aux 0.0027 th 0.00000 q 0.01019 osc 0.0450 (0.49% ce) | ode/pers 0.81x | z [0.73..0.93] w0 [0.38..1.87] | K 0.1148 |G| 0.0899 blkK 0.0302 blk|G| 0.0793 fw/fb 0.56x | u_std [0.25..0.97] sat 1 corr 0.047/0.141 | sat z=0 c=2 ema0=10 | c [-0.914  0.787  0.186  0.961 -0.097  0.793  0.477  0.957]
step 20000/230405 (ep 0.09) | lr 4.95e-04 | loss 0.9453 | ce 0.9040 (tr 1.304) | gnorm 0.23 (max 1.85, clip 0%) | val 1.376* (gap +0.072, best 1.376@20000) | 18,313 tok/s | vram 11.40/11.55G | 0d 02h 29m 41s (eta 1d 02h 14m 43s)
  phys: pde 0.03055 aux 0.0048 th 0.00000 q 0.00962 osc 0.0446 (0.46% ce) | ode/pers 0.79x | z [0.73..0.93] w0 [0.39..1.87] | K 0.1168 |G| 0.0921 blkK 0.0302 blk|G| 0.0799 fw/fb 0.55x | u_std [0.19..0.94] sat 1 corr 0.038/0.150 | sat z=0 c=2 ema0=15 | c [-0.924  0.799  0.168  0.962 -0.103  0.784  0.498  0.963]
step 21000/230405 (ep 0.09) | lr 4.95e-04 | loss 0.8274 | ce 0.9029 (tr 1.303) | gnorm 0.21 (max 0.83, clip 0%) | val 1.367* (gap +0.064, best 1.367@21000) | 18,341 tok/s | vram 11.40/11.55G | 0d 02h 37m 08s (eta 1d 02h 06m 50s)
  phys: pde 0.03268 aux 0.0035 th 0.00000 q 0.00910 osc 0.0443 (0.47% ce) | ode/pers 0.77x | z [0.74..0.94] w0 [0.39..1.87] | K 0.1184 |G| 0.0924 blkK 0.0303 blk|G| 0.0802 fw/fb 0.50x | u_std [0.17..0.89] sat 1 corr 0.037/0.173 | sat z=0 c=2 ema0=11 | c [-0.933  0.816  0.146  0.964 -0.109  0.776  0.52   0.968]
step 22000/230405 (ep 0.10) | lr 4.94e-04 | loss 0.8247 | ce 0.8985 (tr 1.296) | gnorm 0.23 (max 0.33, clip 0%) | val 1.361* (gap +0.065, best 1.361@22000) | 18,299 tok/s | vram 11.40/11.55G | 0d 02h 44m 35s (eta 1d 01h 59m 09s)
  phys: pde 0.03371 aux 0.0020 th 0.00000 q 0.01201 osc 0.0440 (0.47% ce) | ode/pers 0.79x | z [0.75..0.94] w0 [0.39..1.87] | K 0.1196 |G| 0.0932 blkK 0.0302 blk|G| 0.0825 fw/fb 0.53x | u_std [0.24..0.91] sat 1 corr 0.057/0.182 | sat z=0 c=2 ema0=15 | c [-0.941  0.827  0.149  0.965 -0.112  0.773  0.541  0.972]
step 23000/230405 (ep 0.10) | lr 4.93e-04 | loss 0.8963 | ce 0.8859 (tr 1.278) | gnorm 0.21 (max 0.46, clip 0%) | val 1.358* (gap +0.080, best 1.358@23000) | 18,283 tok/s | vram 11.40/11.55G | 0d 02h 52m 03s (eta 1d 01h 51m 33s)
  phys: pde 0.03238 aux 0.0038 th 0.00000 q 0.00988 osc 0.0438 (0.47% ce) | ode/pers 0.79x | z [0.76..0.94] w0 [0.39..1.87] | K 0.1206 |G| 0.0925 blkK 0.0301 blk|G| 0.0776 fw/fb 0.55x | u_std [0.20..0.92] sat 1 corr 0.045/0.171 | sat z=1 c=2 ema0=17 | c [-0.947  0.845  0.15   0.967 -0.11   0.767  0.561  0.976]
step 24000/230405 (ep 0.10) | lr 4.92e-04 | loss 0.9513 | ce 0.8865 (tr 1.279) | gnorm 0.22 (max 0.98, clip 0%) | val 1.345* (gap +0.066, best 1.345@24000) | 18,290 tok/s | vram 11.40/11.55G | 0d 02h 59m 31s (eta 1d 01h 43m 56s)
  phys: pde 0.03621 aux 0.0027 th 0.00000 q 0.00853 osc 0.0437 (0.48% ce) | ode/pers 0.75x | z [0.76..0.94] w0 [0.39..1.87] | K 0.1214 |G| 0.0925 blkK 0.0298 blk|G| 0.0774 fw/fb 0.52x | u_std [0.20..0.89] sat 1 corr 0.036/0.138 | sat z=1 c=3 ema0=13 | c [-0.951  0.859  0.157  0.968 -0.111  0.765  0.575  0.979]
step 25000/230405 (ep 0.11) | lr 4.91e-04 | loss 0.9016 | ce 0.8839 (tr 1.275) | gnorm 0.19 (max 0.29, clip 0%) | val 1.342* (gap +0.067, best 1.342@25000) | 18,156 tok/s | vram 11.40/11.55G | 0d 03h 07m 03s (eta 1d 01h 36m 46s)
  phys: pde 0.03007 aux 0.0011 th 0.00000 q 0.00761 osc 0.0436 (0.44% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1220 |G| 0.0931 blkK 0.0300 blk|G| 0.0787 fw/fb 0.59x | u_std [0.23..0.81] sat 1 corr 0.034/0.076 | sat z=1 c=3 ema0=20 | c [-0.955  0.867  0.141  0.968 -0.114  0.764  0.59   0.981]
step 26000/230405 (ep 0.11) | lr 4.90e-04 | loss 0.8906 | ce 0.8814 (tr 1.272) | gnorm 0.19 (max 0.33, clip 0%) | val 1.337* (gap +0.065, best 1.337@26000) | 18,223 tok/s | vram 11.40/11.55G | 0d 03h 14m 32s (eta 1d 01h 29m 23s)
  phys: pde 0.02955 aux 0.0052 th 0.00000 q 0.00992 osc 0.0435 (0.47% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1225 |G| 0.0930 blkK 0.0299 blk|G| 0.0788 fw/fb 0.55x | u_std [0.16..0.96] sat 1 corr 0.044/0.158 | sat z=2 c=3 ema0=16 | c [-0.959  0.872  0.159  0.968 -0.114  0.768  0.604  0.983]
step 27000/230405 (ep 0.12) | lr 4.89e-04 | loss 0.9336 | ce 0.8789 (tr 1.268) | gnorm 0.21 (max 0.32, clip 0%) | val 1.332* (gap +0.064, best 1.332@27000) | 18,285 tok/s | vram 11.40/11.55G | 0d 03h 22m 00s (eta 1d 01h 21m 47s)
  phys: pde 0.02766 aux 0.0036 th 0.00000 q 0.00775 osc 0.0433 (0.44% ce) | ode/pers 0.76x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1229 |G| 0.0930 blkK 0.0297 blk|G| 0.0795 fw/fb 0.55x | u_std [0.22..0.95] sat 1 corr 0.026/0.177 | sat z=2 c=3 ema0=15 | c [-0.961  0.876  0.164  0.968 -0.12   0.768  0.618  0.984]
step 28000/230405 (ep 0.12) | lr 4.88e-04 | loss 0.8718 | ce 0.8729 (tr 1.259) | gnorm 0.21 (max 0.39, clip 0%) | val 1.328* (gap +0.069, best 1.328@28000) | 18,225 tok/s | vram 11.40/11.55G | 0d 03h 29m 30s (eta 1d 01h 14m 22s)
  phys: pde 0.02955 aux 0.0018 th 0.00000 q 0.00863 osc 0.0433 (0.45% ce) | ode/pers 0.78x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1232 |G| 0.0900 blkK 0.0298 blk|G| 0.0857 fw/fb 0.58x | u_std [0.22..0.76] sat 0 corr 0.035/0.151 | sat z=2 c=3 ema0=18 | c [-0.964  0.88   0.19   0.968 -0.117  0.775  0.625  0.985]
step 29000/230405 (ep 0.13) | lr 4.87e-04 | loss 0.8016 | ce 0.8727 (tr 1.259) | gnorm 0.20 (max 0.33, clip 0%) | val 1.332 (gap +0.073, best 1.328@28000) | 18,359 tok/s | vram 11.40/11.55G | 0d 03h 36m 56s (eta 1d 01h 06m 35s)
  phys: pde 0.03028 aux 0.0022 th 0.00000 q 0.01028 osc 0.0433 (0.46% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1235 |G| 0.0873 blkK 0.0299 blk|G| 0.0799 fw/fb 0.63x | u_std [0.23..0.88] sat 1 corr 0.051/0.157 | sat z=2 c=3 ema0=13 | c [-0.966  0.881  0.198  0.968 -0.115  0.78   0.633  0.986]
step 30000/230405 (ep 0.13) | lr 4.86e-04 | loss 0.8168 | ce 0.8642 (tr 1.247) | gnorm 0.20 (max 0.82, clip 0%) | val 1.320* (gap +0.073, best 1.320@30000) | 18,372 tok/s | vram 11.40/11.55G | 0d 03h 44m 22s (eta 1d 00h 58m 46s)
  phys: pde 0.02977 aux 0.0018 th 0.00000 q 0.01075 osc 0.0433 (0.46% ce) | ode/pers 0.78x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1237 |G| 0.0849 blkK 0.0295 blk|G| 0.0824 fw/fb 0.60x | u_std [0.26..0.94] sat 1 corr 0.047/0.225 | sat z=3 c=3 ema0=21 | c [-0.967  0.881  0.197  0.968 -0.114  0.782  0.634  0.987]
step 31000/230405 (ep 0.13) | lr 4.85e-04 | loss 0.8754 | ce 0.8673 (tr 1.251) | gnorm 0.20 (max 0.33, clip 0%) | val 1.313* (gap +0.062, best 1.313@31000) | 18,288 tok/s | vram 11.40/11.55G | 0d 03h 51m 50s (eta 1d 00h 51m 12s)
  phys: pde 0.03445 aux 0.0022 th 0.00000 q 0.01099 osc 0.0434 (0.49% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1239 |G| 0.0831 blkK 0.0296 blk|G| 0.0840 fw/fb 0.55x | u_std [0.24..0.93] sat 1 corr 0.052/0.245 | sat z=3 c=3 ema0=21 | c [-0.968  0.883  0.203  0.968 -0.112  0.783  0.638  0.987]
step 32000/230405 (ep 0.14) | lr 4.84e-04 | loss 0.9565 | ce 0.8607 (tr 1.242) | gnorm 0.20 (max 2.63, clip 0%) | val 1.311* (gap +0.069, best 1.311@32000) | 18,263 tok/s | vram 11.40/11.55G | 0d 03h 59m 18s (eta 1d 00h 43m 43s)
  phys: pde 0.03007 aux 0.0036 th 0.00000 q 0.00990 osc 0.0435 (0.47% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1240 |G| 0.0827 blkK 0.0297 blk|G| 0.0847 fw/fb 0.61x | u_std [0.21..0.95] sat 1 corr 0.043/0.209 | sat z=5 c=3 ema0=14 | c [-0.967  0.888  0.193  0.969 -0.117  0.777  0.64   0.988]
step 33000/230405 (ep 0.14) | lr 4.82e-04 | loss 0.8886 | ce 0.8640 (tr 1.247) | gnorm 0.21 (max 0.33, clip 0%) | val 1.309* (gap +0.063, best 1.309@33000) | 18,190 tok/s | vram 11.40/11.55G | 0d 04h 06m 49s (eta 1d 00h 36m 24s)
  phys: pde 0.02464 aux 0.0048 th 0.00000 q 0.01140 osc 0.0436 (0.45% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1242 |G| 0.0793 blkK 0.0292 blk|G| 0.0833 fw/fb 0.56x | u_std [0.17..0.93] sat 1 corr 0.054/0.203 | sat z=5 c=3 ema0=16 | c [-0.968  0.893  0.209  0.97  -0.112  0.779  0.642  0.988]
step 34000/230405 (ep 0.15) | lr 4.81e-04 | loss 0.8662 | ce 0.8618 (tr 1.243) | gnorm 0.20 (max 0.32, clip 0%) | val 1.304* (gap +0.060, best 1.304@34000) | 18,215 tok/s | vram 11.40/11.55G | 0d 04h 14m 18s (eta 1d 00h 29m 01s)
  phys: pde 0.02944 aux 0.0027 th 0.00000 q 0.01035 osc 0.0436 (0.46% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1243 |G| 0.0765 blkK 0.0293 blk|G| 0.0799 fw/fb 0.53x | u_std [0.23..0.92] sat 1 corr 0.049/0.264 | sat z=5 c=3 ema0=18 | c [-0.968  0.898  0.204  0.971 -0.116  0.781  0.647  0.988]
step 35000/230405 (ep 0.15) | lr 4.80e-04 | loss 0.8540 | ce 0.8540 (tr 1.232) | gnorm 0.20 (max 0.29, clip 0%) | val 1.300* (gap +0.068, best 1.300@35000) | 18,174 tok/s | vram 11.40/11.55G | 0d 04h 21m 49s (eta 1d 00h 21m 43s)
  phys: pde 0.03074 aux 0.0033 th 0.00000 q 0.01117 osc 0.0437 (0.48% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1243 |G| 0.0767 blkK 0.0293 blk|G| 0.0839 fw/fb 0.53x | u_std [0.21..0.93] sat 1 corr 0.053/0.188 | sat z=5 c=3 ema0=21 | c [-0.968  0.902  0.188  0.971 -0.115  0.78   0.642  0.989]
step 36000/230405 (ep 0.16) | lr 4.78e-04 | loss 0.8874 | ce 0.8550 (tr 1.233) | gnorm 0.20 (max 0.71, clip 0%) | val 1.304 (gap +0.070, best 1.300@35000) | 18,182 tok/s | vram 11.40/11.55G | 0d 04h 29m 20s (eta 1d 00h 14m 24s)
  phys: pde 0.02689 aux 0.0030 th 0.00000 q 0.01050 osc 0.0438 (0.46% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1244 |G| 0.0749 blkK 0.0290 blk|G| 0.0881 fw/fb 0.56x | u_std [0.18..0.88] sat 1 corr 0.050/0.236 | sat z=5 c=3 ema0=15 | c [-0.968  0.909  0.179  0.972 -0.117  0.777  0.639  0.989]
step 37000/230405 (ep 0.16) | lr 4.77e-04 | loss 0.7768 | ce 0.8518 (tr 1.229) | gnorm 0.18 (max 0.55, clip 0%) | val 1.292* (gap +0.063, best 1.292@37000) | 18,385 tok/s | vram 11.40/11.55G | 0d 04h 36m 45s (eta 1d 00h 06m 38s)
  phys: pde 0.02825 aux 0.0018 th 0.00000 q 0.00906 osc 0.0439 (0.46% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1245 |G| 0.0743 blkK 0.0292 blk|G| 0.0898 fw/fb 0.66x | u_std [0.21..0.70] sat 0 corr 0.042/0.162 | sat z=5 c=3 ema0=14 | c [-0.967  0.917  0.151  0.973 -0.114  0.774  0.631  0.989]
step 38000/230405 (ep 0.16) | lr 4.75e-04 | loss 0.7820 | ce 0.8518 (tr 1.229) | gnorm 0.20 (max 0.27, clip 0%) | val 1.292* (gap +0.063, best 1.292@38000) | 18,275 tok/s | vram 11.40/11.55G | 0d 04h 44m 13s (eta 0d 23h 59m 06s)
  phys: pde 0.03284 aux 0.0013 th 0.00000 q 0.01152 osc 0.0440 (0.49% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1245 |G| 0.0730 blkK 0.0288 blk|G| 0.0842 fw/fb 0.55x | u_std [0.25..0.90] sat 1 corr 0.057/0.243 | sat z=5 c=3 ema0=13 | c [-0.967  0.922  0.133  0.974 -0.117  0.772  0.624  0.989]
step 39000/230405 (ep 0.17) | lr 4.74e-04 | loss 0.9546 | ce 0.8474 (tr 1.222) | gnorm 0.21 (max 0.30, clip 0%) | val 1.289* (gap +0.066, best 1.289@39000) | 18,228 tok/s | vram 11.40/11.55G | 0d 04h 51m 43s (eta 0d 23h 51m 41s)
  phys: pde 0.03545 aux 0.0019 th 0.00000 q 0.01256 osc 0.0440 (0.51% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1246 |G| 0.0735 blkK 0.0288 blk|G| 0.0853 fw/fb 0.51x | u_std [0.21..0.84] sat 1 corr 0.052/0.299 | sat z=5 c=3 ema0=13 | c [-0.966  0.928  0.126  0.975 -0.116  0.765  0.614  0.989]
step 40000/230405 (ep 0.17) | lr 4.72e-04 | loss 0.7467 | ce 0.8452 (tr 1.219) | gnorm 0.19 (max 0.46, clip 0%) | val 1.282* (gap +0.062, best 1.282@40000) | 18,279 tok/s | vram 11.40/11.55G | 0d 04h 59m 11s (eta 0d 23h 44m 09s)
  phys: pde 0.02866 aux 0.0027 th 0.00000 q 0.00933 osc 0.0440 (0.47% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1246 |G| 0.0720 blkK 0.0291 blk|G| 0.0867 fw/fb 0.57x | u_std [0.17..0.80] sat 1 corr 0.043/0.220 | sat z=5 c=3 ema0=14 | c [-0.966  0.932  0.133  0.975 -0.116  0.765  0.604  0.989]
step 41000/230405 (ep 0.18) | lr 4.71e-04 | loss 0.8150 | ce 0.8433 (tr 1.217) | gnorm 0.20 (max 0.33, clip 0%) | val 1.282* (gap +0.065, best 1.282@41000) | 18,351 tok/s | vram 11.40/11.55G | 0d 05h 06m 37s (eta 0d 23h 36m 29s)
  phys: pde 0.02553 aux 0.0029 th 0.00000 q 0.00983 osc 0.0440 (0.45% ce) | ode/pers 0.75x | z [0.74..0.95] w0 [0.39..1.87] | K 0.1246 |G| 0.0725 blkK 0.0293 blk|G| 0.0811 fw/fb 0.57x | u_std [0.24..0.98] sat 1 corr 0.048/0.231 | sat z=5 c=3 ema0=10 | c [-0.966  0.933  0.127  0.975 -0.116  0.765  0.585  0.989]
step 42000/230405 (ep 0.18) | lr 4.69e-04 | loss 0.8554 | ce 0.8407 (tr 1.213) | gnorm 0.19 (max 0.30, clip 0%) | val 1.279* (gap +0.066, best 1.279@42000) | 18,182 tok/s | vram 11.40/11.55G | 0d 05h 14m 08s (eta 0d 23h 29m 09s)
  phys: pde 0.02629 aux 0.0024 th 0.00000 q 0.00760 osc 0.0440 (0.45% ce) | ode/pers 0.74x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1247 |G| 0.0741 blkK 0.0291 blk|G| 0.0842 fw/fb 0.57x | u_std [0.23..0.89] sat 1 corr 0.033/0.167 | sat z=5 c=3 ema0=13 | c [-0.966  0.934  0.133  0.975 -0.119  0.764  0.573  0.989]
step 43000/230405 (ep 0.19) | lr 4.67e-04 | loss 0.8292 | ce 0.8422 (tr 1.215) | gnorm 0.20 (max 0.79, clip 0%) | val 1.281 (gap +0.066, best 1.279@42000) | 18,277 tok/s | vram 11.40/11.55G | 0d 05h 21m 36s (eta 0d 23h 21m 37s)
  phys: pde 0.02847 aux 0.0038 th 0.00000 q 0.00853 osc 0.0441 (0.47% ce) | ode/pers 0.76x | z [0.74..0.95] w0 [0.39..1.87] | K 0.1247 |G| 0.0731 blkK 0.0294 blk|G| 0.0867 fw/fb 0.49x | u_std [0.15..0.83] sat 1 corr 0.039/0.157 | sat z=5 c=3 ema0=10 | c [-0.966  0.938  0.129  0.976 -0.116  0.761  0.561  0.989]
step 44000/230405 (ep 0.19) | lr 4.65e-04 | loss 0.9153 | ce 0.8365 (tr 1.207) | gnorm 0.21 (max 0.30, clip 0%) | val 1.280 (gap +0.073, best 1.279@42000) | 18,306 tok/s | vram 11.40/11.55G | 0d 05h 29m 04s (eta 0d 23h 14m 03s)
  phys: pde 0.03099 aux 0.0024 th 0.00000 q 0.01337 osc 0.0442 (0.50% ce) | ode/pers 0.79x | z [0.74..0.95] w0 [0.39..1.87] | K 0.1247 |G| 0.0723 blkK 0.0293 blk|G| 0.0860 fw/fb 0.50x | u_std [0.24..0.94] sat 1 corr 0.065/0.272 | sat z=5 c=3 ema0=11 | c [-0.965  0.938  0.134  0.975 -0.116  0.757  0.552  0.989]
step 45000/230405 (ep 0.20) | lr 4.64e-04 | loss 0.7864 | ce 0.8398 (tr 1.212) | gnorm 0.19 (max 0.43, clip 0%) | val 1.274* (gap +0.062, best 1.274@45000) | 18,382 tok/s | vram 11.40/11.55G | 0d 05h 36m 29s (eta 0d 23h 06m 22s)
  phys: pde 0.02664 aux 0.0026 th 0.00000 q 0.01260 osc 0.0441 (0.47% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1247 |G| 0.0709 blkK 0.0295 blk|G| 0.0880 fw/fb 0.58x | u_std [0.24..0.95] sat 1 corr 0.048/0.366 | sat z=5 c=3 ema0=14 | c [-0.966  0.94   0.15   0.976 -0.115  0.758  0.54   0.989]
step 46000/230405 (ep 0.20) | lr 4.62e-04 | loss 0.7831 | ce 0.8346 (tr 1.204) | gnorm 0.18 (max 0.28, clip 0%) | val 1.270* (gap +0.066, best 1.270@46000) | 18,238 tok/s | vram 11.40/11.55G | 0d 05h 43m 58s (eta 0d 22h 58m 56s)
  phys: pde 0.02716 aux 0.0009 th 0.00000 q 0.00947 osc 0.0440 (0.45% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0713 blkK 0.0295 blk|G| 0.0856 fw/fb 0.57x | u_std [0.23..0.67] sat 0 corr 0.045/0.184 | sat z=5 c=3 ema0=11 | c [-0.965  0.941  0.15   0.975 -0.118  0.755  0.53   0.989]
step 47000/230405 (ep 0.20) | lr 4.60e-04 | loss 0.8966 | ce 0.8328 (tr 1.201) | gnorm 0.20 (max 0.49, clip 0%) | val 1.267* (gap +0.066, best 1.267@47000) | 18,145 tok/s | vram 11.40/11.55G | 0d 05h 51m 30s (eta 0d 22h 51m 38s)
  phys: pde 0.02688 aux 0.0026 th 0.00000 q 0.01086 osc 0.0441 (0.47% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0687 blkK 0.0296 blk|G| 0.0865 fw/fb 0.52x | u_std [0.22..0.84] sat 1 corr 0.054/0.227 | sat z=5 c=3 ema0=9 | c [-0.964  0.94   0.148  0.975 -0.121  0.746  0.516  0.989]
step 48000/230405 (ep 0.21) | lr 4.58e-04 | loss 0.8744 | ce 0.8302 (tr 1.198) | gnorm 0.20 (max 1.16, clip 0%) | val 1.270 (gap +0.073, best 1.267@47000) | 18,313 tok/s | vram 11.40/11.55G | 0d 05h 58m 57s (eta 0d 22h 44m 04s)
  phys: pde 0.03131 aux 0.0013 th 0.00000 q 0.00814 osc 0.0441 (0.48% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0691 blkK 0.0295 blk|G| 0.0880 fw/fb 0.51x | u_std [0.23..0.81] sat 1 corr 0.041/0.127 | sat z=5 c=3 ema0=13 | c [-0.964  0.94   0.144  0.975 -0.124  0.745  0.505  0.989]
step 49000/230405 (ep 0.21) | lr 4.56e-04 | loss 0.7438 | ce 0.8291 (tr 1.196) | gnorm 0.18 (max 0.33, clip 0%) | val 1.263* (gap +0.067, best 1.263@49000) | 18,344 tok/s | vram 11.40/11.55G | 0d 06h 06m 24s (eta 0d 22h 36m 27s)
  phys: pde 0.02456 aux 0.0029 th 0.00000 q 0.00962 osc 0.0442 (0.46% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0674 blkK 0.0294 blk|G| 0.0964 fw/fb 0.56x | u_std [0.23..0.94] sat 1 corr 0.039/0.209 | sat z=5 c=3 ema0=12 | c [-0.963  0.94   0.141  0.975 -0.117  0.741  0.496  0.989]
step 50000/230405 (ep 0.22) | lr 4.54e-04 | loss 0.8595 | ce 0.8265 (tr 1.192) | gnorm 0.19 (max 0.28, clip 0%) | val 1.263* (gap +0.070, best 1.263@50000) | 18,204 tok/s | vram 11.40/11.55G | 0d 06h 13m 54s (eta 0d 22h 29m 04s)
  phys: pde 0.03017 aux 0.0018 th 0.00000 q 0.00791 osc 0.0442 (0.48% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0678 blkK 0.0297 blk|G| 0.0930 fw/fb 0.55x | u_std [0.21..0.82] sat 1 corr 0.038/0.130 | sat z=5 c=3 ema0=9 | c [-0.962  0.94   0.14   0.974 -0.119  0.733  0.485  0.989]
step 51000/230405 (ep 0.22) | lr 4.52e-04 | loss 0.7742 | ce 0.8284 (tr 1.195) | gnorm 0.17 (max 0.56, clip 0%) | val 1.260* (gap +0.065, best 1.260@51000) | 18,278 tok/s | vram 11.40/11.55G | 0d 06h 21m 22s (eta 0d 22h 21m 33s)
  phys: pde 0.02687 aux 0.0024 th 0.00000 q 0.00943 osc 0.0442 (0.47% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0673 blkK 0.0298 blk|G| 0.0934 fw/fb 0.56x | u_std [0.20..0.80] sat 1 corr 0.041/0.263 | sat z=5 c=3 ema0=11 | c [-0.962  0.939  0.15   0.974 -0.117  0.734  0.476  0.989]
step 52000/230405 (ep 0.23) | lr 4.50e-04 | loss 0.7973 | ce 0.8281 (tr 1.195) | gnorm 0.19 (max 0.48, clip 0%) | val 1.261 (gap +0.066, best 1.260@51000) | 18,350 tok/s | vram 11.40/11.55G | 0d 06h 28m 48s (eta 0d 22h 13m 57s)
  phys: pde 0.02679 aux 0.0020 th 0.00000 q 0.00911 osc 0.0442 (0.46% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0662 blkK 0.0299 blk|G| 0.0932 fw/fb 0.57x | u_std [0.23..0.88] sat 1 corr 0.047/0.173 | sat z=5 c=3 ema0=11 | c [-0.962  0.94   0.149  0.974 -0.12   0.729  0.461  0.989]
step 53000/230405 (ep 0.23) | lr 4.48e-04 | loss 0.7939 | ce 0.8270 (tr 1.193) | gnorm 0.20 (max 0.28, clip 0%) | val 1.257* (gap +0.064, best 1.257@53000) | 18,299 tok/s | vram 11.40/11.55G | 0d 06h 36m 16s (eta 0d 22h 06m 25s)
  phys: pde 0.02799 aux 0.0034 th 0.00000 q 0.01278 osc 0.0443 (0.49% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0701 blkK 0.0299 blk|G| 0.0945 fw/fb 0.53x | u_std [0.21..0.95] sat 1 corr 0.060/0.324 | sat z=5 c=3 ema0=16 | c [-0.96   0.939  0.143  0.974 -0.12   0.717  0.455  0.989]
step 54000/230405 (ep 0.23) | lr 4.46e-04 | loss 0.8629 | ce 0.8227 (tr 1.187) | gnorm 0.20 (max 0.60, clip 0%) | val 1.253* (gap +0.066, best 1.253@54000) | 18,195 tok/s | vram 11.40/11.55G | 0d 06h 43m 46s (eta 0d 21h 59m 02s)
  phys: pde 0.03531 aux 0.0022 th 0.00000 q 0.01148 osc 0.0444 (0.53% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0700 blkK 0.0300 blk|G| 0.0965 fw/fb 0.53x | u_std [0.21..0.87] sat 1 corr 0.049/0.253 | sat z=5 c=3 ema0=10 | c [-0.96   0.939  0.151  0.974 -0.12   0.714  0.449  0.989]
step 55000/230405 (ep 0.24) | lr 4.43e-04 | loss 0.8357 | ce 0.8254 (tr 1.191) | gnorm 0.18 (max 0.40, clip 0%) | val 1.250* (gap +0.059, best 1.250@55000) | 18,211 tok/s | vram 11.40/11.55G | 0d 06h 51m 16s (eta 0d 21h 51m 37s)
  phys: pde 0.02860 aux 0.0015 th 0.00000 q 0.01036 osc 0.0444 (0.48% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0670 blkK 0.0301 blk|G| 0.0919 fw/fb 0.50x | u_std [0.23..0.86] sat 1 corr 0.038/0.326 | sat z=5 c=3 ema0=11 | c [-0.96   0.939  0.149  0.974 -0.121  0.714  0.437  0.989]
step 56000/230405 (ep 0.24) | lr 4.41e-04 | loss 0.9090 | ce 0.8221 (tr 1.186) | gnorm 0.20 (max 0.43, clip 0%) | val 1.251 (gap +0.065, best 1.250@55000) | 18,296 tok/s | vram 11.40/11.55G | 0d 06h 58m 44s (eta 0d 21h 44m 05s)
  phys: pde 0.02983 aux 0.0017 th 0.00000 q 0.00765 osc 0.0444 (0.48% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0666 blkK 0.0301 blk|G| 0.0927 fw/fb 0.51x | u_std [0.22..0.87] sat 1 corr 0.036/0.121 | sat z=5 c=3 ema0=11 | c [-0.96   0.939  0.142  0.974 -0.12   0.713  0.427  0.989]
step 57000/230405 (ep 0.25) | lr 4.39e-04 | loss 0.8853 | ce 0.8167 (tr 1.178) | gnorm 0.21 (max 1.27, clip 0%) | val 1.248* (gap +0.070, best 1.248@57000) | 18,348 tok/s | vram 11.40/11.55G | 0d 07h 06m 10s (eta 0d 21h 36m 30s)
  phys: pde 0.03061 aux 0.0020 th 0.00000 q 0.00774 osc 0.0446 (0.49% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1248 |G| 0.0680 blkK 0.0303 blk|G| 0.0954 fw/fb 0.55x | u_std [0.22..0.91] sat 1 corr 0.035/0.135 | sat z=5 c=3 ema0=12 | c [-0.959  0.941  0.146  0.975 -0.12   0.705  0.424  0.989]
step 58000/230405 (ep 0.25) | lr 4.37e-04 | loss 1.0116 | ce 0.8184 (tr 1.181) | gnorm 0.21 (max 0.87, clip 0%) | val 1.250 (gap +0.069, best 1.248@57000) | 18,272 tok/s | vram 11.40/11.55G | 0d 07h 13m 39s (eta 0d 21h 29m 01s)
  phys: pde 0.02919 aux 0.0022 th 0.00000 q 0.00766 osc 0.0446 (0.48% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0659 blkK 0.0302 blk|G| 0.0900 fw/fb 0.52x | u_std [0.22..0.89] sat 1 corr 0.037/0.162 | sat z=5 c=3 ema0=8 | c [-0.958  0.94   0.15   0.974 -0.117  0.7    0.416  0.989]
step 59000/230405 (ep 0.26) | lr 4.34e-04 | loss 0.8946 | ce 0.8177 (tr 1.180) | gnorm 0.20 (max 0.47, clip 0%) | val 1.244* (gap +0.064, best 1.244@59000) | 18,379 tok/s | vram 11.40/11.55G | 0d 07h 21m 05s (eta 0d 21h 21m 24s)
  phys: pde 0.02779 aux 0.0024 th 0.00000 q 0.01057 osc 0.0446 (0.48% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0659 blkK 0.0303 blk|G| 0.0906 fw/fb 0.49x | u_std [0.22..0.85] sat 1 corr 0.043/0.277 | sat z=5 c=3 ema0=8 | c [-0.957  0.939  0.159  0.974 -0.117  0.695  0.411  0.989]
step 60000/230405 (ep 0.26) | lr 4.32e-04 | loss 0.8652 | ce 0.8136 (tr 1.174) | gnorm 0.21 (max 0.44, clip 0%) | val 1.240* (gap +0.066, best 1.240@60000) | 18,277 tok/s | vram 11.40/11.55G | 0d 07h 28m 33s (eta 0d 21h 13m 54s)
  phys: pde 0.02915 aux 0.0022 th 0.00000 q 0.00726 osc 0.0447 (0.49% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0647 blkK 0.0304 blk|G| 0.0959 fw/fb 0.52x | u_std [0.23..0.91] sat 1 corr 0.033/0.079 | sat z=5 c=3 ema0=8 | c [-0.956  0.938  0.158  0.973 -0.119  0.686  0.401  0.989]
step 61000/230405 (ep 0.26) | lr 4.29e-04 | loss 0.7523 | ce 0.8163 (tr 1.178) | gnorm 0.19 (max 0.37, clip 0%) | val 1.242 (gap +0.064, best 1.240@60000) | 18,109 tok/s | vram 11.40/11.55G | 0d 07h 36m 05s (eta 0d 21h 06m 36s)
  phys: pde 0.02649 aux 0.0027 th 0.00000 q 0.00832 osc 0.0447 (0.47% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0636 blkK 0.0304 blk|G| 0.0936 fw/fb 0.56x | u_std [0.22..0.92] sat 1 corr 0.037/0.102 | sat z=5 c=3 ema0=9 | c [-0.955  0.937  0.164  0.973 -0.118  0.677  0.399  0.989]
step 62000/230405 (ep 0.27) | lr 4.27e-04 | loss 0.8158 | ce 0.8103 (tr 1.169) | gnorm 0.19 (max 0.28, clip 0%) | val 1.239* (gap +0.070, best 1.239@62000) | 18,234 tok/s | vram 11.40/11.55G | 0d 07h 43m 34s (eta 0d 20h 59m 10s)
  phys: pde 0.02523 aux 0.0013 th 0.00000 q 0.01010 osc 0.0448 (0.47% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0641 blkK 0.0302 blk|G| 0.0929 fw/fb 0.59x | u_std [0.24..0.89] sat 1 corr 0.033/0.324 | sat z=5 c=3 ema0=8 | c [-0.955  0.936  0.153  0.973 -0.121  0.676  0.39   0.989]
step 63000/230405 (ep 0.27) | lr 4.25e-04 | loss 0.8513 | ce 0.8140 (tr 1.174) | gnorm 0.19 (max 0.86, clip 0%) | val 1.240 (gap +0.066, best 1.239@62000) | 18,247 tok/s | vram 11.40/11.55G | 0d 07h 51m 03s (eta 0d 20h 51m 42s)
  phys: pde 0.02708 aux 0.0015 th 0.00000 q 0.01168 osc 0.0448 (0.48% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0614 blkK 0.0303 blk|G| 0.0929 fw/fb 0.50x | u_std [0.26..0.91] sat 1 corr 0.058/0.241 | sat z=5 c=3 ema0=7 | c [-0.954  0.938  0.155  0.973 -0.118  0.67   0.382  0.989]
step 64000/230405 (ep 0.28) | lr 4.22e-04 | loss 0.7351 | ce 0.8126 (tr 1.172) | gnorm 0.19 (max 0.40, clip 0%) | val 1.238* (gap +0.066, best 1.238@64000) | 18,354 tok/s | vram 11.40/11.55G | 0d 07h 58m 30s (eta 0d 20h 44m 07s)
  phys: pde 0.02375 aux 0.0046 th 0.00000 q 0.01141 osc 0.0448 (0.48% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0619 blkK 0.0304 blk|G| 0.0977 fw/fb 0.55x | u_std [0.20..0.94] sat 1 corr 0.050/0.286 | sat z=5 c=3 ema0=5 | c [-0.954  0.936  0.153  0.973 -0.12   0.665  0.377  0.988]
step 65000/230405 (ep 0.28) | lr 4.19e-04 | loss 0.8783 | ce 0.8104 (tr 1.169) | gnorm 0.20 (max 0.50, clip 0%) | val 1.235* (gap +0.066, best 1.235@65000) | 18,280 tok/s | vram 11.40/11.55G | 0d 08h 05m 58s (eta 0d 20h 36m 38s)
  phys: pde 0.02595 aux 0.0026 th 0.00000 q 0.00845 osc 0.0449 (0.47% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0642 blkK 0.0303 blk|G| 0.0956 fw/fb 0.56x | u_std [0.23..0.94] sat 1 corr 0.040/0.146 | sat z=5 c=3 ema0=7 | c [-0.953  0.937  0.158  0.973 -0.121  0.658  0.37   0.988]
step 66000/230405 (ep 0.29) | lr 4.17e-04 | loss 0.7966 | ce 0.8096 (tr 1.168) | gnorm 0.19 (max 0.36, clip 0%) | val 1.235* (gap +0.067, best 1.235@66000) | 18,254 tok/s | vram 11.40/11.55G | 0d 08h 13m 27s (eta 0d 20h 29m 09s)
  phys: pde 0.02440 aux 0.0022 th 0.00000 q 0.01503 osc 0.0449 (0.48% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0667 blkK 0.0303 blk|G| 0.0928 fw/fb 0.56x | u_std [0.24..0.94] sat 1 corr 0.060/0.287 | sat z=5 c=3 ema0=11 | c [-0.952  0.936  0.158  0.973 -0.119  0.651  0.363  0.989]
step 67000/230405 (ep 0.29) | lr 4.14e-04 | loss 0.9722 | ce 0.8075 (tr 1.165) | gnorm 0.23 (max 0.31, clip 0%) | val 1.230* (gap +0.065, best 1.230@67000) | 18,346 tok/s | vram 11.40/11.55G | 0d 08h 20m 53s (eta 0d 20h 21m 36s)
  phys: pde 0.02686 aux 0.0015 th 0.00000 q 0.01321 osc 0.0449 (0.49% ce) | ode/pers 0.85x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0636 blkK 0.0300 blk|G| 0.0936 fw/fb 0.58x | u_std [0.25..0.84] sat 1 corr 0.054/0.331 | sat z=5 c=3 ema0=7 | c [-0.952  0.934  0.159  0.972 -0.123  0.649  0.364  0.988]
step 68000/230405 (ep 0.30) | lr 4.12e-04 | loss 0.8145 | ce 0.8080 (tr 1.166) | gnorm 0.20 (max 0.33, clip 0%) | val 1.229* (gap +0.064, best 1.229@68000) | 18,340 tok/s | vram 11.40/11.55G | 0d 08h 28m 20s (eta 0d 20h 14m 03s)
  phys: pde 0.02832 aux 0.0018 th 0.00000 q 0.00736 osc 0.0449 (0.48% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0635 blkK 0.0302 blk|G| 0.0962 fw/fb 0.53x | u_std [0.29..0.95] sat 1 corr 0.033/0.100 | sat z=5 c=3 ema0=9 | c [-0.95   0.936  0.165  0.973 -0.118  0.638  0.361  0.989]
step 69000/230405 (ep 0.30) | lr 4.09e-04 | loss 0.7520 | ce 0.8062 (tr 1.163) | gnorm 0.19 (max 2.22, clip 0%) | val 1.226* (gap +0.063, best 1.226@69000) | 18,250 tok/s | vram 11.40/11.55G | 0d 08h 35m 49s (eta 0d 20h 06m 35s)
  phys: pde 0.02427 aux 0.0006 th 0.00000 q 0.01033 osc 0.0449 (0.46% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0635 blkK 0.0301 blk|G| 0.0945 fw/fb 0.59x | u_std [0.26..0.72] sat 0 corr 0.040/0.298 | sat z=5 c=3 ema0=8 | c [-0.95   0.934  0.173  0.972 -0.116  0.636  0.355  0.988]
step 70000/230405 (ep 0.30) | lr 4.06e-04 | loss 0.8326 | ce 0.8085 (tr 1.166) | gnorm 0.19 (max 0.34, clip 0%) | val 1.234 (gap +0.068, best 1.226@69000) | 18,215 tok/s | vram 11.40/11.55G | 0d 08h 43m 18s (eta 0d 19h 59m 09s)
  phys: pde 0.02380 aux 0.0029 th 0.00000 q 0.00701 osc 0.0449 (0.46% ce) | ode/pers 0.76x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0620 blkK 0.0304 blk|G| 0.0935 fw/fb 0.54x | u_std [0.22..0.93] sat 1 corr 0.031/0.110 | sat z=6 c=2 ema0=6 | c [-0.949  0.934  0.184  0.973 -0.121  0.63   0.352  0.988]
step 71000/230405 (ep 0.31) | lr 4.03e-04 | loss 0.7238 | ce 0.8067 (tr 1.164) | gnorm 0.19 (max 0.25, clip 0%) | val 1.223* (gap +0.059, best 1.223@71000) | 18,212 tok/s | vram 11.40/11.55G | 0d 08h 50m 48s (eta 0d 19h 51m 44s)
  phys: pde 0.02198 aux 0.0071 th 0.00000 q 0.01012 osc 0.0450 (0.48% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0610 blkK 0.0301 blk|G| 0.0911 fw/fb 0.54x | u_std [0.08..0.88] sat 1 corr 0.049/0.212 | sat z=6 c=2 ema0=7 | c [-0.949  0.933  0.17   0.972 -0.123  0.628  0.34   0.988]
step 72000/230405 (ep 0.31) | lr 4.01e-04 | loss 0.8905 | ce 0.8076 (tr 1.165) | gnorm 0.21 (max 0.41, clip 0%) | val 1.225 (gap +0.059, best 1.223@71000) | 18,260 tok/s | vram 11.40/11.55G | 0d 08h 58m 17s (eta 0d 19h 44m 15s)
  phys: pde 0.02350 aux 0.0032 th 0.00000 q 0.01105 osc 0.0451 (0.47% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0604 blkK 0.0302 blk|G| 0.0928 fw/fb 0.57x | u_std [0.22..0.94] sat 1 corr 0.045/0.301 | sat z=6 c=2 ema0=11 | c [-0.949  0.935  0.17   0.973 -0.118  0.624  0.332  0.988]
step 73000/230405 (ep 0.32) | lr 3.98e-04 | loss 0.8682 | ce 0.8011 (tr 1.156) | gnorm 0.20 (max 0.36, clip 0%) | val 1.223 (gap +0.068, best 1.223@71000) | 18,356 tok/s | vram 11.40/11.55G | 0d 09h 05m 43s (eta 0d 19h 36m 42s)
  phys: pde 0.02485 aux 0.0015 th 0.00000 q 0.00758 osc 0.0453 (0.47% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0581 blkK 0.0302 blk|G| 0.0978 fw/fb 0.54x | u_std [0.24..0.84] sat 1 corr 0.031/0.158 | sat z=6 c=2 ema0=7 | c [-0.947  0.934  0.175  0.972 -0.119  0.607  0.333  0.988]
step 74000/230405 (ep 0.32) | lr 3.95e-04 | loss 0.7477 | ce 0.7981 (tr 1.151) | gnorm 0.20 (max 0.29, clip 0%) | val 1.224 (gap +0.073, best 1.223@71000) | 18,378 tok/s | vram 11.40/11.55G | 0d 09h 13m 09s (eta 0d 19h 29m 07s)
  phys: pde 0.02740 aux 0.0017 th 0.00000 q 0.01661 osc 0.0454 (0.51% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0594 blkK 0.0302 blk|G| 0.0979 fw/fb 0.55x | u_std [0.26..0.94] sat 1 corr 0.063/0.425 | sat z=6 c=2 ema0=8 | c [-0.947  0.934  0.172  0.972 -0.121  0.608  0.329  0.988]
step 75000/230405 (ep 0.33) | lr 3.92e-04 | loss 0.9008 | ce 0.7966 (tr 1.149) | gnorm 0.20 (max 3.11, clip 0%) | val 1.221* (gap +0.072, best 1.221@75000) | 18,371 tok/s | vram 11.40/11.55G | 0d 09h 20m 35s (eta 0d 19h 21m 33s)
  phys: pde 0.02604 aux 0.0032 th 0.00000 q 0.00774 osc 0.0454 (0.49% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0593 blkK 0.0302 blk|G| 0.0952 fw/fb 0.53x | u_std [0.20..0.93] sat 1 corr 0.036/0.105 | sat z=6 c=2 ema0=6 | c [-0.946  0.932  0.168  0.972 -0.121  0.602  0.322  0.988]
step 76000/230405 (ep 0.33) | lr 3.89e-04 | loss 0.7235 | ce 0.8012 (tr 1.156) | gnorm 0.21 (max 0.27, clip 0%) | val 1.219* (gap +0.063, best 1.219@76000) | 18,266 tok/s | vram 11.40/11.55G | 0d 09h 28m 03s (eta 0d 19h 14m 05s)
  phys: pde 0.02234 aux 0.0017 th 0.00000 q 0.00841 osc 0.0454 (0.45% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0598 blkK 0.0303 blk|G| 0.0944 fw/fb 0.59x | u_std [0.23..0.87] sat 1 corr 0.041/0.106 | sat z=7 c=2 ema0=9 | c [-0.945  0.932  0.173  0.972 -0.122  0.59   0.315  0.988]
step 77000/230405 (ep 0.33) | lr 3.86e-04 | loss 0.9431 | ce 0.7985 (tr 1.152) | gnorm 0.22 (max 0.30, clip 0%) | val 1.218* (gap +0.066, best 1.218@77000) | 18,292 tok/s | vram 11.40/11.55G | 0d 09h 35m 31s (eta 0d 19h 06m 35s)
  phys: pde 0.02469 aux 0.0033 th 0.00000 q 0.00899 osc 0.0455 (0.48% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0603 blkK 0.0302 blk|G| 0.0953 fw/fb 0.55x | u_std [0.22..0.90] sat 1 corr 0.047/0.155 | sat z=7 c=2 ema0=10 | c [-0.943  0.932  0.174  0.972 -0.118  0.579  0.312  0.988]
step 78000/230405 (ep 0.34) | lr 3.83e-04 | loss 0.7839 | ce 0.7938 (tr 1.145) | gnorm 0.23 (max 0.27, clip 0%) | val 1.215* (gap +0.070, best 1.215@78000) | 18,206 tok/s | vram 11.40/11.55G | 0d 09h 43m 01s (eta 0d 18h 59m 10s)
  phys: pde 0.03432 aux 0.0009 th 0.00000 q 0.01361 osc 0.0455 (0.54% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0593 blkK 0.0302 blk|G| 0.0978 fw/fb 0.50x | u_std [0.26..0.58] sat 0 corr 0.065/0.225 | sat z=7 c=2 ema0=6 | c [-0.943  0.932  0.163  0.972 -0.119  0.578  0.314  0.988]
step 79000/230405 (ep 0.34) | lr 3.80e-04 | loss 0.8755 | ce 0.7946 (tr 1.146) | gnorm 0.22 (max 0.33, clip 0%) | val 1.215 (gap +0.069, best 1.215@78000) | 18,179 tok/s | vram 11.40/11.55G | 0d 09h 50m 32s (eta 0d 18h 51m 45s)
  phys: pde 0.02961 aux 0.0008 th 0.00000 q 0.01233 osc 0.0455 (0.51% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0576 blkK 0.0304 blk|G| 0.0971 fw/fb 0.49x | u_std [0.26..0.86] sat 1 corr 0.057/0.313 | sat z=7 c=2 ema0=6 | c [-0.943  0.93   0.168  0.971 -0.119  0.572  0.313  0.988]
step 80000/230405 (ep 0.35) | lr 3.77e-04 | loss 0.7724 | ce 0.7942 (tr 1.146) | gnorm 0.20 (max 0.26, clip 0%) | val 1.210* (gap +0.064, best 1.210@80000) | 18,316 tok/s | vram 11.40/11.55G | 0d 09h 57m 59s (eta 0d 18h 44m 15s)
  phys: pde 0.02951 aux 0.0024 th 0.00000 q 0.00864 osc 0.0456 (0.51% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0576 blkK 0.0303 blk|G| 0.0942 fw/fb 0.51x | u_std [0.19..0.83] sat 1 corr 0.044/0.144 | sat z=7 c=2 ema0=11 | c [-0.942  0.932  0.174  0.972 -0.122  0.566  0.309  0.988]
step 81000/230405 (ep 0.35) | lr 3.74e-04 | loss 0.7354 | ce 0.7913 (tr 1.142) | gnorm 0.19 (max 0.28, clip 0%) | val 1.210* (gap +0.068, best 1.210@81000) | 18,274 tok/s | vram 11.40/11.55G | 0d 10h 05m 27s (eta 0d 18h 36m 46s)
  phys: pde 0.02440 aux 0.0012 th 0.00000 q 0.00805 osc 0.0456 (0.47% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0579 blkK 0.0302 blk|G| 0.0992 fw/fb 0.51x | u_std [0.28..0.92] sat 1 corr 0.036/0.131 | sat z=7 c=2 ema0=6 | c [-0.944  0.93   0.197  0.971 -0.115  0.578  0.308  0.988]
step 82000/230405 (ep 0.36) | lr 3.71e-04 | loss 0.8655 | ce 0.7950 (tr 1.147) | gnorm 0.20 (max 0.50, clip 0%) | val 1.209* (gap +0.062, best 1.209@82000) | 18,221 tok/s | vram 11.40/11.55G | 0d 10h 12m 57s (eta 0d 18h 29m 19s)
  phys: pde 0.02559 aux 0.0018 th 0.00000 q 0.00985 osc 0.0457 (0.48% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0567 blkK 0.0302 blk|G| 0.0947 fw/fb 0.52x | u_std [0.26..0.93] sat 1 corr 0.048/0.188 | sat z=7 c=2 ema0=6 | c [-0.945  0.928  0.191  0.97  -0.124  0.582  0.307  0.988]
step 83000/230405 (ep 0.36) | lr 3.68e-04 | loss 0.8335 | ce 0.7925 (tr 1.143) | gnorm 0.21 (max 1.13, clip 0%) | val 1.209* (gap +0.065, best 1.209@83000) | 18,209 tok/s | vram 11.40/11.55G | 0d 10h 20m 27s (eta 0d 18h 21m 53s)
  phys: pde 0.02064 aux 0.0070 th 0.00000 q 0.00823 osc 0.0458 (0.48% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0573 blkK 0.0302 blk|G| 0.0981 fw/fb 0.59x | u_std [0.14..0.95] sat 1 corr 0.038/0.170 | sat z=7 c=2 ema0=8 | c [-0.947  0.927  0.187  0.97  -0.118  0.591  0.306  0.988]
step 84000/230405 (ep 0.36) | lr 3.65e-04 | loss 0.7522 | ce 0.7937 (tr 1.145) | gnorm 0.20 (max 0.40, clip 0%) | val 1.206* (gap +0.061, best 1.206@84000) | 18,281 tok/s | vram 11.40/11.55G | 0d 10h 27m 55s (eta 0d 18h 14m 24s)
  phys: pde 0.02507 aux 0.0018 th 0.00000 q 0.00865 osc 0.0458 (0.48% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0587 blkK 0.0300 blk|G| 0.0974 fw/fb 0.57x | u_std [0.25..0.91] sat 1 corr 0.037/0.179 | sat z=7 c=2 ema0=8 | c [-0.946  0.928  0.184  0.971 -0.12   0.59   0.304  0.988]
step 85000/230405 (ep 0.37) | lr 3.62e-04 | loss 0.8088 | ce 0.7907 (tr 1.141) | gnorm 0.21 (max 0.56, clip 0%) | val 1.205* (gap +0.065, best 1.205@85000) | 18,314 tok/s | vram 11.40/11.55G | 0d 10h 35m 22s (eta 0d 18h 06m 53s)
  phys: pde 0.02189 aux 0.0037 th 0.00000 q 0.00747 osc 0.0458 (0.47% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0580 blkK 0.0300 blk|G| 0.0977 fw/fb 0.54x | u_std [0.19..0.95] sat 1 corr 0.034/0.119 | sat z=7 c=2 ema0=6 | c [-0.947  0.928  0.186  0.971 -0.118  0.593  0.303  0.988]
step 86000/230405 (ep 0.37) | lr 3.59e-04 | loss 0.7930 | ce 0.7875 (tr 1.136) | gnorm 0.20 (max 0.40, clip 0%) | val 1.203* (gap +0.067, best 1.203@86000) | 18,206 tok/s | vram 11.40/11.55G | 0d 10h 42m 52s (eta 0d 17h 59m 27s)
  phys: pde 0.02072 aux 0.0039 th 0.00000 q 0.00904 osc 0.0458 (0.47% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0579 blkK 0.0299 blk|G| 0.1005 fw/fb 0.57x | u_std [0.19..0.93] sat 1 corr 0.039/0.196 | sat z=7 c=2 ema0=7 | c [-0.945  0.928  0.193  0.971 -0.117  0.581  0.306  0.988]
step 87000/230405 (ep 0.38) | lr 3.56e-04 | loss 0.7325 | ce 0.7876 (tr 1.136) | gnorm 0.19 (max 0.30, clip 0%) | val 1.200* (gap +0.064, best 1.200@87000) | 18,206 tok/s | vram 11.40/11.55G | 0d 10h 50m 22s (eta 0d 17h 52m 01s)
  phys: pde 0.02467 aux 0.0024 th 0.00000 q 0.01126 osc 0.0460 (0.49% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0641 blkK 0.0298 blk|G| 0.1008 fw/fb 0.56x | u_std [0.20..0.89] sat 1 corr 0.047/0.320 | sat z=7 c=2 ema0=5 | c [-0.943  0.928  0.196  0.97  -0.12   0.567  0.307  0.988]
step 88000/230405 (ep 0.38) | lr 3.53e-04 | loss 0.7807 | ce 0.7927 (tr 1.144) | gnorm 0.21 (max 0.43, clip 0%) | val 1.199* (gap +0.055, best 1.199@88000) | 18,281 tok/s | vram 11.40/11.55G | 0d 10h 57m 50s (eta 0d 17h 44m 32s)
  phys: pde 0.02116 aux 0.0034 th 0.00000 q 0.00794 osc 0.0460 (0.47% ce) | ode/pers 0.75x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0617 blkK 0.0297 blk|G| 0.0990 fw/fb 0.56x | u_std [0.21..0.95] sat 1 corr 0.032/0.138 | sat z=7 c=2 ema0=5 | c [-0.942  0.927  0.199  0.97  -0.12   0.557  0.303  0.988]
step 89000/230405 (ep 0.39) | lr 3.49e-04 | loss 0.7039 | ce 0.7864 (tr 1.135) | gnorm 0.19 (max 0.44, clip 0%) | val 1.197* (gap +0.062, best 1.197@89000) | 18,185 tok/s | vram 11.40/11.55G | 0d 11h 05m 21s (eta 0d 17h 37m 07s)
  phys: pde 0.02437 aux 0.0014 th 0.00000 q 0.00786 osc 0.0460 (0.48% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0621 blkK 0.0296 blk|G| 0.1028 fw/fb 0.56x | u_std [0.26..0.90] sat 1 corr 0.033/0.159 | sat z=7 c=2 ema0=5 | c [-0.941  0.928  0.191  0.97  -0.122  0.551  0.301  0.988]
step 90000/230405 (ep 0.39) | lr 3.46e-04 | loss 0.7557 | ce 0.7866 (tr 1.135) | gnorm 0.20 (max 0.32, clip 0%) | val 1.201 (gap +0.066, best 1.197@89000) | 18,250 tok/s | vram 11.40/11.55G | 0d 11h 12m 50s (eta 0d 17h 29m 39s)
  phys: pde 0.02722 aux 0.0012 th 0.00000 q 0.00738 osc 0.0461 (0.49% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0629 blkK 0.0294 blk|G| 0.1012 fw/fb 0.52x | u_std [0.27..0.90] sat 1 corr 0.032/0.098 | sat z=7 c=2 ema0=5 | c [-0.939  0.928  0.192  0.971 -0.12   0.54   0.298  0.988]
step 91000/230405 (ep 0.39) | lr 3.43e-04 | loss 0.8633 | ce 0.7861 (tr 1.134) | gnorm 0.22 (max 0.52, clip 0%) | val 1.197 (gap +0.063, best 1.197@89000) | 18,321 tok/s | vram 11.40/11.55G | 0d 11h 20m 17s (eta 0d 17h 22m 08s)
  phys: pde 0.02583 aux 0.0022 th 0.00000 q 0.00843 osc 0.0461 (0.49% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0614 blkK 0.0294 blk|G| 0.0961 fw/fb 0.53x | u_std [0.24..0.92] sat 1 corr 0.034/0.156 | sat z=7 c=2 ema0=6 | c [-0.939  0.927  0.189  0.97  -0.122  0.537  0.295  0.988]
step 92000/230405 (ep 0.40) | lr 3.40e-04 | loss 0.7550 | ce 0.7814 (tr 1.127) | gnorm 0.21 (max 0.76, clip 0%) | val 1.197 (gap +0.070, best 1.197@89000) | 18,369 tok/s | vram 11.40/11.55G | 0d 11h 27m 43s (eta 0d 17h 14m 36s)
  phys: pde 0.02597 aux 0.0009 th 0.00000 q 0.00841 osc 0.0460 (0.49% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0629 blkK 0.0293 blk|G| 0.0982 fw/fb 0.54x | u_std [0.27..0.89] sat 1 corr 0.042/0.149 | sat z=7 c=2 ema0=6 | c [-0.938  0.926  0.184  0.97  -0.121  0.528  0.287  0.988]
step 93000/230405 (ep 0.40) | lr 3.36e-04 | loss 0.7800 | ce 0.7828 (tr 1.129) | gnorm 0.22 (max 1.39, clip 0%) | val 1.191* (gap +0.061, best 1.191@93000) | 18,362 tok/s | vram 11.40/11.55G | 0d 11h 35m 09s (eta 0d 17h 07m 04s)
  phys: pde 0.02431 aux 0.0007 th 0.00000 q 0.01007 osc 0.0460 (0.48% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0622 blkK 0.0294 blk|G| 0.1000 fw/fb 0.55x | u_std [0.27..0.85] sat 1 corr 0.046/0.254 | sat z=7 c=2 ema0=4 | c [-0.937  0.925  0.176  0.97  -0.117  0.519  0.287  0.988]
step 94000/230405 (ep 0.41) | lr 3.33e-04 | loss 0.7515 | ce 0.7830 (tr 1.130) | gnorm 0.20 (max 0.35, clip 0%) | val 1.187* (gap +0.057, best 1.187@94000) | 18,249 tok/s | vram 11.40/11.55G | 0d 11h 42m 38s (eta 0d 16h 59m 36s)
  phys: pde 0.02541 aux 0.0021 th 0.00000 q 0.00945 osc 0.0460 (0.49% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0634 blkK 0.0291 blk|G| 0.0981 fw/fb 0.50x | u_std [0.22..0.91] sat 1 corr 0.043/0.197 | sat z=7 c=2 ema0=5 | c [-0.937  0.926  0.188  0.97  -0.119  0.515  0.286  0.988]
step 95000/230405 (ep 0.41) | lr 3.30e-04 | loss 0.8228 | ce 0.7804 (tr 1.126) | gnorm 0.22 (max 0.57, clip 0%) | val 1.192 (gap +0.066, best 1.187@94000) | 18,289 tok/s | vram 11.40/11.55G | 0d 11h 50m 06s (eta 0d 16h 52m 06s)
  phys: pde 0.02372 aux 0.0042 th 0.00000 q 0.00789 osc 0.0460 (0.49% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0629 blkK 0.0292 blk|G| 0.0979 fw/fb 0.53x | u_std [0.17..0.78] sat 0 corr 0.032/0.153 | sat z=7 c=2 ema0=6 | c [-0.935  0.927  0.201  0.97  -0.118  0.5    0.284  0.988]
step 96000/230405 (ep 0.42) | lr 3.26e-04 | loss 0.9765 | ce 0.7800 (tr 1.125) | gnorm 0.23 (max 0.29, clip 0%) | val 1.192 (gap +0.066, best 1.187@94000) | 18,374 tok/s | vram 11.40/11.55G | 0d 11h 57m 31s (eta 0d 16h 44m 34s)
  phys: pde 0.02860 aux 0.0010 th 0.00000 q 0.01318 osc 0.0460 (0.52% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0618 blkK 0.0292 blk|G| 0.0977 fw/fb 0.49x | u_std [0.24..0.77] sat 0 corr 0.056/0.301 | sat z=7 c=2 ema0=4 | c [-0.932  0.928  0.197  0.971 -0.121  0.483  0.277  0.988]
step 97000/230405 (ep 0.42) | lr 3.23e-04 | loss 0.7786 | ce 0.7837 (tr 1.131) | gnorm 0.21 (max 0.34, clip 0%) | val 1.188 (gap +0.058, best 1.187@94000) | 18,305 tok/s | vram 11.40/11.55G | 0d 12h 04m 59s (eta 0d 16h 37m 05s)
  phys: pde 0.02645 aux 0.0029 th 0.00000 q 0.00934 osc 0.0460 (0.51% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0625 blkK 0.0290 blk|G| 0.0943 fw/fb 0.47x | u_std [0.18..0.88] sat 1 corr 0.046/0.179 | sat z=7 c=2 ema0=5 | c [-0.931  0.927  0.207  0.97  -0.121  0.472  0.277  0.988]
step 98000/230405 (ep 0.43) | lr 3.20e-04 | loss 0.7942 | ce 0.7792 (tr 1.124) | gnorm 0.21 (max 0.65, clip 0%) | val 1.188 (gap +0.064, best 1.187@94000) | 18,301 tok/s | vram 11.40/11.55G | 0d 12h 12m 27s (eta 0d 16h 29m 35s)
  phys: pde 0.02262 aux 0.0013 th 0.00000 q 0.00827 osc 0.0460 (0.47% ce) | ode/pers 0.75x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0636 blkK 0.0290 blk|G| 0.0979 fw/fb 0.54x | u_std [0.23..0.83] sat 1 corr 0.036/0.150 | sat z=7 c=2 ema0=5 | c [-0.93   0.925  0.209  0.969 -0.123  0.459  0.273  0.988]
step 99000/230405 (ep 0.43) | lr 3.16e-04 | loss 0.7749 | ce 0.7763 (tr 1.120) | gnorm 0.20 (max 0.32, clip 0%) | val 1.188 (gap +0.068, best 1.187@94000) | 18,355 tok/s | vram 11.40/11.55G | 0d 12h 19m 53s (eta 0d 16h 22m 04s)
  phys: pde 0.02179 aux 0.0019 th 0.00000 q 0.00694 osc 0.0460 (0.47% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0595 blkK 0.0289 blk|G| 0.1006 fw/fb 0.59x | u_std [0.23..0.91] sat 1 corr 0.028/0.067 | sat z=7 c=2 ema0=6 | c [-0.929  0.925  0.21   0.969 -0.12   0.452  0.269  0.988]
step 100000/230405 (ep 0.43) | lr 3.13e-04 | loss 0.7355 | ce 0.7774 (tr 1.122) | gnorm 0.21 (max 0.26, clip 0%) | val 1.184* (gap +0.062, best 1.184@100000) | 18,350 tok/s | vram 11.40/11.55G | 0d 12h 27m 19s (eta 0d 16h 14m 33s)
  phys: pde 0.02477 aux 0.0009 th 0.00000 q 0.00956 osc 0.0460 (0.49% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0624 blkK 0.0290 blk|G| 0.0974 fw/fb 0.60x | u_std [0.25..0.86] sat 1 corr 0.040/0.189 | sat z=7 c=2 ema0=4 | c [-0.927  0.924  0.207  0.969 -0.122  0.439  0.268  0.988]
step 101000/230405 (ep 0.44) | lr 3.10e-04 | loss 0.7813 | ce 0.7787 (tr 1.123) | gnorm 0.20 (max 0.48, clip 0%) | val 1.183* (gap +0.060, best 1.183@101000) | 18,294 tok/s | vram 11.40/11.55G | 0d 12h 34m 47s (eta 0d 16h 07m 04s)
  phys: pde 0.02256 aux 0.0037 th 0.00000 q 0.00949 osc 0.0461 (0.49% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0628 blkK 0.0288 blk|G| 0.0962 fw/fb 0.48x | u_std [0.17..0.82] sat 1 corr 0.041/0.229 | sat z=7 c=2 ema0=5 | c [-0.925  0.923  0.211  0.969 -0.123  0.421  0.263  0.987]
step 102000/230405 (ep 0.44) | lr 3.06e-04 | loss 0.7965 | ce 0.7747 (tr 1.118) | gnorm 0.21 (max 0.40, clip 0%) | val 1.185 (gap +0.067, best 1.183@101000) | 18,206 tok/s | vram 11.40/11.55G | 0d 12h 42m 17s (eta 0d 15h 59m 37s)
  phys: pde 0.02058 aux 0.0021 th 0.00000 q 0.00794 osc 0.0462 (0.46% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0629 blkK 0.0288 blk|G| 0.0963 fw/fb 0.62x | u_std [0.24..0.93] sat 1 corr 0.040/0.116 | sat z=7 c=2 ema0=4 | c [-0.924  0.922  0.218  0.969 -0.121  0.411  0.263  0.987]
step 103000/230405 (ep 0.45) | lr 3.03e-04 | loss 0.9540 | ce 0.7772 (tr 1.121) | gnorm 0.25 (max 0.33, clip 0%) | val 1.182* (gap +0.061, best 1.182@103000) | 18,354 tok/s | vram 11.40/11.55G | 0d 12h 49m 43s (eta 0d 15h 52m 06s)
  phys: pde 0.02426 aux 0.0012 th 0.00000 q 0.00867 osc 0.0462 (0.48% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0641 blkK 0.0287 blk|G| 0.0959 fw/fb 0.52x | u_std [0.24..0.83] sat 1 corr 0.045/0.159 | sat z=7 c=2 ema0=5 | c [-0.924  0.922  0.221  0.969 -0.12   0.407  0.258  0.987]
step 104000/230405 (ep 0.45) | lr 2.99e-04 | loss 0.6909 | ce 0.7722 (tr 1.114) | gnorm 0.21 (max 0.40, clip 0%) | val 1.180* (gap +0.066, best 1.180@104000) | 18,198 tok/s | vram 11.40/11.55G | 0d 12h 57m 14s (eta 0d 15h 44m 40s)
  phys: pde 0.02588 aux 0.0006 th 0.00000 q 0.00794 osc 0.0464 (0.49% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0639 blkK 0.0286 blk|G| 0.0941 fw/fb 0.54x | u_std [0.26..0.65] sat 0 corr 0.027/0.180 | sat z=7 c=2 ema0=4 | c [-0.923  0.922  0.222  0.969 -0.12   0.398  0.25   0.987]
step 105000/230405 (ep 0.46) | lr 2.96e-04 | loss 0.7097 | ce 0.7708 (tr 1.112) | gnorm 0.20 (max 0.30, clip 0%) | val 1.179* (gap +0.067, best 1.179@105000) | 18,283 tok/s | vram 11.40/11.55G | 0d 13h 04m 42s (eta 0d 15h 37m 11s)
  phys: pde 0.02145 aux 0.0044 th 0.00000 q 0.00827 osc 0.0462 (0.49% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0636 blkK 0.0287 blk|G| 0.0948 fw/fb 0.56x | u_std [0.14..0.89] sat 1 corr 0.041/0.111 | sat z=7 c=2 ema0=6 | c [-0.921  0.922  0.214  0.969 -0.122  0.379  0.25   0.987]
step 106000/230405 (ep 0.46) | lr 2.93e-04 | loss 0.7971 | ce 0.7738 (tr 1.116) | gnorm 0.20 (max 0.55, clip 0%) | val 1.179* (gap +0.062, best 1.179@106000) | 18,271 tok/s | vram 11.40/11.55G | 0d 13h 12m 10s (eta 0d 15h 29m 43s)
  phys: pde 0.02427 aux 0.0006 th 0.00000 q 0.01080 osc 0.0461 (0.49% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0647 blkK 0.0286 blk|G| 0.0976 fw/fb 0.58x | u_std [0.27..0.85] sat 1 corr 0.038/0.325 | sat z=7 c=2 ema0=4 | c [-0.921  0.922  0.211  0.969 -0.119  0.377  0.246  0.987]
step 107000/230405 (ep 0.46) | lr 2.89e-04 | loss 0.9177 | ce 0.7724 (tr 1.114) | gnorm 0.23 (max 0.46, clip 0%) | val 1.176* (gap +0.062, best 1.176@107000) | 18,153 tok/s | vram 11.40/11.55G | 0d 13h 19m 41s (eta 0d 15h 22m 18s)
  phys: pde 0.02891 aux 0.0023 th 0.00000 q 0.00866 osc 0.0462 (0.52% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0660 blkK 0.0286 blk|G| 0.0976 fw/fb 0.52x | u_std [0.20..0.89] sat 1 corr 0.037/0.234 | sat z=7 c=2 ema0=4 | c [-0.921  0.921  0.209  0.969 -0.125  0.371  0.245  0.987]
step 108000/230405 (ep 0.47) | lr 2.86e-04 | loss 0.7963 | ce 0.7698 (tr 1.111) | gnorm 0.21 (max 0.31, clip 0%) | val 1.177 (gap +0.067, best 1.176@107000) | 18,259 tok/s | vram 11.40/11.55G | 0d 13h 27m 10s (eta 0d 15h 14m 50s)
  phys: pde 0.02728 aux 0.0005 th 0.00000 q 0.01664 osc 0.0462 (0.52% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0671 blkK 0.0284 blk|G| 0.0990 fw/fb 0.49x | u_std [0.27..0.77] sat 0 corr 0.055/0.436 | sat z=7 c=2 ema0=6 | c [-0.92   0.923  0.213  0.969 -0.121  0.358  0.239  0.987]
step 109000/230405 (ep 0.47) | lr 2.82e-04 | loss 0.8286 | ce 0.7717 (tr 1.113) | gnorm 0.21 (max 0.32, clip 0%) | val 1.175* (gap +0.061, best 1.175@109000) | 18,309 tok/s | vram 11.40/11.55G | 0d 13h 34m 37s (eta 0d 15h 07m 20s)
  phys: pde 0.02398 aux 0.0022 th 0.00000 q 0.01167 osc 0.0461 (0.50% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0653 blkK 0.0283 blk|G| 0.0990 fw/fb 0.57x | u_std [0.23..0.92] sat 1 corr 0.053/0.229 | sat z=7 c=2 ema0=3 | c [-0.92   0.922  0.214  0.969 -0.12   0.357  0.233  0.987]
step 110000/230405 (ep 0.48) | lr 2.79e-04 | loss 0.8403 | ce 0.7691 (tr 1.110) | gnorm 0.22 (max 0.39, clip 0%) | val 1.173* (gap +0.063, best 1.173@110000) | 18,298 tok/s | vram 11.40/11.55G | 0d 13h 42m 05s (eta 0d 14h 59m 51s)
  phys: pde 0.02565 aux 0.0009 th 0.00000 q 0.00951 osc 0.0461 (0.50% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0634 blkK 0.0283 blk|G| 0.0976 fw/fb 0.55x | u_std [0.27..0.87] sat 1 corr 0.043/0.175 | sat z=7 c=2 ema0=5 | c [-0.919  0.922  0.216  0.969 -0.119  0.344  0.236  0.987]
step 111000/230405 (ep 0.48) | lr 2.75e-04 | loss 0.7053 | ce 0.7653 (tr 1.104) | gnorm 0.21 (max 0.77, clip 0%) | val 1.172* (gap +0.068, best 1.172@111000) | 18,282 tok/s | vram 11.40/11.55G | 0d 13h 49m 33s (eta 0d 14h 52m 22s)
  phys: pde 0.02235 aux 0.0026 th 0.00000 q 0.01027 osc 0.0460 (0.49% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0639 blkK 0.0283 blk|G| 0.0945 fw/fb 0.61x | u_std [0.21..0.51] sat 0 corr 0.042/0.238 | sat z=7 c=2 ema0=4 | c [-0.919  0.921  0.214  0.969 -0.122  0.341  0.226  0.987]
step 112000/230405 (ep 0.49) | lr 2.72e-04 | loss 0.7546 | ce 0.7667 (tr 1.106) | gnorm 0.22 (max 0.30, clip 0%) | val 1.171* (gap +0.065, best 1.171@112000) | 18,324 tok/s | vram 11.40/11.55G | 0d 13h 57m 00s (eta 0d 14h 44m 52s)
  phys: pde 0.03056 aux 0.0009 th 0.00000 q 0.01589 osc 0.0460 (0.55% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0621 blkK 0.0281 blk|G| 0.0967 fw/fb 0.51x | u_std [0.23..0.82] sat 1 corr 0.060/0.410 | sat z=7 c=2 ema0=4 | c [-0.92   0.919  0.203  0.968 -0.121  0.342  0.222  0.987]
step 113000/230405 (ep 0.49) | lr 2.68e-04 | loss 0.8202 | ce 0.7628 (tr 1.101) | gnorm 0.22 (max 0.34, clip 0%) | val 1.168* (gap +0.068, best 1.168@113000) | 18,266 tok/s | vram 11.40/11.55G | 0d 14h 04m 29s (eta 0d 14h 37m 24s)
  phys: pde 0.02512 aux 0.0008 th 0.00000 q 0.00841 osc 0.0460 (0.49% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0615 blkK 0.0281 blk|G| 0.0977 fw/fb 0.59x | u_std [0.27..0.88] sat 1 corr 0.037/0.192 | sat z=7 c=2 ema0=5 | c [-0.92   0.919  0.204  0.968 -0.125  0.338  0.22   0.987]
step 114000/230405 (ep 0.49) | lr 2.65e-04 | loss 0.7206 | ce 0.7652 (tr 1.104) | gnorm 0.23 (max 1.03, clip 0%) | val 1.167* (gap +0.063, best 1.167@114000) | 18,316 tok/s | vram 11.40/11.55G | 0d 14h 11m 56s (eta 0d 14h 29m 54s)
  phys: pde 0.02673 aux 0.0007 th 0.00000 q 0.00661 osc 0.0460 (0.50% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0596 blkK 0.0279 blk|G| 0.0968 fw/fb 0.59x | u_std [0.27..0.88] sat 1 corr 0.024/0.075 | sat z=7 c=2 ema0=5 | c [-0.92   0.919  0.21   0.968 -0.118  0.334  0.21   0.987]
step 115000/230405 (ep 0.50) | lr 2.61e-04 | loss 0.6389 | ce 0.7624 (tr 1.100) | gnorm 0.21 (max 0.29, clip 0%) | val 1.168 (gap +0.068, best 1.167@114000) | 18,256 tok/s | vram 11.40/11.55G | 0d 14h 19m 25s (eta 0d 14h 22m 26s)
  phys: pde 0.02400 aux 0.0011 th 0.00000 q 0.01206 osc 0.0461 (0.50% ce) | ode/pers 0.81x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0611 blkK 0.0277 blk|G| 0.0972 fw/fb 0.60x | u_std [0.26..0.89] sat 1 corr 0.059/0.224 | sat z=7 c=2 ema0=4 | c [-0.92   0.918  0.197  0.968 -0.122  0.328  0.211  0.987]
step 116000/230405 (ep 0.50) | lr 2.58e-04 | loss 0.9055 | ce 0.7648 (tr 1.103) | gnorm 0.23 (max 0.32, clip 0%) | val 1.162* (gap +0.059, best 1.162@116000) | 18,291 tok/s | vram 11.40/11.55G | 0d 14h 26m 53s (eta 0d 14h 14m 57s)
  phys: pde 0.02719 aux 0.0008 th 0.00000 q 0.00836 osc 0.0461 (0.51% ce) | ode/pers 0.78x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0620 blkK 0.0276 blk|G| 0.0943 fw/fb 0.57x | u_std [0.25..0.84] sat 1 corr 0.033/0.209 | sat z=7 c=2 ema0=4 | c [-0.92   0.917  0.193  0.968 -0.12   0.324  0.209  0.987]
step 117000/230405 (ep 0.51) | lr 2.54e-04 | loss 0.7399 | ce 0.7639 (tr 1.102) | gnorm 0.21 (max 0.35, clip 0%) | val 1.164 (gap +0.062, best 1.162@116000) | 18,262 tok/s | vram 11.40/11.55G | 0d 14h 34m 21s (eta 0d 14h 07m 29s)
  phys: pde 0.02438 aux 0.0010 th 0.00000 q 0.00654 osc 0.0461 (0.48% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0621 blkK 0.0277 blk|G| 0.0943 fw/fb 0.53x | u_std [0.27..0.88] sat 1 corr 0.023/0.069 | sat z=7 c=2 ema0=4 | c [-0.919  0.916  0.193  0.967 -0.123  0.318  0.199  0.987]
step 118000/230405 (ep 0.51) | lr 2.51e-04 | loss 0.7925 | ce 0.7633 (tr 1.101) | gnorm 0.23 (max 0.31, clip 0%) | val 1.163 (gap +0.062, best 1.162@116000) | 18,310 tok/s | vram 11.40/11.55G | 0d 14h 41m 49s (eta 0d 14h 00m 00s)
  phys: pde 0.02138 aux 0.0054 th 0.00000 q 0.00687 osc 0.0460 (0.49% ce) | ode/pers 0.78x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0622 blkK 0.0276 blk|G| 0.0943 fw/fb 0.52x | u_std [0.11..0.73] sat 0 corr 0.030/0.104 | sat z=7 c=2 ema0=4 | c [-0.918  0.917  0.198  0.968 -0.122  0.308  0.195  0.987]
step 119000/230405 (ep 0.52) | lr 2.47e-04 | loss 0.8482 | ce 0.7612 (tr 1.098) | gnorm 0.22 (max 0.88, clip 0%) | val 1.162* (gap +0.064, best 1.162@119000) | 18,375 tok/s | vram 11.40/11.55G | 0d 14h 49m 14s (eta 0d 13h 52m 29s)
  phys: pde 0.02485 aux 0.0026 th 0.00000 q 0.00945 osc 0.0460 (0.51% ce) | ode/pers 0.78x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0624 blkK 0.0275 blk|G| 0.0924 fw/fb 0.57x | u_std [0.21..0.90] sat 1 corr 0.052/0.134 | sat z=7 c=2 ema0=5 | c [-0.917  0.916  0.2    0.968 -0.124  0.297  0.188  0.987]
step 120000/230405 (ep 0.52) | lr 2.44e-04 | loss 0.6025 | ce 0.7551 (tr 1.089) | gnorm 0.21 (max 0.34, clip 0%) | val 1.159* (gap +0.070, best 1.159@120000) | 18,251 tok/s | vram 11.40/11.55G | 0d 14h 56m 43s (eta 0d 13h 45m 01s)
  phys: pde 0.02051 aux 0.0021 th 0.00000 q 0.00860 osc 0.0460 (0.48% ce) | ode/pers 0.78x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0629 blkK 0.0275 blk|G| 0.0930 fw/fb 0.54x | u_std [0.24..0.93] sat 1 corr 0.039/0.144 | sat z=7 c=2 ema0=4 | c [-0.916  0.917  0.195  0.968 -0.123  0.287  0.183  0.987]
step 121000/230405 (ep 0.53) | lr 2.40e-04 | loss 0.9140 | ce 0.7555 (tr 1.090) | gnorm 0.23 (max 0.53, clip 0%) | val 1.161 (gap +0.071, best 1.159@120000) | 18,248 tok/s | vram 11.40/11.55G | 0d 15h 04m 12s (eta 0d 13h 37m 33s)
  phys: pde 0.02337 aux 0.0008 th 0.00000 q 0.00862 osc 0.0459 (0.49% ce) | ode/pers 0.77x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0628 blkK 0.0274 blk|G| 0.0929 fw/fb 0.56x | u_std [0.25..0.84] sat 1 corr 0.038/0.197 | sat z=7 c=2 ema0=5 | c [-0.915  0.917  0.191  0.968 -0.121  0.278  0.178  0.987]
step 122000/230405 (ep 0.53) | lr 2.37e-04 | loss 0.7676 | ce 0.7547 (tr 1.089) | gnorm 0.22 (max 0.28, clip 0%) | val 1.159* (gap +0.070, best 1.159@122000) | 18,315 tok/s | vram 11.40/11.55G | 0d 15h 11m 39s (eta 0d 13h 30m 04s)
  phys: pde 0.02303 aux 0.0013 th 0.00000 q 0.01059 osc 0.0460 (0.49% ce) | ode/pers 0.82x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0637 blkK 0.0274 blk|G| 0.0917 fw/fb 0.55x | u_std [0.24..0.86] sat 1 corr 0.043/0.266 | sat z=7 c=2 ema0=5 | c [-0.913  0.916  0.2    0.968 -0.122  0.262  0.178  0.987]
step 123000/230405 (ep 0.53) | lr 2.33e-04 | loss 0.7113 | ce 0.7546 (tr 1.089) | gnorm 0.23 (max 0.49, clip 0%) | val 1.156* (gap +0.067, best 1.156@123000) | 18,231 tok/s | vram 11.40/11.55G | 0d 15h 19m 09s (eta 0d 13h 22m 37s)
  phys: pde 0.02633 aux 0.0007 th 0.00000 q 0.00866 osc 0.0460 (0.51% ce) | ode/pers 0.80x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0633 blkK 0.0274 blk|G| 0.0929 fw/fb 0.53x | u_std [0.27..0.87] sat 1 corr 0.038/0.161 | sat z=7 c=2 ema0=4 | c [-0.912  0.917  0.198  0.968 -0.122  0.251  0.171  0.987]
step 124000/230405 (ep 0.54) | lr 2.30e-04 | loss 0.8640 | ce 0.7565 (tr 1.091) | gnorm 0.22 (max 0.32, clip 0%) | val 1.151* (gap +0.059, best 1.151@124000) | 18,252 tok/s | vram 11.40/11.55G | 0d 15h 26m 38s (eta 0d 13h 15m 09s)
  phys: pde 0.02170 aux 0.0016 th 0.00000 q 0.00930 osc 0.0460 (0.48% ce) | ode/pers 0.78x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0645 blkK 0.0274 blk|G| 0.0918 fw/fb 0.57x | u_std [0.21..0.80] sat 0 corr 0.037/0.249 | sat z=7 c=2 ema0=3 | c [-0.912  0.917  0.2    0.968 -0.12   0.244  0.167  0.987]
step 125000/230405 (ep 0.54) | lr 2.26e-04 | loss 0.7810 | ce 0.7556 (tr 1.090) | gnorm 0.22 (max 0.34, clip 0%) | val 1.154 (gap +0.064, best 1.151@124000) | 18,240 tok/s | vram 11.40/11.55G | 0d 15h 34m 07s (eta 0d 13h 07m 41s)
  phys: pde 0.02159 aux 0.0017 th 0.00000 q 0.00726 osc 0.0461 (0.48% ce) | ode/pers 0.79x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0649 blkK 0.0274 blk|G| 0.0911 fw/fb 0.59x | u_std [0.24..0.92] sat 1 corr 0.025/0.127 | sat z=7 c=2 ema0=4 | c [-0.911  0.917  0.207  0.968 -0.121  0.233  0.163  0.987]
step 126000/230405 (ep 0.55) | lr 2.23e-04 | loss 0.7434 | ce 0.7547 (tr 1.089) | gnorm 0.22 (max 0.34, clip 0%) | val 1.153 (gap +0.065, best 1.151@124000) | 18,315 tok/s | vram 11.40/11.55G | 0d 15h 41m 34s (eta 0d 13h 00m 12s)
  phys: pde 0.02563 aux 0.0007 th 0.00000 q 0.00954 osc 0.0459 (0.50% ce) | ode/pers 0.78x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0641 blkK 0.0274 blk|G| 0.0905 fw/fb 0.57x | u_std [0.24..0.80] sat 1 corr 0.045/0.202 | sat z=7 c=2 ema0=3 | c [-0.91   0.917  0.203  0.968 -0.12   0.227  0.16   0.987]
step 127000/230405 (ep 0.55) | lr 2.19e-04 | loss 0.6270 | ce 0.7539 (tr 1.088) | gnorm 0.21 (max 0.31, clip 0%) | val 1.151 (gap +0.064, best 1.151@124000) | 18,361 tok/s | vram 11.40/11.55G | 0d 15h 49m 00s (eta 0d 12h 52m 41s)
  phys: pde 0.02154 aux 0.0004 th 0.00000 q 0.01091 osc 0.0460 (0.48% ce) | ode/pers 0.79x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0632 blkK 0.0273 blk|G| 0.0885 fw/fb 0.56x | u_std [0.28..0.82] sat 1 corr 0.051/0.210 | sat z=7 c=2 ema0=4 | c [-0.911  0.916  0.203  0.968 -0.122  0.226  0.155  0.987]
step 128000/230405 (ep 0.56) | lr 2.16e-04 | loss 0.6749 | ce 0.7532 (tr 1.087) | gnorm 0.22 (max 0.58, clip 0%) | val 1.150* (gap +0.063, best 1.150@128000) | 18,354 tok/s | vram 11.40/11.55G | 0d 15h 56m 27s (eta 0d 12h 45m 11s)
  phys: pde 0.02688 aux 0.0007 th 0.00000 q 0.01433 osc 0.0460 (0.53% ce) | ode/pers 0.81x | z [0.77..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0633 blkK 0.0273 blk|G| 0.0882 fw/fb 0.54x | u_std [0.26..0.64] sat 0 corr 0.049/0.422 | sat z=7 c=2 ema0=4 | c [-0.914  0.914  0.206  0.967 -0.124  0.236  0.177  0.987]
step 129000/230405 (ep 0.56) | lr 2.12e-04 | loss 0.7622 | ce 0.7534 (tr 1.087) | gnorm 0.21 (max 0.36, clip 0%) | val 1.149* (gap +0.062, best 1.149@129000) | 18,247 tok/s | vram 11.40/11.55G | 0d 16h 03m 56s (eta 0d 12h 37m 44s)
  phys: pde 0.02684 aux 0.0006 th 0.00000 q 0.01218 osc 0.0463 (0.52% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0634 blkK 0.0273 blk|G| 0.0919 fw/fb 0.41x | u_std [0.26..0.68] sat 0 corr 0.038/0.397 | sat z=7 c=2 ema0=4 | c [-0.922  0.913  0.212  0.967 -0.125  0.281  0.186  0.987]
step 130000/230405 (ep 0.56) | lr 2.09e-04 | loss 0.6960 | ce 0.7536 (tr 1.087) | gnorm 0.23 (max 0.31, clip 0%) | val 1.145* (gap +0.057, best 1.145@130000) | 18,214 tok/s | vram 11.40/11.55G | 0d 16h 11m 25s (eta 0d 12h 30m 16s)
  phys: pde 0.02495 aux 0.0019 th 0.00000 q 0.02038 osc 0.0463 (0.54% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0626 blkK 0.0273 blk|G| 0.0924 fw/fb 0.32x | u_std [0.22..0.65] sat 0 corr 0.052/0.602 | sat z=7 c=2 ema0=4 | c [-0.936  0.909  0.202  0.966 -0.121  0.386  0.173  0.987]
step 131000/230405 (ep 0.57) | lr 2.05e-04 | loss 0.7658 | ce 0.7529 (tr 1.086) | gnorm 0.23 (max 0.28, clip 0%) | val 1.145* (gap +0.058, best 1.145@131000) | 18,281 tok/s | vram 11.40/11.55G | 0d 16h 18m 53s (eta 0d 12h 22m 48s)
  phys: pde 0.02875 aux 0.0009 th 0.00000 q 0.01137 osc 0.0464 (0.53% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0647 blkK 0.0272 blk|G| 0.0920 fw/fb 0.31x | u_std [0.25..0.81] sat 1 corr 0.055/0.179 | sat z=7 c=3 ema0=4 | c [-0.952  0.901  0.189  0.965 -0.123  0.516  0.118  0.987]
step 132000/230405 (ep 0.57) | lr 2.02e-04 | loss 0.7133 | ce 0.7491 (tr 1.081) | gnorm 0.22 (max 0.55, clip 0%) | val 1.147 (gap +0.066, best 1.145@131000) | 18,198 tok/s | vram 11.40/11.55G | 0d 16h 26m 24s (eta 0d 12h 15m 21s)
  phys: pde 0.02102 aux 0.0019 th 0.00000 q 0.00869 osc 0.0465 (0.49% ce) | ode/pers 0.84x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0649 blkK 0.0273 blk|G| 0.0926 fw/fb 0.28x | u_std [0.21..0.85] sat 1 corr 0.039/0.192 | sat z=7 c=3 ema0=5 | c [-0.964  0.898  0.186  0.964 -0.122  0.631  0.113  0.987]
step 133000/230405 (ep 0.58) | lr 1.99e-04 | loss 0.7553 | ce 0.7513 (tr 1.084) | gnorm 0.26 (max 0.35, clip 0%) | val 1.142* (gap +0.059, best 1.142@133000) | 18,346 tok/s | vram 11.40/11.55G | 0d 16h 33m 50s (eta 0d 12h 07m 51s)
  phys: pde 0.02333 aux 0.0028 th 0.00000 q 0.00852 osc 0.0465 (0.51% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0658 blkK 0.0272 blk|G| 0.0912 fw/fb 0.29x | u_std [0.19..0.41] sat 0 corr 0.036/0.167 | sat z=7 c=3 ema0=4 | c [-0.972  0.898  0.182  0.965 -0.121  0.708  0.112  0.987]
step 134000/230405 (ep 0.58) | lr 1.95e-04 | loss 0.8322 | ce 0.7467 (tr 1.077) | gnorm 0.24 (max 0.29, clip 0%) | val 1.141* (gap +0.064, best 1.141@134000) | 18,132 tok/s | vram 11.40/11.55G | 0d 16h 41m 22s (eta 0d 12h 00m 25s)
  phys: pde 0.02221 aux 0.0011 th 0.00000 q 0.00889 osc 0.0466 (0.49% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0653 blkK 0.0272 blk|G| 0.0930 fw/fb 0.26x | u_std [0.24..0.69] sat 0 corr 0.043/0.168 | sat z=7 c=3 ema0=4 | c [-0.977  0.899  0.183  0.965 -0.12   0.765  0.112  0.987]
step 135000/230405 (ep 0.59) | lr 1.92e-04 | loss 0.7376 | ce 0.7457 (tr 1.076) | gnorm 0.23 (max 0.40, clip 0%) | val 1.139* (gap +0.063, best 1.139@135000) | 18,202 tok/s | vram 11.40/11.55G | 0d 16h 48m 52s (eta 0d 11h 52m 58s)
  phys: pde 0.02150 aux 0.0022 th 0.00000 q 0.00878 osc 0.0467 (0.50% ce) | ode/pers 0.84x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0651 blkK 0.0272 blk|G| 0.0914 fw/fb 0.25x | u_std [0.26..0.95] sat 1 corr 0.038/0.171 | sat z=7 c=3 ema0=4 | c [-0.981  0.9    0.179  0.966 -0.121  0.808  0.107  0.987]
step 136000/230405 (ep 0.59) | lr 1.88e-04 | loss 0.8068 | ce 0.7488 (tr 1.080) | gnorm 0.23 (max 0.36, clip 0%) | val 1.138* (gap +0.058, best 1.138@136000) | 18,354 tok/s | vram 11.40/11.55G | 0d 16h 56m 18s (eta 0d 11h 45m 28s)
  phys: pde 0.02163 aux 0.0013 th 0.00000 q 0.00994 osc 0.0467 (0.49% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0665 blkK 0.0272 blk|G| 0.0909 fw/fb 0.25x | u_std [0.25..0.67] sat 0 corr 0.039/0.275 | sat z=7 c=3 ema0=5 | c [-0.984  0.9    0.18   0.965 -0.122  0.841  0.107  0.987]
step 137000/230405 (ep 0.59) | lr 1.85e-04 | loss 0.7793 | ce 0.7482 (tr 1.079) | gnorm 0.22 (max 0.35, clip 0%) | val 1.137* (gap +0.058, best 1.137@137000) | 18,207 tok/s | vram 11.40/11.55G | 0d 17h 03m 48s (eta 0d 11h 38m 01s)
  phys: pde 0.02078 aux 0.0074 th 0.00000 q 0.01136 osc 0.0468 (0.53% ce) | ode/pers 0.86x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0683 blkK 0.0272 blk|G| 0.0908 fw/fb 0.26x | u_std [0.09..0.95] sat 1 corr 0.050/0.273 | sat z=7 c=3 ema0=4 | c [-0.986  0.901  0.178  0.966 -0.122  0.866  0.104  0.987]
step 138000/230405 (ep 0.60) | lr 1.82e-04 | loss 0.7854 | ce 0.7462 (tr 1.077) | gnorm 0.24 (max 0.38, clip 0%) | val 1.137* (gap +0.061, best 1.137@138000) | 18,294 tok/s | vram 11.40/11.55G | 0d 17h 11m 16s (eta 0d 11h 30m 32s)
  phys: pde 0.02129 aux 0.0027 th 0.00000 q 0.00828 osc 0.0468 (0.50% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0686 blkK 0.0271 blk|G| 0.0913 fw/fb 0.28x | u_std [0.24..0.93] sat 1 corr 0.036/0.142 | sat z=7 c=3 ema0=3 | c [-0.987  0.901  0.172  0.965 -0.122  0.883  0.101  0.986]
step 139000/230405 (ep 0.60) | lr 1.78e-04 | loss 0.7446 | ce 0.7410 (tr 1.069) | gnorm 0.23 (max 0.46, clip 0%) | val 1.134* (gap +0.065, best 1.134@139000) | 18,314 tok/s | vram 11.40/11.55G | 0d 17h 18m 43s (eta 0d 11h 23m 03s)
  phys: pde 0.02017 aux 0.0022 th 0.00000 q 0.00720 osc 0.0469 (0.49% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0679 blkK 0.0272 blk|G| 0.0909 fw/fb 0.32x | u_std [0.21..0.86] sat 1 corr 0.023/0.144 | sat z=7 c=3 ema0=5 | c [-0.987  0.902  0.17   0.965 -0.12   0.894  0.102  0.986]
step 140000/230405 (ep 0.61) | lr 1.75e-04 | loss 0.6406 | ce 0.7450 (tr 1.075) | gnorm 0.22 (max 0.30, clip 0%) | val 1.132* (gap +0.057, best 1.132@140000) | 18,273 tok/s | vram 11.40/11.55G | 0d 17h 26m 12s (eta 0d 11h 15m 35s)
  phys: pde 0.02106 aux 0.0029 th 0.00000 q 0.00784 osc 0.0468 (0.50% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0675 blkK 0.0271 blk|G| 0.0909 fw/fb 0.34x | u_std [0.23..0.96] sat 1 corr 0.031/0.151 | sat z=7 c=3 ema0=4 | c [-0.987  0.902  0.172  0.965 -0.119  0.9    0.1    0.986]
step 141000/230405 (ep 0.61) | lr 1.72e-04 | loss 0.7597 | ce 0.7459 (tr 1.076) | gnorm 0.24 (max 0.36, clip 0%) | val 1.132 (gap +0.056, best 1.132@140000) | 18,208 tok/s | vram 11.40/11.55G | 0d 17h 33m 42s (eta 0d 11h 08m 07s)
  phys: pde 0.02330 aux 0.0020 th 0.00000 q 0.01014 osc 0.0468 (0.51% ce) | ode/pers 0.83x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0688 blkK 0.0271 blk|G| 0.0914 fw/fb 0.34x | u_std [0.20..0.85] sat 1 corr 0.045/0.224 | sat z=7 c=3 ema0=4 | c [-0.986  0.903  0.177  0.966 -0.12   0.899  0.098  0.986]
step 142000/230405 (ep 0.62) | lr 1.68e-04 | loss 0.5941 | ce 0.7397 (tr 1.067) | gnorm 0.26 (max 0.38, clip 0%) | val 1.128* (gap +0.061, best 1.128@142000) | 18,368 tok/s | vram 11.40/11.55G | 0d 17h 41m 08s (eta 0d 11h 00m 38s)
  phys: pde 0.02120 aux 0.0040 th 0.00000 q 0.01086 osc 0.0468 (0.52% ce) | ode/pers 0.83x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0689 blkK 0.0270 blk|G| 0.0913 fw/fb 0.43x | u_std [0.21..0.98] sat 1 corr 0.045/0.235 | sat z=7 c=3 ema0=4 | c [-0.985  0.903  0.172  0.965 -0.121  0.892  0.098  0.986]
step 143000/230405 (ep 0.62) | lr 1.65e-04 | loss 0.8021 | ce 0.7404 (tr 1.068) | gnorm 0.24 (max 0.42, clip 0%) | val 1.129 (gap +0.061, best 1.128@142000) | 18,172 tok/s | vram 11.40/11.55G | 0d 17h 48m 38s (eta 0d 10h 53m 11s)
  phys: pde 0.02004 aux 0.0008 th 0.00000 q 0.00898 osc 0.0468 (0.48% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0688 blkK 0.0269 blk|G| 0.0907 fw/fb 0.35x | u_std [0.26..0.68] sat 0 corr 0.039/0.181 | sat z=7 c=3 ema0=5 | c [-0.982  0.903  0.179  0.965 -0.12   0.881  0.098  0.986]
step 144000/230405 (ep 0.62) | lr 1.62e-04 | loss 0.7246 | ce 0.7347 (tr 1.060) | gnorm 0.25 (max 0.31, clip 0%) | val 1.127* (gap +0.067, best 1.127@144000) | 18,365 tok/s | vram 11.40/11.55G | 0d 17h 56m 04s (eta 0d 10h 45m 41s)
  phys: pde 0.02482 aux 0.0009 th 0.00000 q 0.01115 osc 0.0468 (0.52% ce) | ode/pers 0.86x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0692 blkK 0.0268 blk|G| 0.0902 fw/fb 0.42x | u_std [0.25..0.84] sat 1 corr 0.048/0.224 | sat z=7 c=3 ema0=5 | c [-0.98   0.904  0.182  0.965 -0.123  0.867  0.096  0.986]
step 145000/230405 (ep 0.63) | lr 1.58e-04 | loss 0.8988 | ce 0.7372 (tr 1.064) | gnorm 0.26 (max 0.32, clip 0%) | val 1.125* (gap +0.062, best 1.125@145000) | 18,203 tok/s | vram 11.40/11.55G | 0d 18h 03m 34s (eta 0d 10h 38m 13s)
  phys: pde 0.02090 aux 0.0023 th 0.00000 q 0.00953 osc 0.0468 (0.50% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0693 blkK 0.0268 blk|G| 0.0891 fw/fb 0.38x | u_std [0.22..0.80] sat 1 corr 0.038/0.247 | sat z=7 c=3 ema0=4 | c [-0.977  0.903  0.178  0.965 -0.122  0.85   0.092  0.986]
step 146000/230405 (ep 0.63) | lr 1.55e-04 | loss 0.7750 | ce 0.7366 (tr 1.063) | gnorm 0.23 (max 0.31, clip 0%) | val 1.125 (gap +0.063, best 1.125@145000) | 18,181 tok/s | vram 11.40/11.55G | 0d 18h 11m 05s (eta 0d 10h 30m 46s)
  phys: pde 0.01857 aux 0.0016 th 0.00000 q 0.00747 osc 0.0468 (0.48% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0694 blkK 0.0268 blk|G| 0.0897 fw/fb 0.46x | u_std [0.22..0.84] sat 1 corr 0.032/0.140 | sat z=7 c=3 ema0=4 | c [-0.974  0.903  0.175  0.965 -0.12   0.832  0.095  0.986]
step 147000/230405 (ep 0.64) | lr 1.52e-04 | loss 0.7016 | ce 0.7381 (tr 1.065) | gnorm 0.23 (max 0.40, clip 0%) | val 1.123* (gap +0.059, best 1.123@147000) | 18,386 tok/s | vram 11.40/11.55G | 0d 18h 18m 31s (eta 0d 10h 23m 16s)
  phys: pde 0.02266 aux 0.0021 th 0.00000 q 0.00935 osc 0.0467 (0.51% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0696 blkK 0.0267 blk|G| 0.0900 fw/fb 0.54x | u_std [0.26..0.95] sat 1 corr 0.045/0.130 | sat z=7 c=3 ema0=5 | c [-0.971  0.903  0.175  0.965 -0.12   0.811  0.092  0.986]
step 148000/230405 (ep 0.64) | lr 1.49e-04 | loss 0.8264 | ce 0.7372 (tr 1.064) | gnorm 0.24 (max 0.32, clip 0%) | val 1.121* (gap +0.057, best 1.121@148000) | 18,172 tok/s | vram 11.40/11.55G | 0d 18h 26m 01s (eta 0d 10h 15m 49s)
  phys: pde 0.01971 aux 0.0032 th 0.00000 q 0.00854 osc 0.0467 (0.50% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0703 blkK 0.0268 blk|G| 0.0885 fw/fb 0.50x | u_std [0.18..0.93] sat 1 corr 0.039/0.151 | sat z=7 c=3 ema0=4 | c [-0.968  0.901  0.173  0.964 -0.12   0.791  0.093  0.986]
step 149000/230405 (ep 0.65) | lr 1.46e-04 | loss 0.6485 | ce 0.7336 (tr 1.058) | gnorm 0.25 (max 0.31, clip 0%) | val 1.121 (gap +0.063, best 1.121@148000) | 18,143 tok/s | vram 11.40/11.55G | 0d 18h 33m 33s (eta 0d 10h 08m 23s)
  phys: pde 0.02170 aux 0.0024 th 0.00000 q 0.00932 osc 0.0466 (0.51% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0706 blkK 0.0267 blk|G| 0.0892 fw/fb 0.43x | u_std [0.18..0.41] sat 0 corr 0.045/0.169 | sat z=7 c=3 ema0=4 | c [-0.964  0.9    0.176  0.964 -0.124  0.767  0.092  0.986]
step 150000/230405 (ep 0.65) | lr 1.42e-04 | loss 0.7794 | ce 0.7346 (tr 1.060) | gnorm 0.25 (max 0.40, clip 0%) | val 1.122 (gap +0.062, best 1.121@148000) | 18,383 tok/s | vram 11.40/11.55G | 0d 18h 40m 59s (eta 0d 10h 00m 53s)
  phys: pde 0.02415 aux 0.0023 th 0.00000 q 0.01045 osc 0.0466 (0.53% ce) | ode/pers 0.76x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0701 blkK 0.0267 blk|G| 0.0879 fw/fb 0.52x | u_std [0.21..0.89] sat 1 corr 0.039/0.297 | sat z=7 c=3 ema0=3 | c [-0.96   0.9    0.177  0.964 -0.121  0.742  0.091  0.986]
step 151000/230405 (ep 0.66) | lr 1.39e-04 | loss 0.7440 | ce 0.7355 (tr 1.061) | gnorm 0.24 (max 0.34, clip 0%) | val 1.120* (gap +0.059, best 1.120@151000) | 18,315 tok/s | vram 11.40/11.55G | 0d 18h 48m 26s (eta 0d 09h 53m 24s)
  phys: pde 0.01911 aux 0.0016 th 0.00000 q 0.00926 osc 0.0466 (0.48% ce) | ode/pers 0.77x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0701 blkK 0.0267 blk|G| 0.0884 fw/fb 0.47x | u_std [0.25..0.92] sat 1 corr 0.037/0.230 | sat z=7 c=3 ema0=4 | c [-0.957  0.9    0.18   0.964 -0.123  0.718  0.092  0.986]
step 152000/230405 (ep 0.66) | lr 1.36e-04 | loss 0.8345 | ce 0.7346 (tr 1.060) | gnorm 0.28 (max 0.39, clip 0%) | val 1.118* (gap +0.058, best 1.118@152000) | 18,125 tok/s | vram 11.40/11.55G | 0d 18h 55m 58s (eta 0d 09h 45m 57s)
  phys: pde 0.02285 aux 0.0007 th 0.00000 q 0.00840 osc 0.0465 (0.50% ce) | ode/pers 0.76x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0687 blkK 0.0266 blk|G| 0.0866 fw/fb 0.41x | u_std [0.26..0.64] sat 0 corr 0.035/0.152 | sat z=7 c=3 ema0=4 | c [-0.952  0.901  0.183  0.964 -0.122  0.692  0.088  0.986]
step 153000/230405 (ep 0.66) | lr 1.33e-04 | loss 0.6894 | ce 0.7310 (tr 1.055) | gnorm 0.23 (max 0.69, clip 0%) | val 1.117* (gap +0.062, best 1.117@153000) | 18,224 tok/s | vram 11.40/11.55G | 0d 19h 03m 27s (eta 0d 09h 38m 29s)
  phys: pde 0.02219 aux 0.0005 th 0.00000 q 0.00814 osc 0.0466 (0.50% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0691 blkK 0.0266 blk|G| 0.0885 fw/fb 0.45x | u_std [0.26..0.70] sat 0 corr 0.036/0.103 | sat z=7 c=2 ema0=4 | c [-0.949  0.899  0.18   0.964 -0.124  0.667  0.088  0.986]
step 154000/230405 (ep 0.67) | lr 1.30e-04 | loss 0.8004 | ce 0.7325 (tr 1.057) | gnorm 0.26 (max 0.30, clip 0%) | val 1.114* (gap +0.057, best 1.114@154000) | 18,345 tok/s | vram 11.40/11.55G | 0d 19h 10m 54s (eta 0d 09h 31m 00s)
  phys: pde 0.01903 aux 0.0050 th 0.00000 q 0.01068 osc 0.0466 (0.51% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0695 blkK 0.0266 blk|G| 0.0885 fw/fb 0.39x | u_std [0.17..0.33] sat 0 corr 0.041/0.311 | sat z=7 c=2 ema0=4 | c [-0.945  0.898  0.175  0.964 -0.124  0.643  0.086  0.986]
step 155000/230405 (ep 0.67) | lr 1.27e-04 | loss 0.7057 | ce 0.7329 (tr 1.057) | gnorm 0.24 (max 0.31, clip 0%) | val 1.112* (gap +0.054, best 1.112@155000) | 18,214 tok/s | vram 11.40/11.55G | 0d 19h 18m 24s (eta 0d 09h 23m 32s)
  phys: pde 0.02038 aux 0.0015 th 0.00000 q 0.00759 osc 0.0467 (0.49% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0699 blkK 0.0266 blk|G| 0.0877 fw/fb 0.46x | u_std [0.23..0.78] sat 0 corr 0.030/0.115 | sat z=7 c=2 ema0=3 | c [-0.942  0.897  0.179  0.963 -0.126  0.621  0.087  0.986]
step 156000/230405 (ep 0.68) | lr 1.24e-04 | loss 0.7936 | ce 0.7300 (tr 1.053) | gnorm 0.25 (max 0.34, clip 0%) | val 1.110* (gap +0.057, best 1.110@156000) | 18,217 tok/s | vram 11.40/11.55G | 0d 19h 25m 53s (eta 0d 09h 16m 05s)
  phys: pde 0.02005 aux 0.0016 th 0.00000 q 0.00908 osc 0.0468 (0.49% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0701 blkK 0.0265 blk|G| 0.0884 fw/fb 0.48x | u_std [0.23..0.83] sat 1 corr 0.042/0.165 | sat z=7 c=2 ema0=4 | c [-0.938  0.897  0.177  0.963 -0.124  0.597  0.087  0.986]
step 157000/230405 (ep 0.68) | lr 1.21e-04 | loss 0.6970 | ce 0.7324 (tr 1.057) | gnorm 0.24 (max 0.32, clip 0%) | val 1.109* (gap +0.052, best 1.109@157000) | 18,209 tok/s | vram 11.40/11.55G | 0d 19h 33m 23s (eta 0d 09h 08m 37s)
  phys: pde 0.02087 aux 0.0012 th 0.00000 q 0.00712 osc 0.0469 (0.49% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0706 blkK 0.0265 blk|G| 0.0884 fw/fb 0.48x | u_std [0.27..0.91] sat 1 corr 0.029/0.108 | sat z=7 c=2 ema0=4 | c [-0.935  0.897  0.174  0.963 -0.123  0.577  0.085  0.986]
step 158000/230405 (ep 0.69) | lr 1.18e-04 | loss 0.7959 | ce 0.7268 (tr 1.049) | gnorm 0.24 (max 0.33, clip 0%) | val 1.110 (gap +0.061, best 1.109@157000) | 18,344 tok/s | vram 11.40/11.55G | 0d 19h 40m 50s (eta 0d 09h 01m 08s)
  phys: pde 0.02149 aux 0.0025 th 0.00000 q 0.01037 osc 0.0469 (0.52% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0695 blkK 0.0265 blk|G| 0.0881 fw/fb 0.59x | u_std [0.24..0.96] sat 1 corr 0.038/0.258 | sat z=7 c=2 ema0=4 | c [-0.932  0.897  0.173  0.964 -0.123  0.556  0.084  0.986]
step 159000/230405 (ep 0.69) | lr 1.15e-04 | loss 0.7139 | ce 0.7293 (tr 1.052) | gnorm 0.24 (max 0.29, clip 0%) | val 1.109* (gap +0.057, best 1.109@159000) | 18,298 tok/s | vram 11.40/11.55G | 0d 19h 48m 17s (eta 0d 08h 53m 39s)
  phys: pde 0.01879 aux 0.0023 th 0.00000 q 0.00895 osc 0.0470 (0.49% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0697 blkK 0.0264 blk|G| 0.0880 fw/fb 0.42x | u_std [0.21..0.60] sat 0 corr 0.036/0.232 | sat z=7 c=2 ema0=4 | c [-0.929  0.896  0.171  0.963 -0.124  0.533  0.086  0.986]
step 160000/230405 (ep 0.69) | lr 1.12e-04 | loss 0.8011 | ce 0.7309 (tr 1.054) | gnorm 0.25 (max 0.36, clip 0%) | val 1.107* (gap +0.052, best 1.107@160000) | 18,241 tok/s | vram 11.40/11.55G | 0d 19h 55m 47s (eta 0d 08h 46m 11s)
  phys: pde 0.01998 aux 0.0032 th 0.00000 q 0.00861 osc 0.0470 (0.50% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0702 blkK 0.0264 blk|G| 0.0874 fw/fb 0.54x | u_std [0.22..0.92] sat 1 corr 0.041/0.125 | sat z=7 c=2 ema0=4 | c [-0.926  0.895  0.175  0.963 -0.124  0.513  0.084  0.986]
step 161000/230405 (ep 0.70) | lr 1.09e-04 | loss 0.6698 | ce 0.7256 (tr 1.047) | gnorm 0.25 (max 0.37, clip 0%) | val 1.105* (gap +0.058, best 1.105@161000) | 18,111 tok/s | vram 11.40/11.55G | 0d 20h 03m 19s (eta 0d 08h 38m 44s)
  phys: pde 0.02129 aux 0.0020 th 0.00000 q 0.00835 osc 0.0470 (0.51% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0698 blkK 0.0263 blk|G| 0.0883 fw/fb 0.59x | u_std [0.26..0.95] sat 1 corr 0.033/0.184 | sat z=7 c=2 ema0=4 | c [-0.923  0.894  0.178  0.963 -0.124  0.492  0.082  0.986]
step 162000/230405 (ep 0.70) | lr 1.06e-04 | loss 0.7761 | ce 0.7262 (tr 1.048) | gnorm 0.24 (max 0.59, clip 0%) | val 1.104* (gap +0.056, best 1.104@162000) | 18,214 tok/s | vram 11.40/11.55G | 0d 20h 10m 49s (eta 0d 08h 31m 16s)
  phys: pde 0.02123 aux 0.0022 th 0.00000 q 0.01088 osc 0.0470 (0.52% ce) | ode/pers 0.76x | z [0.74..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0707 blkK 0.0263 blk|G| 0.0876 fw/fb 0.54x | u_std [0.22..0.91] sat 1 corr 0.037/0.308 | sat z=7 c=2 ema0=4 | c [-0.92   0.893  0.175  0.963 -0.123  0.471  0.083  0.986]
step 163000/230405 (ep 0.71) | lr 1.03e-04 | loss 0.7041 | ce 0.7229 (tr 1.043) | gnorm 0.26 (max 0.31, clip 0%) | val 1.103* (gap +0.060, best 1.103@163000) | 18,339 tok/s | vram 11.40/11.55G | 0d 20h 18m 15s (eta 0d 08h 23m 47s)
  phys: pde 0.02342 aux 0.0004 th 0.00000 q 0.00998 osc 0.0470 (0.52% ce) | ode/pers 0.77x | z [0.74..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0703 blkK 0.0263 blk|G| 0.0878 fw/fb 0.48x | u_std [0.27..0.79] sat 0 corr 0.049/0.184 | sat z=7 c=2 ema0=4 | c [-0.917  0.893  0.178  0.963 -0.123  0.45   0.081  0.986]
step 164000/230405 (ep 0.71) | lr 1.00e-04 | loss 0.7572 | ce 0.7245 (tr 1.045) | gnorm 0.25 (max 0.37, clip 0%) | val 1.101* (gap +0.056, best 1.101@164000) | 18,176 tok/s | vram 11.40/11.55G | 0d 20h 25m 46s (eta 0d 08h 16m 19s)
  phys: pde 0.02108 aux 0.0017 th 0.00000 q 0.01009 osc 0.0470 (0.51% ce) | ode/pers 0.76x | z [0.74..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0701 blkK 0.0263 blk|G| 0.0866 fw/fb 0.50x | u_std [0.25..0.91] sat 1 corr 0.046/0.227 | sat z=7 c=2 ema0=4 | c [-0.914  0.893  0.178  0.963 -0.123  0.432  0.081  0.986]
step 165000/230405 (ep 0.72) | lr 9.77e-05 | loss 0.7969 | ce 0.7227 (tr 1.043) | gnorm 0.26 (max 0.30, clip 0%) | val 1.099* (gap +0.057, best 1.099@165000) | 18,285 tok/s | vram 11.40/11.55G | 0d 20h 33m 14s (eta 0d 08h 08m 51s)
  phys: pde 0.02044 aux 0.0015 th 0.00000 q 0.00813 osc 0.0470 (0.50% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0709 blkK 0.0263 blk|G| 0.0866 fw/fb 0.40x | u_std [0.24..0.56] sat 0 corr 0.035/0.139 | sat z=7 c=2 ema0=4 | c [-0.911  0.893  0.172  0.963 -0.124  0.412  0.079  0.985]
step 166000/230405 (ep 0.72) | lr 9.49e-05 | loss 0.7068 | ce 0.7220 (tr 1.042) | gnorm 0.26 (max 0.63, clip 0%) | val 1.099* (gap +0.057, best 1.099@166000) | 18,260 tok/s | vram 11.40/11.55G | 0d 20h 40m 43s (eta 0d 08h 01m 22s)
  phys: pde 0.02030 aux 0.0009 th 0.00000 q 0.00785 osc 0.0469 (0.49% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0709 blkK 0.0263 blk|G| 0.0872 fw/fb 0.52x | u_std [0.25..0.71] sat 0 corr 0.037/0.093 | sat z=7 c=2 ema0=4 | c [-0.908  0.892  0.169  0.962 -0.122  0.39   0.077  0.985]
step 167000/230405 (ep 0.72) | lr 9.22e-05 | loss 0.6295 | ce 0.7210 (tr 1.040) | gnorm 0.24 (max 0.37, clip 0%) | val 1.098* (gap +0.057, best 1.098@167000) | 18,235 tok/s | vram 11.40/11.55G | 0d 20h 48m 12s (eta 0d 07h 53m 54s)
  phys: pde 0.01962 aux 0.0016 th 0.00000 q 0.00759 osc 0.0469 (0.49% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0708 blkK 0.0263 blk|G| 0.0864 fw/fb 0.43x | u_std [0.21..0.71] sat 0 corr 0.032/0.119 | sat z=7 c=2 ema0=4 | c [-0.904  0.892  0.171  0.962 -0.125  0.367  0.078  0.985]
step 168000/230405 (ep 0.73) | lr 8.95e-05 | loss 0.7751 | ce 0.7201 (tr 1.039) | gnorm 0.27 (max 0.43, clip 0%) | val 1.096* (gap +0.057, best 1.096@168000) | 18,258 tok/s | vram 11.40/11.55G | 0d 20h 55m 41s (eta 0d 07h 46m 26s)
  phys: pde 0.02041 aux 0.0024 th 0.00000 q 0.00816 osc 0.0469 (0.51% ce) | ode/pers 0.76x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0714 blkK 0.0263 blk|G| 0.0865 fw/fb 0.49x | u_std [0.19..0.74] sat 0 corr 0.036/0.127 | sat z=7 c=2 ema0=4 | c [-0.901  0.893  0.169  0.963 -0.122  0.345  0.076  0.985]
step 169000/230405 (ep 0.73) | lr 8.68e-05 | loss 0.6246 | ce 0.7243 (tr 1.045) | gnorm 0.26 (max 0.45, clip 0%) | val 1.097 (gap +0.052, best 1.096@168000) | 18,331 tok/s | vram 11.40/11.55G | 0d 21h 03m 07s (eta 0d 07h 38m 57s)
  phys: pde 0.02131 aux 0.0006 th 0.00000 q 0.00776 osc 0.0469 (0.50% ce) | ode/pers 0.80x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0717 blkK 0.0262 blk|G| 0.0868 fw/fb 0.46x | u_std [0.25..0.63] sat 0 corr 0.035/0.086 | sat z=7 c=2 ema0=4 | c [-0.898  0.893  0.174  0.963 -0.124  0.327  0.074  0.985]
step 170000/230405 (ep 0.74) | lr 8.42e-05 | loss 0.5896 | ce 0.7219 (tr 1.042) | gnorm 0.25 (max 0.33, clip 0%) | val 1.094* (gap +0.052, best 1.094@170000) | 18,275 tok/s | vram 11.40/11.55G | 0d 21h 10m 36s (eta 0d 07h 31m 28s)
  phys: pde 0.02012 aux 0.0006 th 0.00000 q 0.00829 osc 0.0468 (0.49% ce) | ode/pers 0.78x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0718 blkK 0.0263 blk|G| 0.0857 fw/fb 0.46x | u_std [0.26..0.75] sat 0 corr 0.041/0.110 | sat z=7 c=2 ema0=4 | c [-0.896  0.893  0.176  0.963 -0.123  0.309  0.075  0.985]
step 171000/230405 (ep 0.74) | lr 8.16e-05 | loss 0.6961 | ce 0.7183 (tr 1.036) | gnorm 0.25 (max 0.35, clip 0%) | val 1.095 (gap +0.059, best 1.094@170000) | 18,192 tok/s | vram 11.40/11.55G | 0d 21h 18m 06s (eta 0d 07h 24m 01s)
  phys: pde 0.02048 aux 0.0017 th 0.00000 q 0.00827 osc 0.0468 (0.50% ce) | ode/pers 0.77x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0721 blkK 0.0263 blk|G| 0.0854 fw/fb 0.54x | u_std [0.25..0.90] sat 1 corr 0.034/0.150 | sat z=7 c=2 ema0=4 | c [-0.892  0.892  0.174  0.963 -0.125  0.287  0.073  0.985]
step 172000/230405 (ep 0.75) | lr 7.90e-05 | loss 0.8053 | ce 0.7188 (tr 1.037) | gnorm 0.28 (max 0.35, clip 0%) | val 1.094* (gap +0.057, best 1.094@172000) | 18,309 tok/s | vram 11.40/11.55G | 0d 21h 25m 33s (eta 0d 07h 16m 32s)
  phys: pde 0.02212 aux 0.0017 th 0.00000 q 0.00830 osc 0.0467 (0.51% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0722 blkK 0.0263 blk|G| 0.0867 fw/fb 0.40x | u_std [0.23..0.52] sat 0 corr 0.032/0.137 | sat z=7 c=2 ema0=4 | c [-0.887  0.89   0.155  0.962 -0.125  0.258  0.061  0.985]
step 173000/230405 (ep 0.75) | lr 7.65e-05 | loss 0.8871 | ce 0.7182 (tr 1.036) | gnorm 0.28 (max 0.30, clip 0%) | val 1.093* (gap +0.057, best 1.093@173000) | 18,232 tok/s | vram 11.40/11.55G | 0d 21h 33m 03s (eta 0d 07h 09m 04s)
  phys: pde 0.02422 aux 0.0018 th 0.00000 q 0.00724 osc 0.0468 (0.53% ce) | ode/pers 0.79x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0724 blkK 0.0263 blk|G| 0.0854 fw/fb 0.36x | u_std [0.23..0.53] sat 0 corr 0.029/0.092 | sat z=7 c=2 ema0=4 | c [-0.882  0.889  0.148  0.962 -0.125  0.228  0.062  0.985]
step 174000/230405 (ep 0.76) | lr 7.40e-05 | loss 0.6325 | ce 0.7127 (tr 1.028) | gnorm 0.25 (max 0.38, clip 0%) | val 1.091* (gap +0.063, best 1.091@174000) | 18,230 tok/s | vram 11.40/11.55G | 0d 21h 40m 32s (eta 0d 07h 01m 35s)
  phys: pde 0.02534 aux 0.0066 th 0.00000 q 0.00960 osc 0.0468 (0.58% ce) | ode/pers 0.87x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0729 blkK 0.0262 blk|G| 0.0849 fw/fb 0.36x | u_std [0.08..0.38] sat 0 corr 0.035/0.180 | sat z=7 c=2 ema0=4 | c [-0.894  0.884  0.179  0.961 -0.124  0.278  0.129  0.985]
step 175000/230405 (ep 0.76) | lr 7.15e-05 | loss 0.7244 | ce 0.7153 (tr 1.032) | gnorm 0.26 (max 0.30, clip 0%) | val 1.091* (gap +0.059, best 1.091@175000) | 18,213 tok/s | vram 11.40/11.55G | 0d 21h 48m 02s (eta 0d 06h 54m 07s)
  phys: pde 0.02635 aux 0.0008 th 0.00000 q 0.00866 osc 0.0467 (0.54% ce) | ode/pers 0.89x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0727 blkK 0.0261 blk|G| 0.0847 fw/fb 0.30x | u_std [0.25..0.53] sat 0 corr 0.035/0.140 | sat z=7 c=2 ema0=4 | c [-0.907  0.878  0.181  0.96  -0.124  0.342  0.155  0.985]
step 176000/230405 (ep 0.76) | lr 6.91e-05 | loss 0.6424 | ce 0.7147 (tr 1.031) | gnorm 0.26 (max 0.32, clip 0%) | val 1.088* (gap +0.057, best 1.088@176000) | 18,277 tok/s | vram 11.40/11.55G | 0d 21h 55m 30s (eta 0d 06h 46m 39s)
  phys: pde 0.02103 aux 0.0103 th 0.00000 q 0.00775 osc 0.0467 (0.57% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0260 blk|G| 0.0844 fw/fb 0.26x | u_std [0.06..0.42] sat 0 corr 0.030/0.094 | sat z=7 c=2 ema0=4 | c [-0.918  0.876  0.18   0.96  -0.123  0.403  0.171  0.985]
step 177000/230405 (ep 0.77) | lr 6.67e-05 | loss 0.7115 | ce 0.7137 (tr 1.030) | gnorm 0.29 (max 0.43, clip 0%) | val 1.087* (gap +0.058, best 1.087@177000) | 18,299 tok/s | vram 11.40/11.55G | 0d 22h 02m 58s (eta 0d 06h 39m 10s)
  phys: pde 0.02267 aux 0.0007 th 0.00000 q 0.00866 osc 0.0467 (0.51% ce) | ode/pers 0.86x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0722 blkK 0.0261 blk|G| 0.0838 fw/fb 0.24x | u_std [0.26..0.87] sat 1 corr 0.043/0.101 | sat z=7 c=2 ema0=4 | c [-0.926  0.874  0.18   0.96  -0.124  0.452  0.188  0.985]
step 178000/230405 (ep 0.77) | lr 6.43e-05 | loss 0.7429 | ce 0.7172 (tr 1.035) | gnorm 0.26 (max 0.48, clip 0%) | val 1.087* (gap +0.052, best 1.087@178000) | 18,233 tok/s | vram 11.40/11.55G | 0d 22h 10m 27s (eta 0d 06h 31m 42s)
  phys: pde 0.02195 aux 0.0016 th 0.00000 q 0.01023 osc 0.0466 (0.52% ce) | ode/pers 0.86x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0726 blkK 0.0261 blk|G| 0.0841 fw/fb 0.25x | u_std [0.23..0.77] sat 0 corr 0.044/0.193 | sat z=7 c=2 ema0=4 | c [-0.933  0.874  0.184  0.96  -0.123  0.495  0.202  0.985]
step 179000/230405 (ep 0.78) | lr 6.20e-05 | loss 0.7770 | ce 0.7120 (tr 1.027) | gnorm 0.27 (max 0.34, clip 0%) | val 1.086* (gap +0.058, best 1.086@179000) | 18,193 tok/s | vram 11.40/11.55G | 0d 22h 17m 57s (eta 0d 06h 24m 14s)
  phys: pde 0.02244 aux 0.0017 th 0.00000 q 0.00898 osc 0.0466 (0.52% ce) | ode/pers 0.87x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0723 blkK 0.0261 blk|G| 0.0830 fw/fb 0.24x | u_std [0.22..0.84] sat 1 corr 0.042/0.187 | sat z=7 c=2 ema0=4 | c [-0.94   0.873  0.187  0.96  -0.123  0.534  0.208  0.985]
step 180000/230405 (ep 0.78) | lr 5.97e-05 | loss 0.6603 | ce 0.7100 (tr 1.024) | gnorm 0.27 (max 0.32, clip 0%) | val 1.085* (gap +0.061, best 1.085@180000) | 18,204 tok/s | vram 11.40/11.55G | 0d 22h 25m 27s (eta 0d 06h 16m 46s)
  phys: pde 0.02331 aux 0.0022 th 0.00000 q 0.01408 osc 0.0466 (0.55% ce) | ode/pers 0.84x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0722 blkK 0.0261 blk|G| 0.0826 fw/fb 0.25x | u_std [0.22..0.93] sat 1 corr 0.047/0.396 | sat z=7 c=2 ema0=4 | c [-0.945  0.874  0.19   0.96  -0.122  0.569  0.215  0.985]
step 181000/230405 (ep 0.79) | lr 5.75e-05 | loss 0.7251 | ce 0.7121 (tr 1.027) | gnorm 0.26 (max 0.31, clip 0%) | val 1.084* (gap +0.056, best 1.084@181000) | 18,223 tok/s | vram 11.40/11.55G | 0d 22h 32m 57s (eta 0d 06h 09m 18s)
  phys: pde 0.01874 aux 0.0055 th 0.00000 q 0.01092 osc 0.0466 (0.53% ce) | ode/pers 0.81x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0724 blkK 0.0260 blk|G| 0.0837 fw/fb 0.24x | u_std [0.15..0.62] sat 0 corr 0.037/0.336 | sat z=7 c=2 ema0=4 | c [-0.95   0.874  0.192  0.96  -0.121  0.601  0.219  0.985]
step 182000/230405 (ep 0.79) | lr 5.52e-05 | loss 0.6716 | ce 0.7104 (tr 1.025) | gnorm 0.27 (max 0.32, clip 0%) | val 1.083* (gap +0.058, best 1.083@182000) | 18,279 tok/s | vram 11.40/11.55G | 0d 22h 40m 25s (eta 0d 06h 01m 49s)
  phys: pde 0.02382 aux 0.0009 th 0.00000 q 0.00920 osc 0.0466 (0.53% ce) | ode/pers 0.83x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0722 blkK 0.0260 blk|G| 0.0831 fw/fb 0.24x | u_std [0.25..0.76] sat 0 corr 0.037/0.211 | sat z=7 c=3 ema0=4 | c [-0.954  0.874  0.197  0.96  -0.122  0.63   0.223  0.985]
step 183000/230405 (ep 0.79) | lr 5.31e-05 | loss 0.7779 | ce 0.7114 (tr 1.026) | gnorm 0.26 (max 0.49, clip 0%) | val 1.082* (gap +0.056, best 1.082@183000) | 18,190 tok/s | vram 11.40/11.55G | 0d 22h 47m 55s (eta 0d 05h 54m 21s)
  phys: pde 0.01931 aux 0.0025 th 0.00000 q 0.00784 osc 0.0466 (0.50% ce) | ode/pers 0.82x | z [0.75..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0726 blkK 0.0260 blk|G| 0.0832 fw/fb 0.24x | u_std [0.19..0.85] sat 1 corr 0.030/0.167 | sat z=7 c=3 ema0=4 | c [-0.958  0.875  0.198  0.961 -0.123  0.657  0.228  0.985]
step 184000/230405 (ep 0.80) | lr 5.09e-05 | loss 0.7003 | ce 0.7093 (tr 1.023) | gnorm 0.26 (max 1.17, clip 0%) | val 1.082 (gap +0.059, best 1.082@183000) | 18,183 tok/s | vram 11.40/11.55G | 0d 22h 55m 26s (eta 0d 05h 46m 53s)
  phys: pde 0.02068 aux 0.0047 th 0.00000 q 0.00722 osc 0.0466 (0.53% ce) | ode/pers 0.88x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0728 blkK 0.0260 blk|G| 0.0832 fw/fb 0.25x | u_std [0.18..0.95] sat 1 corr 0.027/0.132 | sat z=7 c=3 ema0=4 | c [-0.961  0.876  0.2    0.961 -0.122  0.68   0.23   0.985]
step 185000/230405 (ep 0.80) | lr 4.88e-05 | loss 0.7989 | ce 0.7068 (tr 1.020) | gnorm 0.28 (max 0.32, clip 0%) | val 1.080* (gap +0.060, best 1.080@185000) | 18,366 tok/s | vram 11.40/11.55G | 0d 23h 02m 52s (eta 0d 05h 39m 24s)
  phys: pde 0.02240 aux 0.0041 th 0.00000 q 0.01047 osc 0.0466 (0.55% ce) | ode/pers 0.87x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0730 blkK 0.0260 blk|G| 0.0828 fw/fb 0.23x | u_std [0.22..0.98] sat 1 corr 0.047/0.258 | sat z=7 c=3 ema0=4 | c [-0.964  0.877  0.202  0.961 -0.124  0.702  0.232  0.985]
step 186000/230405 (ep 0.81) | lr 4.68e-05 | loss 0.6608 | ce 0.7055 (tr 1.018) | gnorm 0.26 (max 0.33, clip 0%) | val 1.079* (gap +0.061, best 1.079@186000) | 18,224 tok/s | vram 11.40/11.55G | 0d 23h 10m 22s (eta 0d 05h 31m 56s)
  phys: pde 0.02279 aux 0.0007 th 0.00000 q 0.00876 osc 0.0465 (0.52% ce) | ode/pers 0.85x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0729 blkK 0.0261 blk|G| 0.0831 fw/fb 0.24x | u_std [0.25..0.84] sat 1 corr 0.043/0.116 | sat z=7 c=3 ema0=4 | c [-0.966  0.878  0.205  0.961 -0.122  0.721  0.233  0.985]
step 187000/230405 (ep 0.81) | lr 4.48e-05 | loss 0.7166 | ce 0.7082 (tr 1.022) | gnorm 0.28 (max 0.32, clip 0%) | val 1.078* (gap +0.056, best 1.078@187000) | 18,235 tok/s | vram 11.40/11.55G | 0d 23h 17m 51s (eta 0d 05h 24m 27s)
  phys: pde 0.01940 aux 0.0008 th 0.00000 q 0.00826 osc 0.0466 (0.49% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0729 blkK 0.0260 blk|G| 0.0828 fw/fb 0.25x | u_std [0.25..0.68] sat 0 corr 0.040/0.132 | sat z=7 c=3 ema0=4 | c [-0.969  0.879  0.206  0.961 -0.124  0.738  0.235  0.985]
step 188000/230405 (ep 0.82) | lr 4.28e-05 | loss 0.6062 | ce 0.7082 (tr 1.022) | gnorm 0.26 (max 0.54, clip 0%) | val 1.078 (gap +0.057, best 1.078@187000) | 18,210 tok/s | vram 11.40/11.55G | 0d 23h 25m 21s (eta 0d 05h 16m 59s)
  phys: pde 0.02105 aux 0.0019 th 0.00000 q 0.01193 osc 0.0465 (0.52% ce) | ode/pers 0.81x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0730 blkK 0.0260 blk|G| 0.0825 fw/fb 0.24x | u_std [0.19..0.66] sat 0 corr 0.047/0.318 | sat z=7 c=3 ema0=4 | c [-0.971  0.879  0.207  0.962 -0.124  0.754  0.236  0.985]
step 189000/230405 (ep 0.82) | lr 4.08e-05 | loss 0.7332 | ce 0.7070 (tr 1.020) | gnorm 0.33 (max 2.85, clip 0%) | val 1.078 (gap +0.058, best 1.078@187000) | 18,309 tok/s | vram 11.40/11.55G | 0d 23h 32m 48s (eta 0d 05h 09m 30s)
  phys: pde 0.01866 aux 0.0013 th 0.00000 q 0.01023 osc 0.0465 (0.50% ce) | ode/pers 0.87x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0730 blkK 0.0260 blk|G| 0.0828 fw/fb 0.25x | u_std [0.23..0.66] sat 0 corr 0.047/0.184 | sat z=7 c=3 ema0=4 | c [-0.973  0.879  0.209  0.962 -0.124  0.768  0.237  0.985]
step 190000/230405 (ep 0.82) | lr 3.89e-05 | loss 0.7052 | ce 0.7050 (tr 1.017) | gnorm 0.28 (max 0.33, clip 0%) | val 1.077* (gap +0.060, best 1.077@190000) | 18,373 tok/s | vram 11.40/11.55G | 0d 23h 40m 14s (eta 0d 05h 02m 01s)
  phys: pde 0.02030 aux 0.0023 th 0.00000 q 0.00903 osc 0.0465 (0.52% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0731 blkK 0.0260 blk|G| 0.0826 fw/fb 0.25x | u_std [0.21..0.90] sat 1 corr 0.038/0.168 | sat z=7 c=3 ema0=4 | c [-0.974  0.88   0.212  0.962 -0.124  0.781  0.238  0.985]
step 191000/230405 (ep 0.83) | lr 3.71e-05 | loss 0.6412 | ce 0.7013 (tr 1.012) | gnorm 0.27 (max 0.42, clip 0%) | val 1.076* (gap +0.064, best 1.076@191000) | 18,205 tok/s | vram 11.40/11.55G | 0d 23h 47m 44s (eta 0d 04h 54m 33s)
  phys: pde 0.01833 aux 0.0046 th 0.00000 q 0.00795 osc 0.0465 (0.52% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0733 blkK 0.0260 blk|G| 0.0829 fw/fb 0.28x | u_std [0.12..0.86] sat 1 corr 0.030/0.159 | sat z=7 c=3 ema0=4 | c [-0.976  0.881  0.213  0.962 -0.123  0.793  0.239  0.985]
step 192000/230405 (ep 0.83) | lr 3.53e-05 | loss 0.5868 | ce 0.7064 (tr 1.019) | gnorm 0.25 (max 0.67, clip 0%) | val 1.075* (gap +0.055, best 1.075@192000) | 18,251 tok/s | vram 11.40/11.55G | 0d 23h 55m 13s (eta 0d 04h 47m 05s)
  phys: pde 0.01961 aux 0.0007 th 0.00000 q 0.00775 osc 0.0465 (0.49% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0733 blkK 0.0260 blk|G| 0.0830 fw/fb 0.26x | u_std [0.26..0.85] sat 1 corr 0.030/0.105 | sat z=7 c=3 ema0=4 | c [-0.977  0.881  0.214  0.962 -0.122  0.803  0.239  0.985]
step 193000/230405 (ep 0.84) | lr 3.35e-05 | loss 0.7066 | ce 0.7046 (tr 1.017) | gnorm 0.26 (max 0.32, clip 0%) | val 1.075* (gap +0.058, best 1.075@193000) | 18,286 tok/s | vram 11.40/11.55G | 1d 00h 02m 41s (eta 0d 04h 39m 36s)
  phys: pde 0.02562 aux 0.0030 th 0.00000 q 0.01783 osc 0.0465 (0.58% ce) | ode/pers 0.90x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0734 blkK 0.0260 blk|G| 0.0832 fw/fb 0.24x | u_std [0.24..0.97] sat 1 corr 0.059/0.450 | sat z=7 c=3 ema0=4 | c [-0.978  0.882  0.214  0.962 -0.123  0.813  0.239  0.985]
step 194000/230405 (ep 0.84) | lr 3.18e-05 | loss 0.6278 | ce 0.7030 (tr 1.014) | gnorm 0.25 (max 0.44, clip 0%) | val 1.075* (gap +0.060, best 1.075@194000) | 18,146 tok/s | vram 11.40/11.55G | 1d 00h 10m 12s (eta 0d 04h 32m 08s)
  phys: pde 0.01897 aux 0.0009 th 0.00000 q 0.01008 osc 0.0466 (0.50% ce) | ode/pers 0.87x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0732 blkK 0.0260 blk|G| 0.0830 fw/fb 0.27x | u_std [0.26..0.85] sat 1 corr 0.048/0.187 | sat z=7 c=3 ema0=4 | c [-0.979  0.882  0.215  0.962 -0.123  0.822  0.24   0.985]
step 195000/230405 (ep 0.85) | lr 3.01e-05 | loss 0.8303 | ce 0.7082 (tr 1.022) | gnorm 0.28 (max 0.31, clip 0%) | val 1.073* (gap +0.051, best 1.073@195000) | 18,265 tok/s | vram 11.40/11.55G | 1d 00h 17m 41s (eta 0d 04h 24m 40s)
  phys: pde 0.02215 aux 0.0024 th 0.00000 q 0.00810 osc 0.0466 (0.53% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0732 blkK 0.0260 blk|G| 0.0828 fw/fb 0.26x | u_std [0.22..0.89] sat 1 corr 0.035/0.185 | sat z=7 c=3 ema0=4 | c [-0.98   0.883  0.217  0.962 -0.123  0.829  0.24   0.985]
step 196000/230405 (ep 0.85) | lr 2.84e-05 | loss 0.7550 | ce 0.6981 (tr 1.007) | gnorm 0.28 (max 0.33, clip 0%) | val 1.072* (gap +0.065, best 1.072@196000) | 18,292 tok/s | vram 11.40/11.55G | 1d 00h 25m 09s (eta 0d 04h 17m 11s)
  phys: pde 0.01816 aux 0.0021 th 0.00000 q 0.01170 osc 0.0466 (0.51% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0732 blkK 0.0260 blk|G| 0.0826 fw/fb 0.28x | u_std [0.23..0.86] sat 1 corr 0.044/0.280 | sat z=7 c=3 ema0=4 | c [-0.981  0.883  0.217  0.962 -0.123  0.836  0.24   0.985]
step 197000/230405 (ep 0.86) | lr 2.68e-05 | loss 0.6712 | ce 0.6989 (tr 1.008) | gnorm 0.26 (max 0.32, clip 0%) | val 1.071* (gap +0.062, best 1.071@197000) | 18,143 tok/s | vram 11.40/11.55G | 1d 00h 32m 40s (eta 0d 04h 09m 43s)
  phys: pde 0.01928 aux 0.0014 th 0.00000 q 0.00939 osc 0.0466 (0.51% ce) | ode/pers 0.81x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0729 blkK 0.0260 blk|G| 0.0827 fw/fb 0.28x | u_std [0.23..0.85] sat 1 corr 0.039/0.221 | sat z=7 c=3 ema0=4 | c [-0.982  0.883  0.218  0.962 -0.123  0.843  0.241  0.985]
step 198000/230405 (ep 0.86) | lr 2.53e-05 | loss 0.6731 | ce 0.7016 (tr 1.012) | gnorm 0.27 (max 0.32, clip 0%) | val 1.070* (gap +0.058, best 1.070@198000) | 18,199 tok/s | vram 11.40/11.55G | 1d 00h 40m 10s (eta 0d 04h 02m 15s)
  phys: pde 0.01900 aux 0.0061 th 0.00000 q 0.00810 osc 0.0466 (0.53% ce) | ode/pers 0.90x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0730 blkK 0.0260 blk|G| 0.0827 fw/fb 0.26x | u_std [0.16..0.96] sat 1 corr 0.032/0.124 | sat z=7 c=3 ema0=4 | c [-0.982  0.883  0.219  0.962 -0.124  0.848  0.241  0.985]
step 199000/230405 (ep 0.86) | lr 2.38e-05 | loss 0.6915 | ce 0.7014 (tr 1.012) | gnorm 0.25 (max 1.35, clip 0%) | val 1.070* (gap +0.058, best 1.070@199000) | 18,244 tok/s | vram 11.40/11.55G | 1d 00h 47m 39s (eta 0d 03h 54m 46s)
  phys: pde 0.01955 aux 0.0016 th 0.00000 q 0.00780 osc 0.0466 (0.50% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0731 blkK 0.0260 blk|G| 0.0825 fw/fb 0.30x | u_std [0.21..0.65] sat 0 corr 0.035/0.110 | sat z=7 c=3 ema0=4 | c [-0.983  0.884  0.221  0.962 -0.124  0.853  0.241  0.985]
step 200000/230405 (ep 0.87) | lr 2.23e-05 | loss 0.7273 | ce 0.7028 (tr 1.014) | gnorm 0.26 (max 0.46, clip 0%) | val 1.069* (gap +0.055, best 1.069@200000) | 18,175 tok/s | vram 11.40/11.55G | 1d 00h 55m 10s (eta 0d 03h 47m 18s)
  phys: pde 0.02010 aux 0.0022 th 0.00000 q 0.00941 osc 0.0466 (0.52% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0729 blkK 0.0259 blk|G| 0.0823 fw/fb 0.24x | u_std [0.26..0.95] sat 1 corr 0.041/0.191 | sat z=7 c=3 ema0=4 | c [-0.983  0.884  0.221  0.962 -0.124  0.858  0.241  0.985]
step 201000/230405 (ep 0.87) | lr 2.09e-05 | loss 0.8354 | ce 0.6982 (tr 1.007) | gnorm 0.27 (max 0.33, clip 0%) | val 1.069* (gap +0.061, best 1.069@201000) | 18,307 tok/s | vram 11.40/11.55G | 1d 01h 02m 37s (eta 0d 03h 39m 49s)
  phys: pde 0.02052 aux 0.0046 th 0.00000 q 0.01039 osc 0.0466 (0.54% ce) | ode/pers 0.79x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0729 blkK 0.0260 blk|G| 0.0822 fw/fb 0.31x | u_std [0.16..0.67] sat 0 corr 0.049/0.172 | sat z=7 c=3 ema0=4 | c [-0.984  0.884  0.221  0.962 -0.124  0.862  0.241  0.985]
step 202000/230405 (ep 0.88) | lr 1.95e-05 | loss 0.7057 | ce 0.7012 (tr 1.012) | gnorm 0.27 (max 0.32, clip 0%) | val 1.068* (gap +0.057, best 1.068@202000) | 18,202 tok/s | vram 11.40/11.55G | 1d 01h 10m 08s (eta 0d 03h 32m 21s)
  phys: pde 0.01875 aux 0.0011 th 0.00000 q 0.00920 osc 0.0466 (0.50% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0728 blkK 0.0259 blk|G| 0.0823 fw/fb 0.28x | u_std [0.26..0.87] sat 1 corr 0.043/0.154 | sat z=7 c=3 ema0=4 | c [-0.984  0.885  0.221  0.962 -0.124  0.866  0.24   0.985]
step 203000/230405 (ep 0.88) | lr 1.82e-05 | loss 0.7265 | ce 0.7008 (tr 1.011) | gnorm 0.28 (max 0.38, clip 0%) | val 1.068 (gap +0.057, best 1.068@202000) | 18,293 tok/s | vram 11.40/11.55G | 1d 01h 17m 35s (eta 0d 03h 24m 52s)
  phys: pde 0.01826 aux 0.0034 th 0.00000 q 0.01073 osc 0.0466 (0.52% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0728 blkK 0.0259 blk|G| 0.0820 fw/fb 0.29x | u_std [0.16..0.87] sat 1 corr 0.039/0.315 | sat z=7 c=3 ema0=4 | c [-0.985  0.885  0.221  0.962 -0.124  0.869  0.24   0.985]
step 204000/230405 (ep 0.89) | lr 1.69e-05 | loss 0.7302 | ce 0.6991 (tr 1.009) | gnorm 0.28 (max 0.33, clip 0%) | val 1.068* (gap +0.059, best 1.068@204000) | 18,350 tok/s | vram 11.40/11.55G | 1d 01h 25m 02s (eta 0d 03h 17m 24s)
  phys: pde 0.01959 aux 0.0025 th 0.00000 q 0.01130 osc 0.0466 (0.52% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0727 blkK 0.0259 blk|G| 0.0821 fw/fb 0.28x | u_std [0.27..0.98] sat 1 corr 0.041/0.291 | sat z=7 c=3 ema0=4 | c [-0.985  0.885  0.221  0.962 -0.124  0.872  0.24   0.985]
step 205000/230405 (ep 0.89) | lr 1.56e-05 | loss 0.6964 | ce 0.7006 (tr 1.011) | gnorm 0.28 (max 0.34, clip 0%) | val 1.067* (gap +0.057, best 1.067@205000) | 18,282 tok/s | vram 11.40/11.55G | 1d 01h 32m 30s (eta 0d 03h 09m 55s)
  phys: pde 0.01829 aux 0.0038 th 0.00000 q 0.01688 osc 0.0466 (0.54% ce) | ode/pers 0.85x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0727 blkK 0.0259 blk|G| 0.0818 fw/fb 0.31x | u_std [0.15..0.66] sat 0 corr 0.054/0.502 | sat z=7 c=3 ema0=4 | c [-0.985  0.886  0.223  0.962 -0.124  0.875  0.24   0.985]
step 206000/230405 (ep 0.89) | lr 1.45e-05 | loss 0.7774 | ce 0.6986 (tr 1.008) | gnorm 0.29 (max 0.39, clip 0%) | val 1.067* (gap +0.059, best 1.067@206000) | 18,138 tok/s | vram 11.40/11.55G | 1d 01h 40m 02s (eta 0d 03h 02m 27s)
  phys: pde 0.02152 aux 0.0016 th 0.00000 q 0.01013 osc 0.0466 (0.53% ce) | ode/pers 0.84x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0726 blkK 0.0259 blk|G| 0.0818 fw/fb 0.30x | u_std [0.26..0.92] sat 1 corr 0.040/0.265 | sat z=7 c=3 ema0=4 | c [-0.985  0.886  0.223  0.962 -0.124  0.877  0.239  0.985]
step 207000/230405 (ep 0.90) | lr 1.33e-05 | loss 0.7242 | ce 0.7018 (tr 1.012) | gnorm 0.27 (max 0.33, clip 0%) | val 1.066* (gap +0.053, best 1.066@207000) | 18,193 tok/s | vram 11.40/11.55G | 1d 01h 47m 32s (eta 0d 02h 54m 59s)
  phys: pde 0.02236 aux 0.0014 th 0.00000 q 0.00858 osc 0.0466 (0.53% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0726 blkK 0.0259 blk|G| 0.0815 fw/fb 0.26x | u_std [0.24..0.88] sat 1 corr 0.038/0.134 | sat z=7 c=3 ema0=4 | c [-0.986  0.886  0.223  0.962 -0.124  0.879  0.239  0.985]
step 208000/230405 (ep 0.90) | lr 1.22e-05 | loss 0.8219 | ce 0.6976 (tr 1.006) | gnorm 0.29 (max 0.32, clip 0%) | val 1.066 (gap +0.059, best 1.066@207000) | 18,294 tok/s | vram 11.40/11.55G | 1d 01h 55m 00s (eta 0d 02h 47m 30s)
  phys: pde 0.02112 aux 0.0032 th 0.00000 q 0.00941 osc 0.0466 (0.54% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0724 blkK 0.0259 blk|G| 0.0816 fw/fb 0.29x | u_std [0.17..0.87] sat 1 corr 0.037/0.222 | sat z=7 c=3 ema0=4 | c [-0.986  0.886  0.224  0.962 -0.124  0.881  0.238  0.985]
step 209000/230405 (ep 0.91) | lr 1.11e-05 | loss 0.6813 | ce 0.6979 (tr 1.007) | gnorm 0.28 (max 0.39, clip 0%) | val 1.065* (gap +0.058, best 1.065@209000) | 18,367 tok/s | vram 11.40/11.55G | 1d 02h 02m 26s (eta 0d 02h 40m 01s)
  phys: pde 0.01929 aux 0.0013 th 0.00000 q 0.00824 osc 0.0466 (0.50% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.33x | u_std [0.24..0.54] sat 0 corr 0.037/0.136 | sat z=7 c=3 ema0=4 | c [-0.986  0.886  0.224  0.962 -0.123  0.883  0.238  0.985]
step 210000/230405 (ep 0.91) | lr 1.01e-05 | loss 0.7009 | ce 0.6959 (tr 1.004) | gnorm 0.29 (max 0.34, clip 0%) | val 1.065* (gap +0.061, best 1.065@210000) | 18,195 tok/s | vram 11.40/11.55G | 1d 02h 09m 56s (eta 0d 02h 32m 33s)
  phys: pde 0.01890 aux 0.0017 th 0.00000 q 0.01169 osc 0.0466 (0.52% ce) | ode/pers 0.85x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0816 fw/fb 0.31x | u_std [0.24..0.87] sat 1 corr 0.053/0.221 | sat z=7 c=3 ema0=4 | c [-0.986  0.886  0.224  0.962 -0.124  0.884  0.237  0.985]
step 211000/230405 (ep 0.92) | lr 9.17e-06 | loss 0.6258 | ce 0.6946 (tr 1.002) | gnorm 0.26 (max 0.32, clip 0%) | val 1.064* (gap +0.062, best 1.064@211000) | 18,255 tok/s | vram 11.40/11.55G | 1d 02h 17m 25s (eta 0d 02h 25m 04s)
  phys: pde 0.02066 aux 0.0031 th 0.00000 q 0.01070 osc 0.0466 (0.54% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0724 blkK 0.0259 blk|G| 0.0816 fw/fb 0.31x | u_std [0.19..0.92] sat 1 corr 0.050/0.169 | sat z=7 c=3 ema0=4 | c [-0.986  0.887  0.224  0.963 -0.123  0.885  0.237  0.985]
step 212000/230405 (ep 0.92) | lr 8.25e-06 | loss 0.7859 | ce 0.6963 (tr 1.005) | gnorm 0.29 (max 0.42, clip 0%) | val 1.064* (gap +0.060, best 1.064@212000) | 18,305 tok/s | vram 11.40/11.55G | 1d 02h 24m 52s (eta 0d 02h 17m 36s)
  phys: pde 0.01913 aux 0.0014 th 0.00000 q 0.00791 osc 0.0466 (0.50% ce) | ode/pers 0.78x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.33x | u_std [0.23..0.68] sat 0 corr 0.034/0.104 | sat z=7 c=3 ema0=4 | c [-0.986  0.887  0.224  0.963 -0.123  0.887  0.237  0.985]
step 213000/230405 (ep 0.92) | lr 7.38e-06 | loss 0.6376 | ce 0.6986 (tr 1.008) | gnorm 0.27 (max 0.34, clip 0%) | val 1.064* (gap +0.056, best 1.064@213000) | 18,242 tok/s | vram 11.40/11.55G | 1d 02h 32m 21s (eta 0d 02h 10m 07s)
  phys: pde 0.01873 aux 0.0055 th 0.00000 q 0.01064 osc 0.0466 (0.54% ce) | ode/pers 0.82x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.36x | u_std [0.13..0.95] sat 1 corr 0.044/0.268 | sat z=7 c=3 ema0=4 | c [-0.986  0.887  0.224  0.963 -0.124  0.888  0.237  0.985]
step 214000/230405 (ep 0.93) | lr 6.56e-06 | loss 0.6143 | ce 0.6948 (tr 1.002) | gnorm 0.26 (max 0.32, clip 0%) | val 1.064* (gap +0.061, best 1.064@214000) | 18,213 tok/s | vram 11.40/11.55G | 1d 02h 39m 51s (eta 0d 02h 02m 39s)
  phys: pde 0.01913 aux 0.0035 th 0.00000 q 0.01060 osc 0.0466 (0.53% ce) | ode/pers 0.85x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.26x | u_std [0.23..0.99] sat 1 corr 0.047/0.254 | sat z=7 c=3 ema0=4 | c [-0.986  0.887  0.224  0.962 -0.124  0.889  0.236  0.985]
step 215000/230405 (ep 0.93) | lr 5.79e-06 | loss 0.5908 | ce 0.6986 (tr 1.008) | gnorm 0.27 (max 0.35, clip 0%) | val 1.063* (gap +0.055, best 1.063@215000) | 18,142 tok/s | vram 11.40/11.55G | 1d 02h 47m 23s (eta 0d 01h 55m 10s)
  phys: pde 0.01795 aux 0.0092 th 0.00000 q 0.01402 osc 0.0466 (0.57% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0818 fw/fb 0.39x | u_std [0.12..0.40] sat 0 corr 0.052/0.416 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.889  0.236  0.985]
step 216000/230405 (ep 0.94) | lr 5.07e-06 | loss 0.8376 | ce 0.6960 (tr 1.004) | gnorm 0.30 (max 0.33, clip 0%) | val 1.063 (gap +0.059, best 1.063@215000) | 18,285 tok/s | vram 11.40/11.55G | 1d 02h 54m 51s (eta 0d 01h 47m 42s)
  phys: pde 0.02435 aux 0.0018 th 0.00000 q 0.01051 osc 0.0466 (0.55% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.33x | u_std [0.23..0.84] sat 1 corr 0.041/0.245 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.89   0.236  0.985]
step 217000/230405 (ep 0.94) | lr 4.39e-06 | loss 0.7773 | ce 0.6967 (tr 1.005) | gnorm 0.29 (max 0.40, clip 0%) | val 1.063* (gap +0.058, best 1.063@217000) | 18,323 tok/s | vram 11.40/11.55G | 1d 03h 02m 18s (eta 0d 01h 40m 13s)
  phys: pde 0.02065 aux 0.0038 th 0.00000 q 0.01515 osc 0.0466 (0.55% ce) | ode/pers 0.89x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.29x | u_std [0.24..0.99] sat 1 corr 0.055/0.426 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.891  0.236  0.985]
step 218000/230405 (ep 0.95) | lr 3.76e-06 | loss 0.6927 | ce 0.6963 (tr 1.005) | gnorm 0.26 (max 0.35, clip 0%) | val 1.062* (gap +0.058, best 1.062@218000) | 18,233 tok/s | vram 11.40/11.55G | 1d 03h 09m 47s (eta 0d 01h 32m 44s)
  phys: pde 0.01768 aux 0.0023 th 0.00000 q 0.00966 osc 0.0466 (0.51% ce) | ode/pers 0.84x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.34x | u_std [0.26..0.94] sat 1 corr 0.040/0.217 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.891  0.236  0.985]
step 219000/230405 (ep 0.95) | lr 3.18e-06 | loss 0.6822 | ce 0.6982 (tr 1.007) | gnorm 0.28 (max 0.37, clip 0%) | val 1.062 (gap +0.055, best 1.062@218000) | 18,280 tok/s | vram 11.40/11.55G | 1d 03h 17m 15s (eta 0d 01h 25m 16s)
  phys: pde 0.01825 aux 0.0008 th 0.00000 q 0.00907 osc 0.0466 (0.50% ce) | ode/pers 0.78x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0817 fw/fb 0.38x | u_std [0.26..0.65] sat 0 corr 0.038/0.138 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.891  0.236  0.985]
step 220000/230405 (ep 0.95) | lr 2.65e-06 | loss 0.5945 | ce 0.6949 (tr 1.003) | gnorm 0.26 (max 0.35, clip 0%) | val 1.062* (gap +0.060, best 1.062@220000) | 18,348 tok/s | vram 11.40/11.55G | 1d 03h 24m 42s (eta 0d 01h 17m 47s)
  phys: pde 0.01935 aux 0.0050 th 0.00000 q 0.01165 osc 0.0466 (0.54% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0816 fw/fb 0.29x | u_std [0.15..0.96] sat 1 corr 0.043/0.315 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.892  0.236  0.985]
step 221000/230405 (ep 0.96) | lr 2.16e-06 | loss 0.6956 | ce 0.6991 (tr 1.009) | gnorm 0.26 (max 0.34, clip 0%) | val 1.062* (gap +0.053, best 1.062@221000) | 18,243 tok/s | vram 11.40/11.55G | 1d 03h 32m 11s (eta 0d 01h 10m 19s)
  phys: pde 0.02492 aux 0.0025 th 0.00000 q 0.00861 osc 0.0466 (0.55% ce) | ode/pers 0.81x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0816 fw/fb 0.27x | u_std [0.22..0.93] sat 1 corr 0.037/0.111 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.892  0.236  0.985]
step 222000/230405 (ep 0.96) | lr 1.73e-06 | loss 0.7367 | ce 0.6964 (tr 1.005) | gnorm 0.28 (max 0.34, clip 0%) | val 1.062* (gap +0.057, best 1.062@222000) | 18,241 tok/s | vram 11.40/11.55G | 1d 03h 39m 40s (eta 0d 01h 02m 50s)
  phys: pde 0.01909 aux 0.0022 th 0.00000 q 0.00851 osc 0.0466 (0.51% ce) | ode/pers 0.80x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0816 fw/fb 0.34x | u_std [0.26..0.96] sat 1 corr 0.035/0.143 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.892  0.236  0.985]
step 223000/230405 (ep 0.97) | lr 1.34e-06 | loss 0.6699 | ce 0.6948 (tr 1.002) | gnorm 0.28 (max 0.39, clip 0%) | val 1.062* (gap +0.059, best 1.062@223000) | 18,299 tok/s | vram 11.40/11.55G | 1d 03h 47m 07s (eta 0d 00h 55m 22s)
  phys: pde 0.02149 aux 0.0024 th 0.00000 q 0.01069 osc 0.0466 (0.54% ce) | ode/pers 0.84x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0816 fw/fb 0.32x | u_std [0.25..0.95] sat 1 corr 0.053/0.184 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.892  0.235  0.985]
step 224000/230405 (ep 0.97) | lr 1.00e-06 | loss 0.6769 | ce 0.6979 (tr 1.007) | gnorm 0.28 (max 0.35, clip 0%) | val 1.062 (gap +0.055, best 1.062@223000) | 18,133 tok/s | vram 11.40/11.55G | 1d 03h 54m 39s (eta 0d 00h 47m 53s)
  phys: pde 0.01925 aux 0.0064 th 0.00000 q 0.01188 osc 0.0466 (0.55% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0816 fw/fb 0.35x | u_std [0.11..0.93] sat 1 corr 0.051/0.279 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.893  0.235  0.985]
step 225000/230405 (ep 0.98) | lr 7.15e-07 | loss 0.7778 | ce 0.6916 (tr 0.998) | gnorm 0.29 (max 0.33, clip 0%) | val 1.062 (gap +0.064, best 1.062@223000) | 18,364 tok/s | vram 11.40/11.55G | 1d 04h 02m 05s (eta 0d 00h 40m 24s)
  phys: pde 0.02056 aux 0.0010 th 0.00000 q 0.00976 osc 0.0466 (0.52% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0815 fw/fb 0.28x | u_std [0.25..0.84] sat 1 corr 0.044/0.211 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.893  0.235  0.985]
step 226000/230405 (ep 0.98) | lr 4.75e-07 | loss 0.6723 | ce 0.6977 (tr 1.007) | gnorm 0.26 (max 0.36, clip 0%) | val 1.062* (gap +0.055, best 1.062@226000) | 18,364 tok/s | vram 11.40/11.55G | 1d 04h 09m 31s (eta 0d 00h 32m 56s)
  phys: pde 0.01938 aux 0.0022 th 0.00000 q 0.00800 osc 0.0466 (0.51% ce) | ode/pers 0.81x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0815 fw/fb 0.33x | u_std [0.25..0.94] sat 1 corr 0.034/0.125 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.962 -0.124  0.893  0.235  0.985]
step 227000/230405 (ep 0.99) | lr 2.84e-07 | loss 0.8554 | ce 0.6965 (tr 1.005) | gnorm 0.30 (max 0.32, clip 0%) | val 1.061* (gap +0.057, best 1.061@227000) | 18,259 tok/s | vram 11.40/11.55G | 1d 04h 17m 00s (eta 0d 00h 25m 27s)
  phys: pde 0.01929 aux 0.0038 th 0.00000 q 0.00856 osc 0.0466 (0.52% ce) | ode/pers 0.83x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0815 fw/fb 0.33x | u_std [0.22..0.93] sat 1 corr 0.031/0.218 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.893  0.235  0.985]
step 228000/230405 (ep 0.99) | lr 1.42e-07 | loss 0.8346 | ce 0.6970 (tr 1.006) | gnorm 0.29 (max 0.73, clip 0%) | val 1.062 (gap +0.056, best 1.061@227000) | 18,280 tok/s | vram 11.40/11.55G | 1d 04h 24m 28s (eta 0d 00h 17m 59s)
  phys: pde 0.02043 aux 0.0031 th 0.00000 q 0.01613 osc 0.0466 (0.55% ce) | ode/pers 0.87x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0815 fw/fb 0.29x | u_std [0.24..0.96] sat 1 corr 0.054/0.469 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.893  0.235  0.985]
step 229000/230405 (ep 0.99) | lr 4.84e-08 | loss 0.6547 | ce 0.6959 (tr 1.004) | gnorm 0.26 (max 0.35, clip 0%) | val 1.061* (gap +0.057, best 1.061@229000) | 18,329 tok/s | vram 11.40/11.55G | 1d 04h 31m 55s (eta 0d 00h 10m 30s)
  phys: pde 0.01788 aux 0.0020 th 0.00000 q 0.01019 osc 0.0466 (0.51% ce) | ode/pers 0.86x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0815 fw/fb 0.27x | u_std [0.22..0.87] sat 1 corr 0.047/0.207 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.893  0.235  0.985]
step 230000/230405 (ep 1.00) | lr 4.02e-09 | loss 0.7477 | ce 0.6994 (tr 1.009) | gnorm 0.28 (max 0.54, clip 0%) | val 1.061* (gap +0.052, best 1.061@230000) | 18,252 tok/s | vram 11.40/11.55G | 1d 04h 39m 24s (eta 0d 00h 03m 02s)
  phys: pde 0.01870 aux 0.0064 th 0.00000 q 0.01083 osc 0.0466 (0.54% ce) | ode/pers 0.81x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0815 fw/fb 0.36x | u_std [0.09..0.54] sat 0 corr 0.036/0.338 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.893  0.235  0.985]
step 230405/230405 (ep 1.00) | lr 0.00e+00 | loss 0.7189 | ce 0.6997 (tr 1.009) | gnorm 0.28 (max 0.38, clip 0%) | val 1.062 (gap +0.052, best 1.061@230000) | 17,874 tok/s | vram 11.40/11.55G | 1d 04h 42m 30s (eta 0d 00h 00m 00s)
  phys: pde 0.01901 aux 0.0011 th 0.00000 q 0.00755 osc 0.0466 (0.50% ce) | ode/pers 0.81x | z [0.76..0.95] w0 [0.39..1.87] | K 0.1249 |G| 0.0725 blkK 0.0259 blk|G| 0.0815 fw/fb 0.33x | u_std [0.26..0.86] sat 1 corr 0.027/0.158 | sat z=7 c=3 ema0=4 | c [-0.987  0.887  0.224  0.963 -0.124  0.893  0.235  0.985]

=== Training & Physics Summary ===
Best val_bpb: 1.061 (step 230000) | Total time: 1d 04h 42m 31s | Avg throughput: 18,263 tok/s
Generation: 640 bytes in 16863.6 ms (38 bytes/s)
Dynamics modes (8): zeta [0.7591..0.9500] | omega0 [0.3852..1.8691]
Governing ODE (mode-mean): d^2u/dt^2 + (1.8782)*du/dt + (1.2904)*u -0.9868*u^3 +0.8870*u^2*du/dt +0.2242*u*du/dt +0.9625*|u|*du/dt -0.1244*(du/dt)^3 +0.8928*sin(u)-u +0.2353*u^2 +0.9850*|du/dt|*du/dt = f(x_t)
Operator coeffs: u^3=-0.9868, u^2*du/dt=+0.8870, u*du/dt=+0.2242, |u|*du/dt=+0.9625, (du/dt)^3=-0.1244, sin(u)-u=+0.8928, u^2=+0.2353, |du/dt|*du/dt=+0.9850
Cymatic coupling: K max=0.1249 [m1<->m4=0.1249, m0<->m2=0.1249, m2<->m3=0.1249] | |G| max=0.0725 [m0->m6=-0.0725, m3->m4=-0.0560, m2->m4=-0.0537]
Architecture mix: 8 resonant blocks (8 adaptive, 8 block-coupled, log_gamma_scale=4.0) + 4 causal attention blocks | feedback=True | pinn_modes=8
Block cymatic coupling (8 blocks): K max [0.0154..0.0259] | |G| max [0.0113..0.0815]
Wave->PINN force norm per block (64D): [b0=1.170, b1=0.949, b2=1.056, b3=2.795, b4=1.270, b5=2.453, b6=1.337, b7=0.997]
Scale 0 spectrum: gamma [0.0076..1.4351] | half-life [0.5..91.2] bytes | |omega| [0.003..1.992] rad/byte | ema_ch 4/1280
Scale 1 spectrum: gamma [0.0022..1.6576] | half-life [0.4..321.2] bytes | |omega| [0.001..2.002] rad/byte | ema_ch 31/1280
Scale 2 spectrum: gamma [0.0019..1.2166] | half-life [0.6..369.6] bytes | |omega| [0.000..1.886] rad/byte | ema_ch 55/1280
Scale 3 spectrum: gamma [0.0007..0.7822] | half-life [0.9..953.7] bytes | |omega| [0.000..1.713] rad/byte | ema_ch 49/1280
Adaptive physics regime by token type (mean across layers, lg_sat=12.4%):
  alphanumeric (n=569): p_under=[0.771, 0.621, 0.556, 0.360] | delta_log_gamma=[+0.157, +0.827, +1.211, +0.930]
  whitespace   (n=106): p_under=[0.592, 0.364, 0.357, 0.239] | delta_log_gamma=[+0.982, +3.457, +3.422, +3.260]
  punctuation  (n= 20): p_under=[0.797, 0.511, 0.413, 0.339] | delta_log_gamma=[+2.199, +3.014, +2.859, +2.987]

--- Generated Output (decoded UTF-8, errors replaced) ---
<|DOMAIN:PHYSICS|>
Abstract: In this paper, we propose a novel two-stage dual-fluid formulation of the compressible dynamics (CD) formulation that is able to exploit the robustness of the Floquet model and its generalization to real-world settings. The formulation consists of two key stages: in the context of the compressed fluid, which are essential for achieving a high precision at the inference time of the dynamics, and in the presence of a second stage where the fluid is expected to be diffused into the compression fluid. The formulated dynamics are presented through a continuous-time multi-stage learning scheme, which can be integrated into any CD algorithm based on the generalized

.\.venv\Scripts\python.exe .\eval_lm23_wave_to_pinn_report_revised.py --ckpt model_63m_lm24_norm_1ep.pt --data data_10domain_2g.txt --ntk-extrap --out eval_lm24_norm_ntk_report.txt

Internal-forward equivalence: PASS (max_abs_diff=0)

=== 1. Per-Domain Held-Out val_bpb & Physics Surprise ===
  Alignment: val_bpb is assigned by target-byte domain; physics metrics by input-byte domain.
  STORIES   : val_bpb 0.759 | n= 10,759 | mean|err_u| 0.0608 | mean_dg +1.386
  WIKI      : val_bpb 1.336 | n= 37,038 | mean|err_u| 0.0681 | mean_dg +1.361
  WEB_EDU   : val_bpb 1.235 | n= 42,392 | mean|err_u| 0.0657 | mean_dg +1.266
  TEXTBOOK  : val_bpb 0.929 | n= 40,832 | mean|err_u| 0.0655 | mean_dg +1.099
  CODE      : val_bpb 0.847 | n= 13,818 | mean|err_u| 0.0733 | mean_dg +1.448
  PHYSICS   : val_bpb 0.977 | n= 29,577 | mean|err_u| 0.0767 | mean_dg +1.202
  ML_LATEST : val_bpb 0.988 | n= 27,787 | mean|err_u| 0.0753 | mean_dg +1.190
  ML_THEORY : val_bpb 0.931 | n= 41,555 | mean|err_u| 0.0762 | mean_dg +1.174
  MATH      : val_bpb 1.201 | n= 43,036 | mean|err_u| 0.0723 | mean_dg +1.420
  CHAT      : val_bpb 0.894 | n= 40,886 | mean|err_u| 0.0665 | mean_dg +1.294
  OVERALL   : val_bpb 1.046 (macro-avg 1.010)

=== 2. Boundary Reset & Physics Surprise Probe (all val bytes, t>=4) ===
  alphanumeric (n=253,497): mean|err_u| 0.0669 | mean_delta_log_gamma +0.872
  whitespace   (n= 52,394): mean|err_u| 0.0686 | mean_delta_log_gamma +2.672
  punctuation  (n= 19,162): mean|err_u| 0.1182 | mean_delta_log_gamma +2.643
  DOMAIN hdr   (n=    948): mean|err_u| 0.0612 | mean_delta_log_gamma +1.364
  END footer   (n=    399): mean|err_u| 0.0857 | mean_delta_log_gamma +2.108

=== 3. Context-Length Extrapolation (identical final 512 target bytes) ===
  T= 512 (bs=4): tail-512 bpb 1.0582 | full-window bpb 1.0582
  T=1024 (bs=4): tail-512 bpb 0.9381 | full-window bpb 0.9779
  T=2048 (bs=2) [ntk=2.0x]: tail-512 bpb 0.9223 | full-window bpb 0.9681
  T=4096 (bs=1) [ntk=4.0x]: tail-512 bpb 0.9279 | full-window bpb 0.9316

=== 4. Inference-Time Causal Physics Ablations (same 80 val windows) ===
  baseline (normal)         : 1.0615 (delta +0.0000)
  mute u_t                  : 1.0630 (delta +0.0015)
  mute v_t*dt               : 1.0615 (delta -0.0000)
  mute err_u (surprise)     : 1.0616 (delta +0.0001)
  mute hat_u_{t+1} (fcst)   : 1.0621 (delta +0.0006)
  mute all feedback         : 1.0924 (delta +0.0309)
  zero nonlinear c_k        : 1.0616 (delta +0.0001)
  zero wave forcing only    : 1.0615 (delta -0.0000)
  zero all forcing f(x,wave): 1.0615 (delta +0.0000)

=== 5. ODE 1-Step Latent Forecast MSE (lower is better) ===
  Full nonlinear ODE (LM23) : 0.01673
  Linear ODE (c_k = 0; same forcing): 0.02737
  Unforced ODE (f = 0)      : 0.02686
  Naive persistence (u_t)   : 0.02152

=== 6. Mode Diversity (std & correlation of u_state) ===
  zeta   : 0.950, 0.950, 0.950, 0.950, 0.950, 0.950, 0.943, 0.759
  omega0 : 0.385, 0.518, 0.698, 0.939, 1.264, 1.232, 1.389, 1.869
  std(u) : 0.397, 0.289, 0.279, 0.290, 0.279, 0.539, 0.231, 0.910
  active modes (std > 1e-8): 8/8
  off-diag |corr|: mean=0.014 | max=0.061 (active mode pairs only)
    m0: +1.00 +0.01 +0.00 -0.00 +0.01 -0.01 -0.01 -0.00
    m1: +0.01 +1.00 -0.00 -0.01 -0.01 -0.01 -0.01 +0.02
    m2: +0.00 -0.00 +1.00 +0.01 -0.03 -0.01 -0.01 -0.02
    m3: -0.00 -0.01 +0.01 +1.00 -0.02 -0.00 -0.01 -0.02
    m4: +0.01 -0.01 -0.03 -0.02 +1.00 +0.01 -0.00 +0.02
    m5: -0.01 -0.01 -0.01 -0.00 +0.01 +1.00 -0.02 +0.06
    m6: -0.01 -0.01 -0.01 -0.01 -0.00 -0.02 +1.00 -0.04
    m7: -0.00 +0.02 -0.02 -0.02 +0.02 +0.06 -0.04 +1.00

Diagnostics completed in 29.8s


We present a raw-byte hybrid LM combining a low-rank, regime-switching multi-scale damped-oscillator mixer, periodic RoPE attention, and a closed-loop, strictly-forced symplectic nonlinear oscillator head—outperforming a RoPE Transformer by 0.038 bpb (~0.030 bpb from the adaptive oscillators alone without per-block short conv), spontaneously learning ~150× boundary-resetting damping dynamics without auxiliary physics losses, and solving PINN-head collapse with exact Duffing system-ID verification.

RawResonantPINNLM — Technical & Experimental Project Report
1. Executive Summary

RawResonantPINNLM (Byte_Level_PINN_LM16_Triton_vscode_start.py) is a pure PyTorch + Triton raw byte-level (vocab_size = 256) hybrid sequence model combining:

    Multi-scale damped harmonic oscillator layers (HierarchicalCausalResonantMixer) with 4-way verified equivalence (Conv1D, alias-free FFT, work-efficient Radix-2 Blelloch associative scan, and exact O(1) incremental recurrence),

    Content-dependent physical-regime modulation (AdaptivePhysicsController) that dynamically shifts logarithmic damping, frequency, phase, and underdamped/overdamped regimes per token,

    Periodic causal RoPE self-attention (CausalAttentionBlock, 2:1 resonant-to-attention ratio), and

    An embedded SINDy-PINN + thermodynamic/phase-space head (LearnedDynamicsHead) coupled to Scale 0 of the resonant banks with closed-loop state feedback.

Across systematic ablations, physics bug fixes, a 3.54× Triton Radix-2 scan speedup, and scaling from a noisy 25 MB text file up to an 800 MB 10-domain corpus (including 2025–2026 arXiv ML/Physics papers, Wikipedia, textbooks, math, Q&A, Python code, and stories):

    Best single-domain quality (SimpleStories, 120 MB, 27.4M LTI Hybrid): 0.756 val_bpb (coherent multi-paragraph storytelling from raw bytes).

    Best 10-domain generalist (data_10domain_800m.txt, 800 MB, 30.66M Adaptive Hybrid + Triton): 1.069 val_bpb over 188,000 steps (~4.08 epochs), generating fluent ML abstracts, balanced LaTeX physics equations, math prose, Python code, Q&A, and fiction.

2. Final Architecture
2.1 Tokenization & Stem

    Input: Raw UTF-8 bytes (0..255), zero subword vocabulary (Embedding(256, d_model)).

    CausalByteStem: Depthwise causal Conv1d(kernel_size=4) + GELU + residual projection, supporting parallel forward, chunked prefill, and O(1) step state.

2.2 Multi-Scale Resonant Oscillator Mixer (HierarchicalCausalResonantMixer)

Each resonant layer splits d_model across n_scales = 4 banks (Scale 0 fastest/local

        
→
→

      

Scale 3 slowest/long-range), each driven by a causal SiLU(Conv1d(k=4)) input projection:

        
st=e−γt+iωtst−1+ut,yt=Re ⁣(eiϕtst)
st​=e−γt​+iωt​st−1​+ut​,yt​=Re(eiϕt​st​)

      


followed by softmax cross_scale mixing across the 4 scales and SiLU-gated output projection.

    Four verified execution modes:

        LTI (--no-adaptive): Automatically chooses Conv1D (T < 256) or alias-free FFT (T >= 256).

        LTV (Adaptive): Uses a work-efficient Radix-2 Blelloch associative scan (torch.polar in eager CUDA; optional --compile-scan fusing exp/cos/sin + real-valued Radix-2 into Triton kernels).

        Incremental Generation: Exact O(1)-per-step 2-state recurrence + prefill() with zero truncation.

2.3 Content-Dependent Adaptive Physics (AdaptivePhysicsController)

A 3-layer MLP maps normalized hidden states to per-token, per-scale physical modulations:

    delta_log_gamma in [-lg_scale, +lg_scale] (default --log-gamma-scale 3.0),

    delta_omega (

            
    ±0.4
    ±0.4

          

    rad/byte), delta_phase (

            
    ±π/4
    ±π/4

          

    ), and soft regime weights (p_under, p_over):

            
    γt=γbase⋅exp⁡(Δlog⁡γt+0.8 pover,t),ωt=(ωbase+Δωt) punder,t
    γt​=γbase​⋅exp(Δlogγt​+0.8pover,t​),ωt​=(ωbase​+Δωt​)punder,t​

          

2.4 Hybrid Causal Attention (CausalAttentionBlock)

Every 3rd layer (--attn-every 3, giving 6 resonant + 3 attention at layers=9) uses pre-norm causal self-attention with QK-LayerNorm, RoPE, bf16 PyTorch SDPA, and KV-caching for incremental generation.
2.5 Embedded SINDy-PINN + Thermo/Quantum Head (LearnedDynamicsHead)

    Projects hidden states into M coupled trajectory modes (--pinn-modes 8):

            
    ut=tanh⁡(Wuht)
    ut​=tanh(Wu​ht​)

          

    ,

            
    vt=(ut−ut−1)/Δt
    vt​=(ut​−ut−1​)/Δt

          

    , feeding

            
    [ut,Δt vt]
    [ut​,Δtvt​]

          

    back into lm_head.

    Enforces a 2nd-order damped oscillator core + 8-term sparse SINDy nonlinear dictionary (

            
    u3,u2u˙,uu˙,∣u∣u˙,u˙3,sin⁡(u)−u,u2,∣u˙∣u
    u3,u2u˙,uu˙,∣u∣u˙,u˙3,sin(u)−u,u2,∣u˙∣u

          

    ) + bounded neural residual (0.15 * tanh(...)) on normalized time coordinates t_norm ∈ [-1, 1], alongside Scale 0 oscillator coupling (compute_oscillator_coupling_loss), thermodynamic energy dissipation (

            
    ReLU(ΔE)+0.1 ReLU(E−1)
    ReLU(ΔE)+0.1ReLU(E−1)

          

    ), and phase-space orbit/angular-momentum smoothness (

            
    r=0.65
    r=0.65

          

    ,

            
    (Δcross)2
    (Δcross)2

          

    ).

3. Key Bugs Found & Engineering Optimizations
Issue Identified	Root Cause	Fix Applied & Measured Impact
Slow Scale 3 memory wiped on spaces/commas	Additive gamma + delta_gamma + 0.5*p_over boosted Scale 3 gamma=0.0014 by ~685× (half-life < 1 byte) and hit clamp(min=1e-4) dead zones	Switched to multiplicative log-gamma modulation (--log-gamma-scale 3.0); Scale 3 preserved half-lives up to 474–733 bytes while Scale 0 reset ~12–17× at boundaries
Step-3450 thermo/quant phase collapse	thermo_loss (+0.1*energy) pulled radius to 0, fighting quantum_loss ((norm-1)^2) at equilibrium r = 0.375, while cross^2 penalized rotation	Penalized only excess energy (E > 1.0), set non-saturating target_radius = 0.65, and regularized angular-momentum changes (Δcross^2)
Nyquist wrap-around in slow scales	omega_init grew with scale index up to 3.236 rad/byte > π in Scale 3	Inverted omega_init log-uniformly across scales (2.04 down to 0.60 rad/byte)
Slow adaptive scan (59.5k tok/s)	10-stage Hillis-Steele torch.cat loop over complex64 (52.80 ms/call on 4L scan+coeffs)	Replaced with Radix-2 Blelloch + torch.polar (12.50 ms/call, 4.22× faster eager) and Triton --compile-scan (5.755 ms/call scan-only, 8.74×; 210.4k tok/s end-to-end vs 59.5k = 3.54× faster)
Windows Triton cl.exe & t_coord scaling	PowerShell lacked MSVC cl.exe on PATH; raw t_coord ∈ [0, 51] saturated field_net Tanh	Auto-loaded vcvars64.bat in _ensure_windows_msvc_env(), set TRITON_DEFAULT_FP_FUSION=1, and normalized t_coord to [-1, 1] inside field_net (PINN residual 6.99e-5 -> 1.84e-5)
Word/phrase echoing at byte level	Byte-level repetition_penalty penalizes all 26 letters equally once a 256-byte window is full	Added multi-scale --ngram-penalty at (11, 15, 21) bytes—eliminated phrase loops without breaking 7–10 letter word spelling
4. Verification Suite (All Self-Tests Passing)

Before training runs, the built-in suite verifies:

    Conv1D / FFT / Parallel-Scan / Sequential-Scan Parity (50 checks, LTI & LTV): max_abs_diff = 2.12e-05

    PINN System Identification (

            
    ζtrue=0.25,ω0,true=2.0
    ζtrue​=0.25,ω0,true​=2.0

          

    ): Recovered zeta = 0.2500, omega0 = 1.9998, PDE residual 7.075e-01 -> 1.836e-05

    Strict Causality under future-byte mutation (16 checks): max_prefix_diff = 0.00e+00

    Recurrent prefill() + step() vs. parallel forward() & batch independence (T=320, 6 checks): max_abs_diff = 1.91e-06

5. Corpora Built
Dataset File	Builder	Size & Count	Composition
data.txt (original)	—	25.23 MB	Uncleaned mixed Shakespeare, classical philosophy, and technical prose
data_simplestories_120m.txt	build_data.py	120.00 MB (101,399 docs)	SimpleStories/SimpleStories (clean ASCII fiction & dialogue)
data_crossdomain_500m.txt	build_cross_domain.py	500.02 MB (182,698 docs)	100.00 MB × 5: SimpleStories, Wikipedia-EN, FineWeb-Edu, Cosmopedia-100k, CodeParrot-Clean
data_10domain_800m.txt	build_10domain.py	800.07 MB (838.9M bytes)	80 MB × 10: original 5 + arXiv Physics/Quantum 2025–2026, arXiv ML/AI 2025–2026, arXiv ML/Stat 2023–2025, FineMath-4plus, SmolTalk
6. Empirical Ablations & Scaling Results
6.1 Controlled Ablations (d_model=256, layers=6, 90/10 block split)
Corpus	Config	Steps	Best val_bpb	Throughput	Key Finding
data.txt (25 MB, ctx=512)	Full Adaptive Hybrid (v3, lg_scale=2.0)	2,000	1.879	64.9k tok/s	Fixed v3 beat old v2 (1.886 @ 58.7k)
data.txt (25 MB, ctx=512)	No Attention (--attn-every 0)	2,000	1.888 (+0.009)	47.0k tok/s	Attention helped on noisy mixed books
data.txt (25 MB, ctx=512)	No Adaptive (--no-adaptive)	2,000	1.891 (+0.012)	247.0k tok/s	LTI 3.8× faster; 7.5k steps hit 1.698 in 8.2m
SimpleStories (ctx=1024)	Full Adaptive Hybrid (lg_scale=3.0)	2,000	1.149	60.2k tok/s	Clean boundary reset (+0.16 -> +2.13 -> +2.96)
SimpleStories (ctx=1024)	No Attention (--attn-every 0)	2,000	1.142 (-0.007)	43.5k tok/s	Pure resonant converged faster early on stories
SimpleStories (ctx=1024)	No Adaptive / Pure LTI (0 attn)	2,000	1.169 / 1.159	245.6k / 273.8k	Adaptive -0.020 bpb at 2k steps; PINN/feedback ±0.001
SimpleStories (ctx=1024)	Time-matched Hybrid vs Pure LTI	7,500	0.974 vs 0.978	253.0k vs 282.3k	Crossover at step ~5k (~1.01 bpb) where attention catches up
5-Domain (500 MB, ctx=1024)	Adaptive Hybrid vs No Physics Loss	2,000	1.734 vs 1.738	59.5k vs 61.3k	First clean -0.004 bpb physics regularization nudge
5-Domain (500 MB, ctx=1024)	No Adaptive LTI Hybrid	2,000	1.778 (+0.044)	242.3k tok/s	Adaptive gain doubled on cross-domain switching
5-Domain (500 MB, ctx=1024)	Adaptive+Triton vs LTI Hybrid vs Pure LTI	7,500	1.505 vs 1.517 vs 1.684	210.4k / 249.5k / 279.7k	Hybrid beat Pure LTI by -0.167 bpb, Adaptive+Triton beat LTI Hybrid by -0.012 bpb in 9.7m
6.2 Large-Scale Runs (ctx=1024, batch_size=16, bf16)
Checkpoint	Corpus	Params	Architecture	Steps	Time	Best val_bpb
best_v6_27m_ctx1024.pt	data.txt (25 MB)	27.44M	9L 2:1 Hybrid LTI (dp=0.18)	12,000	48.9m	1.532
1_pure_lti_27m.pt	SimpleStories (120 MB)	26.67M	9L Pure LTI (0 attn)	12,000	50.3m	0.826
best_v7_simplestories.pt	SimpleStories (120 MB)	27.44M	9L 2:1 Hybrid LTI	12,000	48.8m	0.798
2_deep12_36m.pt	SimpleStories (120 MB)	36.38M	12L 2:1 Hybrid LTI (lr=6e-4)	12,000	63.4m	0.793
best_v8_simplestories.pt	SimpleStories (120 MB)	27.44M	9L 2:1 Hybrid LTI (resumed)	24,000	~97m	0.756
best_xd500_27m.pt	5-Domain (500 MB)	27.44M	9L 2:1 Hybrid LTI	12,000	49.0m	1.327
best_10dom_27m_adapt.pt	10-Domain (800 MB)	30.66M	9L 2:1 Adaptive+Triton	47,000	3.63h	1.164
best_10dom_27m_ep2.pt	10-Domain (800 MB)	30.66M	Resumed Ep 2 (lr=3e-4)	94,000	+3.76h	1.125
best_10dom_27m_ep4.pt	10-Domain (800 MB)	30.66M	Resumed Ep 3–4 (lr=1.5e-4)	188,000	+7.50h	1.093
best_10dom_fresh_188000.pt	10-Domain (800 MB)	30.66M	Fresh Single 188k Cosine	188,000	14.48h	1.069
7. Scientific Conclusions & Reproducibility
What Actually Drove Performance

    2:1 Multi-Scale Oscillators + RoPE Attention (--attn-every 3): Essential once modeling heterogeneous/code data (-0.167 bpb at 4.7M, -0.028 bpb at 27M on stories), while pure resonant layers still reach 0.978 / 0.826 bpb with strict O(1) memory and no KV cache.

    Adaptive Log-Damping Modulation (AdaptivePhysicsController + Radix-2 Triton scan): Consistently learned interpretable linguistic resets (smooth integration inside words, sharp flushing on spaces/punctuation), yielding -0.044 bpb at 2k steps and -0.012 bpb at 7.5k steps on cross-domain data—made compute-competitive via Triton fusion (210k tok/s at d=256, 59.1k tok/s at d=512).

    Single Continuous Cosine Schedule & Clean Balanced Data: Replacing multi-stage resumes with one continuous 188,000-step cosine schedule improved val_bpb by -0.024 bpb (1.093 -> 1.069) and expanded Scale 3's longest memory half-life to 733.0 bytes.

    Honest Assessment of the PINN / SINDy Head: On natural language text, LearnedDynamicsHead converged stably (pde -> 0.00000, critically damped

            
    ζ≈0.997
    ζ≈0.997

          

    ) and acted as a mild cross-domain regularizer (-0.004 bpb on 500 MB) while pruning nonlinear terms to 0.0000. Its fuller nonlinear system-ID capabilities remain best suited to continuous physical/physiological time series (e.g., synchronized voice/EGG waveforms or sensor telemetry) where uniform-

            
    Δt
    Δt

          

    differential equations govern the signal directly.

Canonical Commands (Byte_Level_PINN_LM16_Triton_vscode_start.py)

    Verify self-tests:
    Bat

    .\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --data data_10domain_800m.txt --keep-raw-whitespace --compile-scan --steps 5 --log-every 5 --gen-bytes 64 --save-path _verify_tmp.pt --log-file=

    Fresh 2-epoch / 4-epoch 10-domain run (defaults: 512/9/8, ctx=1024, lg_scale=3.0, pinn_modes=8, lr=8e-4, wd=0.05):
    Bat

    .\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --data data_10domain_800m.txt --keep-raw-whitespace --skip-tests --compile-scan --steps 188000 --save-path best_10dom_fresh_188000.pt

    Sample from saved checkpoint (cmd.exe):
    Bat

    .\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "Consider a damped quantum harmonic oscillator with " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=

    1. Best Overall Settings (Our 1.069 val_bpb Recipe on 800 MB 10-Domain)

Exact copy-paste command (works identically in cmd.exe and PowerShell):
Bat

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --data data_10domain_800m.txt --keep-raw-whitespace --skip-tests --compile-scan --steps 188000 --save-path best_10dom_188k.pt

What that uses (and why):

    Architecture (30.66M params): --d-model 512 --layers 9 --n-scales 4 --attn-every 3 --attn-heads 8 (2:1 hybrid: 6 adaptive resonant blocks + 3 RoPE attention blocks — default in script)

    Adaptive Physics + Triton Speed: --compile-scan --log-gamma-scale 3.0 (3.5× faster Radix-2 Triton scan, auto-loads vcvars64.bat & TRITON_DEFAULT_FP_FUSION=1; 3.0 prevents word-boundary clipping — log-gamma-scale 3.0 is already default)

    PINN Head: --pinn-modes 8 (plus default weights 0.05 / 0.01 / 0.005 — already default)

    Context & Batch: --seq-len 1024 --batch-size 16 (16,384 bytes/step, matches Scale 3's ~500–730 byte memory — already default)

    Schedule & Regularization: --lr 8.0e-4 --weight-decay 0.05 --dropout 0.10 --steps 188000 (one unbroken 4-epoch cosine schedule beat staged restarts by -0.024 bpb, with only ~0.06 train/val gap — lr, wd, dropout are already default; default --steps is 94000 = 2 epochs / ~7.4h, 188000 = 4 epochs / ~14.5h)

    Data & Logging: --data data_10domain_800m.txt --keep-raw-whitespace --log-every 200 --seed 43 (preserves Python indentation, triple-newline doc breaks, and saves RAM)

    Sampling: --temperature 0.75 --ngram-penalty 1.5 --prompt "Abstract: In this paper, we propose " (already default)

2. Three Handy Variations

    Shorter 2-Epoch 10-Domain Run (~7.4 hrs, uses script default --steps 94000 & --save-path model_default.pt):
    Bat

    .\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --data data_10domain_800m.txt --keep-raw-whitespace --skip-tests --compile-scan

    Fast LTI Mode (No Triton / vcvars64 needed, ~17% faster at ~67k tok/s):
    Swap --compile-scan for --no-adaptive (best on single-domain data_simplestories_120m.txt, where 24k steps hit 0.756 val_bpb).

    Deeper Capacity Experiment (39.6M params):
    Add --layers 12 --lr 6.0e-4 (drop LR from 8e-4 to 6e-4 for 12-layer stability).

Started training run using .\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --data data_10domain_800m.txt --keep-raw-whitespace --skip-tests --compile-scan --steps 188000 --save-path best_10dom_188k.pt

Testing Byte_Level_PINN_LM18_Triton_vscode_start now with settings .\.venv\Scripts\python.exe .\Byte_Level_PINN_LM18_Triton_vscode_start.py --data data_10domain_2g.txt --d-model 640 --layers 12 --batch-size 12 --lr 6e-4 --log-gamma-scale 4.0 --steps 614414 --log-every 1000 --prompt "<|DOMAIN:PHYSICS|>\nAbstract: In this paper, we propose " --save-path model_63m_10dom_2g_4ep.pt --log-file model_63m_10dom_2g_4ep.txt

Use build_10domain2GB for 2GB data file

build data set using build_10domain.py

echo === [1/10] SimpleStories (Fiction) ===
=== [1/10] SimpleStories (Fiction) ===

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "Once upon a time, there was a curious fox who " --temperature 0.78 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6316.3 ms (79 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=411): p_under=[0.583, 0.533, 0.353, 0.227] | delta_log_gamma=[+1.056, +0.941, +1.225, +1.552]
  whitespace   (n=116): p_under=[0.353, 0.376, 0.237, 0.178] | delta_log_gamma=[+2.386, +2.460, +2.391, +2.538]
  punctuation  (n= 19): p_under=[0.147, 0.205, 0.090, 0.176] | delta_log_gamma=[+2.870, +2.887, +2.928, +2.923]

--- Generated Output (decoded UTF-8, errors replaced) ---
Once upon a time, there was a curious fox who lived nearby. He asked the fox, "Why did you not live in the woods?" The fox nodded, and the fox told him he had to act fast. The fox told the fox he wanted to see the fox with a heart of the fox.

The fox smiled and said, "You are weary of all things. But if you listen, you must act fast." The fox was excited. He worked hard every day. He taught the fox how to work hard and see the sounds of the wind. The fox shared his own story of friendship and hope. The fox became known for his wisdom and k

echo === [2/10] Wikipedia EN (Encyclopedia Article) ===
=== [2/10] Wikipedia EN (Encyclopedia Article) ===

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "Acoustic resonance\n\nAcoustic resonance is a phenomenon in which " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6335.7 ms (79 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=458): p_under=[0.606, 0.498, 0.327, 0.170] | delta_log_gamma=[+0.493, +0.412, +0.650, +1.263]
  whitespace   (n= 85): p_under=[0.377, 0.389, 0.209, 0.113] | delta_log_gamma=[+2.493, +2.449, +2.413, +2.454]
  punctuation  (n= 21): p_under=[0.322, 0.351, 0.189, 0.143] | delta_log_gamma=[+2.318, +2.153, +2.157, +2.206]

--- Generated Output (decoded UTF-8, errors replaced) ---
Acoustic resonance

Acoustic resonance is a phenomenon in which electromagnetic waves combined with magnetic waves, excited by the formation of a nonlinear magnetic field, provide a promising approach to mitigate this stress. The state of an acoustic resonator is continuously modulated by a specific angle, $\theta$, defined as the spectral bandwidth of the resonant mode \[25, 26, 27\]. The total current is subject to an electromagnetization index that is expressed as the normalized oscillator current density and spectral density \[28, 29\]. This index is ref

echo === [3/10] FineWeb-Edu (Educational Web Prose) ===
=== [3/10] FineWeb-Edu (Educational Web Prose) ===

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "Understanding how damped oscillators behave is essential for engineers because " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6416.0 ms (78 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=483): p_under=[0.614, 0.492, 0.328, 0.170] | delta_log_gamma=[+0.421, +0.375, +0.611, +1.229]
  whitespace   (n= 87): p_under=[0.374, 0.370, 0.200, 0.123] | delta_log_gamma=[+2.533, +2.528, +2.527, +2.588]
  punctuation  (n=  9): p_under=[0.323, 0.379, 0.178, 0.141] | delta_log_gamma=[+2.324, +2.616, +2.641, +2.515]

--- Generated Output (decoded UTF-8, errors replaced) ---
Understanding how damped oscillators behave is essential for engineers because they help in modeling the statistical properties of their oscillators.

## 2 Statistical methods of the Damping Problem

In this section, we describe the statistical approaches used to determine the statistics of the samples with different signal parameters, and the results of the study in Section 2.1. We use the previous statistical analysis and machine learning models to determine if the statistic is statistically significant. The main statistics are specifically described in Section 2.2 and a

echo === [4/10] Cosmopedia (Textbook Lesson) ===
=== [4/10] Cosmopedia (Textbook Lesson) ===

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "## Chapter 3: Energy Dissipation and Damping\n\nIn this section, we will examine how " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6559.8 ms (76 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=480): p_under=[0.615, 0.512, 0.335, 0.175] | delta_log_gamma=[+0.592, +0.452, +0.650, +1.243]
  whitespace   (n= 90): p_under=[0.352, 0.371, 0.205, 0.129] | delta_log_gamma=[+2.501, +2.540, +2.543, +2.558]
  punctuation  (n= 13): p_under=[0.311, 0.347, 0.192, 0.176] | delta_log_gamma=[+1.998, +2.414, +2.617, +2.449]

--- Generated Output (decoded UTF-8, errors replaced) ---
## Chapter 3: Energy Dissipation and Damping

In this section, we will examine how the interactions between physics and matter shape interact with our energy systems. We will discuss key physical considerations surrounding these issues, encouraging researchers to explore problems facing our energy dissipation strategies.

### Chapter 4: Energy Dissipation

Energy dissipative energy is a cornerstone of matter, enabling us to determine whether our energy becomes a very strong matter shape. It is a property that describes whether an electron can energy lose its power and could po

echo === [5/10] CodeParrot-Clean (Python Code) ===
=== [5/10] CodeParrot-Clean (Python Code) ===

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "import math\n\ndef compute_moving_average(values, window_size):\n    " --temperature 0.70 --ngram-penalty 1.5 --max-ws-run 4 --gen-bytes 450 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 450 bytes in 5953.4 ms (76 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=358): p_under=[0.613, 0.514, 0.351, 0.165] | delta_log_gamma=[+0.536, +0.418, +0.732, +1.203]
  whitespace   (n=115): p_under=[0.325, 0.381, 0.170, 0.150] | delta_log_gamma=[+1.917, +1.780, +2.106, +2.271]
  punctuation  (n= 43): p_under=[0.387, 0.475, 0.257, 0.151] | delta_log_gamma=[+2.005, +1.858, +2.236, +2.354]

--- Generated Output (decoded UTF-8, errors replaced) ---
import math

def compute_moving_average(values, window_size):
    """Compute the average of all values in a moving average.

    Parameters
    ----------
    values : list
    representing the values of all the values in the moving average
    values. The result of the computation is the moving average of
    all the values.
    """
    # A value is the average over the list
    avg_average = math.asarray(values)
    avg_average_moving_average = math.moving_average_movingaverage(values)

    # Compute the squa

echo === [6/10] arXiv Physics / Quantum Papers (2025-2026) ===
=== [6/10] arXiv Physics / Quantum Papers (2025-2026) ===

python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "Coupled Quantum Resonators in Strong Damping Regimes\n\nAbstract: We study the non-equilibrium dynamics of " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6444.4 ms (78 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=502): p_under=[0.600, 0.489, 0.329, 0.166] | delta_log_gamma=[+0.548, +0.289, +0.592, +1.173]
  whitespace   (n= 86): p_under=[0.363, 0.392, 0.220, 0.115] | delta_log_gamma=[+2.539, +2.449, +2.486, +2.525]
  punctuation  (n= 17): p_under=[0.277, 0.391, 0.241, 0.163] | delta_log_gamma=[+2.593, +2.184, +2.285, +2.493]

--- Generated Output (decoded UTF-8, errors replaced) ---
Coupled Quantum Resonators in Strong Damping Regimes

Abstract: We study the non-equilibrium dynamics of strong damping regimes of strong damping, suggesting that the quantum properties of light are critical for achieving a constant strong temperature and quantum stability. We demonstrate a measurement of the strong temperature, strong temperature,, and strong strong damping. We find that the measured strong temper acting on the temperature gradient (TG) is lower than the strong temporal strong temporal stability (SST) in the strong-temperature-dependent regime (STDR). These results show that a str

echo === [7/10] arXiv Latest ML / AI Papers (2025-2026) ===
=== [7/10] arXiv Latest ML / AI Papers (2025-2026) ===

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "Hybrid State-Space Attention Architectures for Byte-Level Modeling\n\nAbstract: Recent advances in sequence modeling " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6534.2 ms (77 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=517): p_under=[0.616, 0.488, 0.328, 0.168] | delta_log_gamma=[+0.408, +0.334, +0.539, +1.204]
  whitespace   (n= 86): p_under=[0.368, 0.371, 0.210, 0.119] | delta_log_gamma=[+2.548, +2.533, +2.547, +2.582]
  punctuation  (n= 12): p_under=[0.306, 0.338, 0.179, 0.161] | delta_log_gamma=[+2.596, +2.227, +2.366, +2.513]

--- Generated Output (decoded UTF-8, errors replaced) ---
Hybrid State-Space Attention Architectures for Byte-Level Modeling

Abstract: Recent advances in sequence modeling have provided a significant channel for modeling byte-level modeling in sequential data streams. However, the inherent semantic interpretability of sequence data is primarily due to the scarcity of large volumes of corpora and the rich domain-specific information of different sequence lengths. As a result, the model can be difficult to distinguish from the complex multi-stage processes and requires sequential and lateral differentiation. To address this, we propose a novel diffusion model that s

echo === [8/10] arXiv ML / Statistical Learning Theory ===
=== [8/10] arXiv ML / Statistical Learning Theory ===

\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "Non-Asymptotic Convergence of Cosine-Decayed AdamW\n\nAbstract: We establish generalization bounds for " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6396.7 ms (78 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=506): p_under=[0.616, 0.499, 0.326, 0.166] | delta_log_gamma=[+0.486, +0.398, +0.570, +1.221]
  whitespace   (n= 82): p_under=[0.354, 0.368, 0.195, 0.110] | delta_log_gamma=[+2.584, +2.542, +2.516, +2.574]
  punctuation  (n= 13): p_under=[0.298, 0.404, 0.199, 0.184] | delta_log_gamma=[+2.344, +1.929, +2.025, +2.277]

--- Generated Output (decoded UTF-8, errors replaced) ---
Non-Asymptotic Convergence of Cosine-Decayed AdamW

Abstract: We establish generalization bounds for cosine-decayed adamw in a compact but complex environment, in which a more general formulation of adam operators with a single cosine-decayed function is used. This formulation is particularly relevant for convergence problems where the terms are distinct, and can be expressed as a discrete adam with a single, ordinary adam with multiple cosine-decaying functions. By employing a compact formulation, the adamw formulation provides a principled framework for estimating the generalized cosine-decay

System>
System>echo === [9/10] FineMath-4plus (Step-by-Step Math) ===
=== [9/10] FineMath-4plus (Step-by-Step Math) ===

.\.venv\Scripts\python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "To solve the differential equation y'' + 4y' + 4y = 0, we first find the characteristic equation: " --temperature 0.70 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6629.9 ms (75 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=379): p_under=[0.587, 0.502, 0.326, 0.190] | delta_log_gamma=[+0.923, +0.839, +1.269, +1.580]
  whitespace   (n=135): p_under=[0.417, 0.394, 0.235, 0.154] | delta_log_gamma=[+2.425, +2.404, +2.491, +2.543]
  punctuation  (n= 84): p_under=[0.450, 0.483, 0.273, 0.170] | delta_log_gamma=[+2.092, +1.974, +2.139, +2.230]

--- Generated Output (decoded UTF-8, errors replaced) ---
To solve the differential equation y'' + 4y' + 4y = 0, we first find the characteristic equation: x = (1/3)x + 4y = 0. We get: (1/3)x + 4y = (1/3)x + 2y = 0. This gives us x = (1/3)x = 1/3 = 1/3. Substituting the values for x, we get: x = (1/3)(1/3)x = 1/3. Since the values of x and y are real, we have x = (1/3)y = 1/3. This means that the value of y is 0, and the solution is x = (1/3)y + 4y = 0.

The value of x is 1, and the solution corresponds to the characteristic value of y. Therefore, we can substitute x = 1/3 into the equation: (1/3)x + (1/3)x = 1. This gives us: x = 1/3 = 1. The valu

echo === [10/10] SmolTalk (Assistant Q&A) ===
=== [10/10] SmolTalk (Assistant Q
'A)' is not recognized as an internal or external command,
operable program or batch file.

python.exe .\Byte_Level_PINN_LM16_Triton_vscode_start.py --sample-only --save-path best_10dom_fresh_188000.pt --prompt "User: What is the difference between an underdamped and an overdamped oscillator?\n\nAssistant: " --temperature 0.75 --ngram-penalty 1.5 --gen-bytes 500 --log-file=
Loaded checkpoint: best_10dom_fresh_188000.pt | step=186800 | val_bpb=1.069 | adaptive=True | short_conv=True | feedback=True

=== Training & Physics Summary ===
Generation: 500 bytes in 6800.4 ms (74 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=495): p_under=[0.619, 0.513, 0.327, 0.165] | delta_log_gamma=[+0.425, +0.348, +0.588, +1.171]
  whitespace   (n= 86): p_under=[0.366, 0.342, 0.195, 0.127] | delta_log_gamma=[+2.517, +2.529, +2.516, +2.534]
  punctuation  (n= 13): p_under=[0.256, 0.305, 0.175, 0.177] | delta_log_gamma=[+2.676, +2.694, +2.645, +2.624]

--- Generated Output (decoded UTF-8, errors replaced) ---
User: What is the difference between an underdamped and an overdamped oscillator?

Assistant: The difference in underdamped oscillations depends on the research question, individual preferences, and the assumptions that are suitable for analysis.

The difference, on the other hand, depends on the variable subject to different forms of overdamping. For example, an overdamping occurs when the external subject is overdamped, while an overdamped preference may be increasing when the oscillator is overdamped. In other words, a difference between an overdamping and overdamping may be increasin


=== Run started 2026-12-18 14:48:48 | log_file=run_10dom_fresh_188000.txt | argv=--data data_10domain_800m.txt --keep-raw-whitespace --skip-tests --compile-scan --log-every 200 --seed 43 --prompt Abstract: In this paper, we propose  --temperature 0.75 --ngram-penalty 1.5 --save-path best_10dom_fresh_188000.pt --log-file run_10dom_fresh_188000.txt ===
Device: cuda | amp: bf16 | data: data_10domain_800m.txt (cuda:0) | scales: 4 | conv_mode: auto | adaptive: True (every=1, lg_scale=3.0) | short_conv: True | feedback: True (modes=8) | attn_every: 3 (h=8) | dropout: 0.1 | seq_len: 1024 | batch: 16 | Corpus bytes: 838926278 (train 755033634, val 83892626) | Params: 30,656,514 (decay 30,577,024, no_decay 79,490)
step    1/188000 | lr 4.26e-08 | loss 5.5195 | ce 5.4861 | pde 0.29181 | thermo 0.11990 | quant 0.02871 | osc 0.0881 | val_bpb 7.928* | zeta 0.288 w0 1.023 | coeffs [-0. -0. -0. -0.  0.  0. -0. -0.] | 4,856 tok/s | 3.4s (eta 634294s)
step  200/188000 | lr 8.51e-06 | loss 3.0233 | ce 3.0100 | pde 0.05358 | thermo 0.07171 | quant 0.01869 | osc 0.0879 | val_bpb 4.309* | zeta 0.288 w0 1.024 | coeffs [-0.  0. -0.  0.  0. -0. -0. -0.] | 55,386 tok/s | 59.2s (eta 55554s)
step  400/188000 | lr 1.70e-05 | loss 2.4956 | ce 2.4867 | pde 0.03653 | thermo 0.05471 | quant 0.01425 | osc 0.0872 | val_bpb 3.544* | zeta 0.288 w0 1.024 | coeffs [-0.001  0.    -0.     0.     0.     0.    -0.     0.   ] | 57,083 tok/s | 114.8s (eta 53845s)
step  600/188000 | lr 2.55e-05 | loss 2.4396 | ce 2.4317 | pde 0.03588 | thermo 0.04200 | quant 0.01538 | osc 0.0863 | val_bpb 3.207* | zeta 0.289 w0 1.024 | coeffs [-0.002  0.    -0.    -0.    -0.     0.    -0.001  0.   ] | 57,672 tok/s | 170.5s (eta 53238s)
step  800/188000 | lr 3.40e-05 | loss 2.1660 | ce 2.1590 | pde 0.02951 | thermo 0.02961 | quant 0.01515 | osc 0.0852 | val_bpb 2.957* | zeta 0.290 w0 1.025 | coeffs [-0.002  0.    -0.     0.     0.    -0.    -0.001  0.   ] | 57,967 tok/s | 226.1s (eta 52911s)
step 1000/188000 | lr 4.26e-05 | loss 1.9558 | ce 1.9494 | pde 0.02366 | thermo 0.01987 | quant 0.01523 | osc 0.0840 | val_bpb 2.761* | zeta 0.292 w0 1.027 | coeffs [-0.001 -0.     0.    -0.    -0.    -0.    -0.001  0.   ] | 58,146 tok/s | 281.8s (eta 52691s)
step 1200/188000 | lr 5.11e-05 | loss 1.7905 | ce 1.7846 | pde 0.01704 | thermo 0.01308 | quant 0.01487 | osc 0.0825 | val_bpb 2.596* | zeta 0.294 w0 1.029 | coeffs [ 0.001 -0.    -0.    -0.    -0.    -0.    -0.001 -0.   ] | 58,267 tok/s | 337.4s (eta 52526s)
step 1400/188000 | lr 5.96e-05 | loss 1.8155 | ce 1.8098 | pde 0.01305 | thermo 0.01486 | quant 0.01516 | osc 0.0809 | val_bpb 2.482* | zeta 0.296 w0 1.031 | coeffs [ 0.003 -0.    -0.     0.     0.    -0.001 -0.001 -0.   ] | 58,357 tok/s | 393.1s (eta 52389s)
step 1600/188000 | lr 6.81e-05 | loss 1.6792 | ce 1.6737 | pde 0.00875 | thermo 0.01520 | quant 0.01610 | osc 0.0789 | val_bpb 2.374* | zeta 0.299 w0 1.034 | coeffs [ 0.006 -0.    -0.    -0.    -0.    -0.002 -0.    -0.   ] | 58,428 tok/s | 448.7s (eta 52269s)
step 1800/188000 | lr 7.66e-05 | loss 1.6143 | ce 1.6092 | pde 0.00569 | thermo 0.01035 | quant 0.01531 | osc 0.0768 | val_bpb 2.278* | zeta 0.302 w0 1.037 | coeffs [ 0.009  0.     0.    -0.    -0.    -0.004 -0.     0.   ] | 58,478 tok/s | 504.3s (eta 52169s)
step 2000/188000 | lr 8.51e-05 | loss 1.6506 | ce 1.6458 | pde 0.00380 | thermo 0.00963 | quant 0.01501 | osc 0.0745 | val_bpb 2.210* | zeta 0.305 w0 1.040 | coeffs [ 0.013 -0.    -0.     0.     0.    -0.007  0.     0.   ] | 58,517 tok/s | 560.0s (eta 52078s)
step 2200/188000 | lr 9.36e-05 | loss 1.7099 | ce 1.7052 | pde 0.00273 | thermo 0.01014 | quant 0.01483 | osc 0.0720 | val_bpb 2.164* | zeta 0.309 w0 1.043 | coeffs [ 0.017 -0.     0.     0.     0.    -0.009 -0.     0.   ] | 58,548 tok/s | 615.6s (eta 51994s)
step 2400/188000 | lr 1.02e-04 | loss 1.5745 | ce 1.5701 | pde 0.00180 | thermo 0.01322 | quant 0.01531 | osc 0.0694 | val_bpb 2.092* | zeta 0.313 w0 1.046 | coeffs [ 0.021 -0.     0.     0.    -0.    -0.012 -0.    -0.   ] | 58,574 tok/s | 671.3s (eta 51915s)
step 2600/188000 | lr 1.11e-04 | loss 1.4991 | ce 1.4948 | pde 0.00132 | thermo 0.00911 | quant 0.01498 | osc 0.0666 | val_bpb 1.999* | zeta 0.317 w0 1.049 | coeffs [ 0.025 -0.     0.     0.     0.    -0.014  0.     0.   ] | 58,597 tok/s | 727.0s (eta 51839s)
step 2800/188000 | lr 1.19e-04 | loss 1.4945 | ce 1.4905 | pde 0.00100 | thermo 0.00879 | quant 0.01491 | osc 0.0638 | val_bpb 1.941* | zeta 0.322 w0 1.052 | coeffs [ 0.029 -0.    -0.    -0.     0.    -0.015  0.     0.   ] | 58,616 tok/s | 782.6s (eta 51766s)
step 3000/188000 | lr 1.28e-04 | loss 1.4584 | ce 1.4544 | pde 0.00079 | thermo 0.01159 | quant 0.01555 | osc 0.0610 | val_bpb 1.892* | zeta 0.327 w0 1.056 | coeffs [ 0.032  0.     0.     0.    -0.    -0.015  0.    -0.   ] | 58,634 tok/s | 838.3s (eta 51694s)
step 3200/188000 | lr 1.36e-04 | loss 1.2537 | ce 1.2499 | pde 0.00071 | thermo 0.00675 | quant 0.01498 | osc 0.0582 | val_bpb 1.845* | zeta 0.332 w0 1.059 | coeffs [ 0.035  0.    -0.     0.     0.    -0.014  0.    -0.   ] | 58,648 tok/s | 894.0s (eta 51626s)
step 3400/188000 | lr 1.45e-04 | loss 1.3347 | ce 1.3311 | pde 0.00060 | thermo 0.00939 | quant 0.01553 | osc 0.0554 | val_bpb 1.815* | zeta 0.337 w0 1.063 | coeffs [ 0.038  0.     0.     0.    -0.    -0.012  0.     0.   ] | 58,662 tok/s | 949.6s (eta 51558s)
step 3600/188000 | lr 1.53e-04 | loss 1.3490 | ce 1.3455 | pde 0.00048 | thermo 0.00824 | quant 0.01520 | osc 0.0526 | val_bpb 1.785* | zeta 0.342 w0 1.066 | coeffs [ 0.04   0.     0.     0.     0.    -0.009  0.     0.   ] | 58,673 tok/s | 1005.3s (eta 51492s)
step 3800/188000 | lr 1.62e-04 | loss 1.2553 | ce 1.2520 | pde 0.00042 | thermo 0.00763 | quant 0.01488 | osc 0.0499 | val_bpb 1.760* | zeta 0.347 w0 1.069 | coeffs [ 0.042  0.     0.     0.     0.    -0.005  0.     0.   ] | 58,682 tok/s | 1061.0s (eta 51429s)
step 4000/188000 | lr 1.70e-04 | loss 1.1896 | ce 1.1864 | pde 0.00038 | thermo 0.00545 | quant 0.01475 | osc 0.0472 | val_bpb 1.732* | zeta 0.352 w0 1.073 | coeffs [ 0.044  0.     0.     0.    -0.    -0.     0.    -0.   ] | 58,691 tok/s | 1116.6s (eta 51364s)
step 4200/188000 | lr 1.79e-04 | loss 1.2570 | ce 1.2540 | pde 0.00033 | thermo 0.00726 | quant 0.01483 | osc 0.0446 | val_bpb 1.711* | zeta 0.356 w0 1.076 | coeffs [ 0.046 -0.    -0.     0.    -0.    -0.     0.    -0.   ] | 58,700 tok/s | 1172.3s (eta 51301s)
step 4400/188000 | lr 1.87e-04 | loss 1.1668 | ce 1.1639 | pde 0.00027 | thermo 0.00659 | quant 0.01497 | osc 0.0421 | val_bpb 1.695* | zeta 0.361 w0 1.079 | coeffs [ 0.047 -0.    -0.     0.     0.     0.    -0.    -0.   ] | 58,708 tok/s | 1227.9s (eta 51238s)
step 4600/188000 | lr 1.96e-04 | loss 1.1746 | ce 1.1719 | pde 0.00026 | thermo 0.00547 | quant 0.01501 | osc 0.0397 | val_bpb 1.672* | zeta 0.366 w0 1.083 | coeffs [ 0.049 -0.    -0.     0.     0.    -0.    -0.    -0.   ] | 58,715 tok/s | 1283.6s (eta 51176s)
step 4800/188000 | lr 2.04e-04 | loss 1.2121 | ce 1.2095 | pde 0.00023 | thermo 0.00453 | quant 0.01487 | osc 0.0373 | val_bpb 1.661* | zeta 0.371 w0 1.087 | coeffs [ 0.05  0.   -0.    0.   -0.    0.    0.    0.  ] | 58,721 tok/s | 1339.3s (eta 51115s)
step 5000/188000 | lr 2.13e-04 | loss 1.0925 | ce 1.0900 | pde 0.00020 | thermo 0.00687 | quant 0.01516 | osc 0.0351 | val_bpb 1.645* | zeta 0.375 w0 1.091 | coeffs [ 0.051  0.     0.    -0.    -0.    -0.     0.    -0.   ] | 58,727 tok/s | 1394.9s (eta 51054s)
step 5200/188000 | lr 2.21e-04 | loss 1.1726 | ce 1.1703 | pde 0.00021 | thermo 0.00514 | quant 0.01492 | osc 0.0328 | val_bpb 1.633* | zeta 0.380 w0 1.095 | coeffs [ 0.052 -0.    -0.    -0.     0.    -0.    -0.    -0.   ] | 58,733 tok/s | 1450.6s (eta 50994s)
step 5400/188000 | lr 2.30e-04 | loss 1.1924 | ce 1.1901 | pde 0.00028 | thermo 0.00626 | quant 0.01522 | osc 0.0306 | val_bpb 1.623* | zeta 0.385 w0 1.099 | coeffs [ 0.052 -0.    -0.     0.     0.    -0.     0.     0.   ] | 58,738 tok/s | 1506.2s (eta 50933s)
step 5600/188000 | lr 2.38e-04 | loss 1.1310 | ce 1.1289 | pde 0.00020 | thermo 0.00526 | quant 0.01498 | osc 0.0284 | val_bpb 1.601* | zeta 0.390 w0 1.104 | coeffs [ 0.053  0.    -0.     0.     0.     0.    -0.    -0.   ] | 58,742 tok/s | 1561.9s (eta 50874s)
step 5800/188000 | lr 2.47e-04 | loss 1.1156 | ce 1.1136 | pde 0.00016 | thermo 0.00657 | quant 0.01503 | osc 0.0262 | val_bpb 1.593* | zeta 0.394 w0 1.108 | coeffs [ 0.053 -0.    -0.     0.    -0.     0.    -0.    -0.   ] | 58,746 tok/s | 1617.6s (eta 50814s)
step 6000/188000 | lr 2.55e-04 | loss 1.0702 | ce 1.0683 | pde 0.00014 | thermo 0.00542 | quant 0.01503 | osc 0.0241 | val_bpb 1.585* | zeta 0.399 w0 1.112 | coeffs [ 0.054  0.     0.     0.    -0.     0.    -0.    -0.   ] | 58,750 tok/s | 1673.3s (eta 50756s)
step 6200/188000 | lr 2.64e-04 | loss 1.0652 | ce 1.0634 | pde 0.00017 | thermo 0.00612 | quant 0.01536 | osc 0.0220 | val_bpb 1.570* | zeta 0.403 w0 1.117 | coeffs [ 0.054 -0.     0.     0.     0.    -0.     0.     0.   ] | 58,754 tok/s | 1728.9s (eta 50696s)
step 6400/188000 | lr 2.72e-04 | loss 1.1390 | ce 1.1373 | pde 0.00016 | thermo 0.00413 | quant 0.01491 | osc 0.0200 | val_bpb 1.558* | zeta 0.408 w0 1.121 | coeffs [ 0.054 -0.     0.     0.    -0.    -0.     0.    -0.   ] | 58,757 tok/s | 1784.6s (eta 50638s)
step 6600/188000 | lr 2.81e-04 | loss 1.0628 | ce 1.0613 | pde 0.00016 | thermo 0.00532 | quant 0.01517 | osc 0.0180 | val_bpb 1.550* | zeta 0.412 w0 1.126 | coeffs [ 0.054  0.    -0.     0.     0.     0.     0.     0.   ] | 58,761 tok/s | 1840.3s (eta 50579s)
step 6800/188000 | lr 2.89e-04 | loss 1.1158 | ce 1.1143 | pde 0.00019 | thermo 0.00617 | quant 0.01550 | osc 0.0162 | val_bpb 1.541* | zeta 0.417 w0 1.130 | coeffs [ 0.055  0.    -0.     0.     0.     0.    -0.     0.   ] | 58,763 tok/s | 1895.9s (eta 50521s)
step 7000/188000 | lr 2.98e-04 | loss 1.1269 | ce 1.1254 | pde 0.00021 | thermo 0.00606 | quant 0.01518 | osc 0.0146 | val_bpb 1.532* | zeta 0.421 w0 1.135 | coeffs [ 0.055 -0.    -0.     0.    -0.    -0.    -0.     0.   ] | 58,766 tok/s | 1951.6s (eta 50463s)
step 7200/188000 | lr 3.06e-04 | loss 1.1033 | ce 1.1019 | pde 0.00017 | thermo 0.00527 | quant 0.01499 | osc 0.0130 | val_bpb 1.530* | zeta 0.426 w0 1.139 | coeffs [ 0.055  0.    -0.     0.     0.     0.    -0.     0.   ] | 58,769 tok/s | 2007.3s (eta 50405s)
step 7400/188000 | lr 3.15e-04 | loss 1.0305 | ce 1.0292 | pde 0.00016 | thermo 0.00569 | quant 0.01496 | osc 0.0115 | val_bpb 1.525* | zeta 0.430 w0 1.143 | coeffs [ 0.055  0.    -0.     0.     0.    -0.     0.    -0.   ] | 58,771 tok/s | 2062.9s (eta 50347s)
step 7600/188000 | lr 3.23e-04 | loss 1.0814 | ce 1.0803 | pde 0.00014 | thermo 0.00576 | quant 0.01505 | osc 0.0102 | val_bpb 1.512* | zeta 0.434 w0 1.146 | coeffs [ 0.055  0.    -0.    -0.     0.    -0.     0.    -0.   ] | 58,773 tok/s | 2118.6s (eta 50289s)
step 7800/188000 | lr 3.32e-04 | loss 1.0329 | ce 1.0317 | pde 0.00016 | thermo 0.00542 | quant 0.01505 | osc 0.0090 | val_bpb 1.503* | zeta 0.438 w0 1.149 | coeffs [ 0.055 -0.     0.    -0.     0.    -0.    -0.    -0.   ] | 58,775 tok/s | 2174.3s (eta 50233s)
step 8000/188000 | lr 3.40e-04 | loss 1.1033 | ce 1.1023 | pde 0.00015 | thermo 0.00441 | quant 0.01502 | osc 0.0080 | val_bpb 1.494* | zeta 0.442 w0 1.152 | coeffs [ 0.056 -0.     0.    -0.     0.    -0.    -0.    -0.   ] | 58,776 tok/s | 2230.0s (eta 50175s)
step 8200/188000 | lr 3.49e-04 | loss 1.0258 | ce 1.0248 | pde 0.00015 | thermo 0.00502 | quant 0.01495 | osc 0.0070 | val_bpb 1.493* | zeta 0.445 w0 1.154 | coeffs [ 0.056  0.     0.     0.     0.    -0.     0.    -0.   ] | 58,779 tok/s | 2285.7s (eta 50118s)
step 8400/188000 | lr 3.57e-04 | loss 1.0166 | ce 1.0156 | pde 0.00018 | thermo 0.00567 | quant 0.01487 | osc 0.0063 | val_bpb 1.484* | zeta 0.448 w0 1.156 | coeffs [ 0.056  0.     0.     0.     0.    -0.     0.    -0.   ] | 58,781 tok/s | 2341.3s (eta 50060s)
step 8600/188000 | lr 3.66e-04 | loss 0.9691 | ce 0.9682 | pde 0.00013 | thermo 0.00527 | quant 0.01492 | osc 0.0055 | val_bpb 1.479* | zeta 0.451 w0 1.157 | coeffs [ 0.056  0.    -0.    -0.     0.    -0.     0.     0.   ] | 58,783 tok/s | 2397.0s (eta 50003s)
step 8800/188000 | lr 3.74e-04 | loss 1.0707 | ce 1.0698 | pde 0.00019 | thermo 0.00556 | quant 0.01499 | osc 0.0050 | val_bpb 1.477* | zeta 0.453 w0 1.158 | coeffs [ 0.056  0.    -0.     0.     0.    -0.     0.    -0.   ] | 58,784 tok/s | 2452.7s (eta 49946s)
step 9000/188000 | lr 3.83e-04 | loss 1.0207 | ce 1.0198 | pde 0.00018 | thermo 0.00714 | quant 0.01509 | osc 0.0045 | val_bpb 1.468* | zeta 0.455 w0 1.158 | coeffs [ 0.056 -0.     0.    -0.     0.     0.    -0.     0.   ] | 58,786 tok/s | 2508.4s (eta 49888s)
step 9200/188000 | lr 3.91e-04 | loss 1.0650 | ce 1.0641 | pde 0.00029 | thermo 0.00676 | quant 0.01492 | osc 0.0041 | val_bpb 1.463* | zeta 0.458 w0 1.159 | coeffs [ 0.056 -0.    -0.    -0.     0.     0.     0.     0.   ] | 58,788 tok/s | 2564.0s (eta 49831s)
step 9400/188000 | lr 4.00e-04 | loss 0.9661 | ce 0.9652 | pde 0.00015 | thermo 0.00576 | quant 0.01490 | osc 0.0037 | val_bpb 1.462* | zeta 0.459 w0 1.158 | coeffs [ 0.056 -0.    -0.    -0.     0.    -0.     0.    -0.   ] | 58,789 tok/s | 2619.7s (eta 49774s)
step 9600/188000 | lr 4.09e-04 | loss 1.0157 | ce 1.0149 | pde 0.00017 | thermo 0.00708 | quant 0.01493 | osc 0.0034 | val_bpb 1.455* | zeta 0.461 w0 1.158 | coeffs [ 0.056  0.     0.    -0.     0.     0.     0.    -0.   ] | 58,790 tok/s | 2675.4s (eta 49718s)
step 9800/188000 | lr 4.17e-04 | loss 1.1157 | ce 1.1149 | pde 0.00017 | thermo 0.00708 | quant 0.01482 | osc 0.0032 | val_bpb 1.448* | zeta 0.462 w0 1.158 | coeffs [ 0.055  0.    -0.     0.     0.    -0.     0.     0.   ] | 58,792 tok/s | 2731.1s (eta 49661s)
step 10000/188000 | lr 4.26e-04 | loss 1.0026 | ce 1.0018 | pde 0.00015 | thermo 0.00679 | quant 0.01476 | osc 0.0030 | val_bpb 1.445* | zeta 0.463 w0 1.158 | coeffs [ 0.055 -0.    -0.     0.     0.    -0.     0.     0.   ] | 58,793 tok/s | 2786.7s (eta 49604s)
step 10200/188000 | lr 4.34e-04 | loss 1.0816 | ce 1.0809 | pde 0.00014 | thermo 0.00624 | quant 0.01480 | osc 0.0028 | val_bpb 1.444* | zeta 0.464 w0 1.157 | coeffs [ 0.055 -0.     0.     0.     0.    -0.     0.    -0.   ] | 58,794 tok/s | 2842.4s (eta 49547s)
step 10400/188000 | lr 4.43e-04 | loss 0.9981 | ce 0.9974 | pde 0.00014 | thermo 0.00713 | quant 0.01486 | osc 0.0025 | val_bpb 1.440* | zeta 0.465 w0 1.157 | coeffs [ 0.054 -0.    -0.    -0.     0.     0.    -0.    -0.   ] | 58,795 tok/s | 2898.1s (eta 49490s)
step 10600/188000 | lr 4.51e-04 | loss 0.9488 | ce 0.9481 | pde 0.00103 | thermo 0.00617 | quant 0.01476 | osc 0.0024 | val_bpb 1.435* | zeta 0.467 w0 1.155 | coeffs [ 0.053 -0.    -0.    -0.     0.     0.    -0.     0.   ] | 58,796 tok/s | 2953.8s (eta 49434s)
step 10800/188000 | lr 4.60e-04 | loss 0.9441 | ce 0.9434 | pde 0.00013 | thermo 0.00639 | quant 0.01492 | osc 0.0023 | val_bpb 1.431* | zeta 0.468 w0 1.154 | coeffs [ 0.053 -0.     0.    -0.     0.    -0.     0.    -0.   ] | 58,798 tok/s | 3009.4s (eta 49377s)
step 11000/188000 | lr 4.68e-04 | loss 0.9906 | ce 0.9899 | pde 0.00016 | thermo 0.00691 | quant 0.01472 | osc 0.0021 | val_bpb 1.427* | zeta 0.470 w0 1.153 | coeffs [ 0.052  0.    -0.     0.     0.    -0.     0.     0.   ] | 58,799 tok/s | 3065.1s (eta 49320s)
step 11200/188000 | lr 4.77e-04 | loss 1.0056 | ce 1.0048 | pde 0.00013 | thermo 0.00615 | quant 0.01457 | osc 0.0020 | val_bpb 1.427* | zeta 0.471 w0 1.151 | coeffs [ 0.051 -0.     0.    -0.     0.     0.     0.    -0.   ] | 58,800 tok/s | 3120.7s (eta 49263s)
step 11400/188000 | lr 4.85e-04 | loss 0.9618 | ce 0.9611 | pde 0.00013 | thermo 0.00575 | quant 0.01461 | osc 0.0018 | val_bpb 1.421* | zeta 0.472 w0 1.150 | coeffs [ 0.05 -0.   -0.   -0.    0.    0.    0.    0.  ] | 58,801 tok/s | 3176.4s (eta 49207s)
step 11600/188000 | lr 4.94e-04 | loss 1.0086 | ce 1.0080 | pde 0.00013 | thermo 0.00670 | quant 0.01472 | osc 0.0017 | val_bpb 1.417* | zeta 0.474 w0 1.147 | coeffs [ 0.05  0.   -0.    0.    0.   -0.   -0.    0.  ] | 58,802 tok/s | 3232.1s (eta 49150s)
step 11800/188000 | lr 5.02e-04 | loss 0.9810 | ce 0.9803 | pde 0.00126 | thermo 0.00643 | quant 0.01465 | osc 0.0016 | val_bpb 1.416* | zeta 0.475 w0 1.146 | coeffs [ 0.049 -0.     0.    -0.     0.     0.    -0.    -0.   ] | 58,803 tok/s | 3287.8s (eta 49094s)
step 12000/188000 | lr 5.11e-04 | loss 1.0406 | ce 1.0399 | pde 0.00013 | thermo 0.00607 | quant 0.01474 | osc 0.0015 | val_bpb 1.416* | zeta 0.476 w0 1.143 | coeffs [ 0.047 -0.    -0.    -0.     0.     0.     0.    -0.   ] | 58,804 tok/s | 3343.4s (eta 49037s)
step 12200/188000 | lr 5.19e-04 | loss 1.0071 | ce 1.0065 | pde 0.00013 | thermo 0.00632 | quant 0.01467 | osc 0.0014 | val_bpb 1.410* | zeta 0.478 w0 1.141 | coeffs [ 0.046  0.     0.     0.     0.    -0.    -0.     0.   ] | 58,805 tok/s | 3399.1s (eta 48980s)
step 12400/188000 | lr 5.28e-04 | loss 0.9613 | ce 0.9606 | pde 0.00028 | thermo 0.00719 | quant 0.01465 | osc 0.0014 | val_bpb 1.404* | zeta 0.480 w0 1.139 | coeffs [ 0.045 -0.     0.     0.     0.    -0.     0.    -0.   ] | 58,806 tok/s | 3454.8s (eta 48924s)
step 12600/188000 | lr 5.36e-04 | loss 0.9145 | ce 0.9138 | pde 0.00012 | thermo 0.00666 | quant 0.01457 | osc 0.0013 | val_bpb 1.408 | zeta 0.480 w0 1.137 | coeffs [ 0.044  0.     0.    -0.     0.     0.    -0.     0.   ] | 58,807 tok/s | 3510.4s (eta 48867s)
step 12800/188000 | lr 5.45e-04 | loss 1.0068 | ce 1.0062 | pde 0.00017 | thermo 0.00754 | quant 0.01467 | osc 0.0012 | val_bpb 1.403* | zeta 0.484 w0 1.134 | coeffs [ 0.042 -0.    -0.     0.     0.    -0.     0.    -0.   ] | 58,813 tok/s | 3565.8s (eta 48807s)
step 13000/188000 | lr 5.53e-04 | loss 1.0084 | ce 1.0078 | pde 0.00014 | thermo 0.00709 | quant 0.01448 | osc 0.0012 | val_bpb 1.401* | zeta 0.485 w0 1.132 | coeffs [ 0.041  0.    -0.     0.     0.     0.    -0.    -0.   ] | 58,814 tok/s | 3621.5s (eta 48751s)
step 13200/188000 | lr 5.62e-04 | loss 0.9819 | ce 0.9812 | pde 0.00011 | thermo 0.00754 | quant 0.01459 | osc 0.0011 | val_bpb 1.402 | zeta 0.486 w0 1.129 | coeffs [ 0.039  0.     0.    -0.     0.     0.     0.     0.   ] | 58,814 tok/s | 3677.1s (eta 48694s)
step 13400/188000 | lr 5.70e-04 | loss 0.9680 | ce 0.9674 | pde 0.00014 | thermo 0.00658 | quant 0.01449 | osc 0.0010 | val_bpb 1.395* | zeta 0.488 w0 1.127 | coeffs [ 0.038  0.     0.     0.     0.     0.     0.    -0.   ] | 58,820 tok/s | 3732.5s (eta 48634s)
step 13600/188000 | lr 5.79e-04 | loss 1.0864 | ce 1.0858 | pde 0.00013 | thermo 0.00700 | quant 0.01465 | osc 0.0010 | val_bpb 1.394* | zeta 0.491 w0 1.123 | coeffs [ 0.036 -0.     0.     0.     0.    -0.     0.    -0.   ] | 58,820 tok/s | 3788.2s (eta 48578s)
step 13800/188000 | lr 5.87e-04 | loss 1.0344 | ce 1.0338 | pde 0.00011 | thermo 0.00737 | quant 0.01463 | osc 0.0009 | val_bpb 1.396 | zeta 0.493 w0 1.120 | coeffs [ 0.034 -0.     0.    -0.     0.    -0.     0.     0.   ] | 58,821 tok/s | 3843.8s (eta 48522s)
step 14000/188000 | lr 5.96e-04 | loss 0.9209 | ce 0.9203 | pde 0.00015 | thermo 0.00734 | quant 0.01458 | osc 0.0009 | val_bpb 1.392* | zeta 0.495 w0 1.117 | coeffs [ 0.032  0.     0.    -0.     0.    -0.     0.     0.   ] | 58,826 tok/s | 3899.2s (eta 48462s)
step 14200/188000 | lr 6.04e-04 | loss 0.9753 | ce 0.9747 | pde 0.00013 | thermo 0.00771 | quant 0.01449 | osc 0.0008 | val_bpb 1.389* | zeta 0.496 w0 1.113 | coeffs [ 0.03 -0.   -0.   -0.    0.    0.   -0.   -0.  ] | 58,826 tok/s | 3954.9s (eta 48406s)
step 14400/188000 | lr 6.13e-04 | loss 0.9795 | ce 0.9789 | pde 0.00011 | thermo 0.00745 | quant 0.01472 | osc 0.0008 | val_bpb 1.389 | zeta 0.499 w0 1.111 | coeffs [ 0.028 -0.    -0.     0.     0.     0.     0.    -0.   ] | 58,826 tok/s | 4010.6s (eta 48350s)
step 14600/188000 | lr 6.21e-04 | loss 1.0088 | ce 1.0082 | pde 0.00011 | thermo 0.00782 | quant 0.01445 | osc 0.0007 | val_bpb 1.387* | zeta 0.501 w0 1.107 | coeffs [ 0.025 -0.     0.    -0.     0.     0.     0.     0.   ] | 58,831 tok/s | 4066.0s (eta 48290s)
step 14800/188000 | lr 6.30e-04 | loss 0.9632 | ce 0.9626 | pde 0.00013 | thermo 0.00710 | quant 0.01465 | osc 0.0007 | val_bpb 1.383* | zeta 0.503 w0 1.103 | coeffs [ 0.023  0.    -0.    -0.     0.     0.     0.    -0.   ] | 58,831 tok/s | 4121.7s (eta 48235s)
step 15000/188000 | lr 6.38e-04 | loss 0.9073 | ce 0.9068 | pde 0.00040 | thermo 0.00785 | quant 0.01442 | osc 0.0007 | val_bpb 1.383* | zeta 0.505 w0 1.100 | coeffs [ 0.02 -0.   -0.    0.    0.   -0.    0.   -0.  ] | 58,832 tok/s | 4177.3s (eta 48179s)
step 15200/188000 | lr 6.47e-04 | loss 0.9010 | ce 0.9004 | pde 0.00015 | thermo 0.00692 | quant 0.01460 | osc 0.0006 | val_bpb 1.377* | zeta 0.507 w0 1.097 | coeffs [ 0.018  0.    -0.     0.     0.    -0.     0.     0.   ] | 58,832 tok/s | 4233.0s (eta 48123s)
step 15400/188000 | lr 6.55e-04 | loss 1.0335 | ce 1.0329 | pde 0.00014 | thermo 0.00734 | quant 0.01447 | osc 0.0006 | val_bpb 1.375* | zeta 0.510 w0 1.093 | coeffs [ 0.015  0.     0.     0.     0.    -0.    -0.    -0.   ] | 58,832 tok/s | 4288.7s (eta 48067s)
step 15600/188000 | lr 6.64e-04 | loss 0.9543 | ce 0.9537 | pde 0.00016 | thermo 0.00764 | quant 0.01440 | osc 0.0006 | val_bpb 1.375* | zeta 0.514 w0 1.089 | coeffs [ 0.012  0.    -0.    -0.     0.     0.     0.    -0.   ] | 58,832 tok/s | 4344.4s (eta 48011s)
step 15800/188000 | lr 6.72e-04 | loss 0.9113 | ce 0.9107 | pde 0.00014 | thermo 0.00711 | quant 0.01461 | osc 0.0006 | val_bpb 1.371* | zeta 0.515 w0 1.085 | coeffs [ 0.009  0.     0.     0.     0.     0.    -0.     0.   ] | 58,833 tok/s | 4400.1s (eta 47955s)
step 16000/188000 | lr 6.81e-04 | loss 0.9286 | ce 0.9280 | pde 0.00016 | thermo 0.00726 | quant 0.01445 | osc 0.0007 | val_bpb 1.373 | zeta 0.518 w0 1.081 | coeffs [ 0.005  0.    -0.    -0.     0.     0.    -0.    -0.   ] | 58,833 tok/s | 4455.7s (eta 47899s)
step 16200/188000 | lr 6.89e-04 | loss 1.0250 | ce 1.0245 | pde 0.00013 | thermo 0.00741 | quant 0.01456 | osc 0.0007 | val_bpb 1.365* | zeta 0.522 w0 1.077 | coeffs [ 0.002  0.     0.     0.     0.    -0.     0.     0.   ] | 58,837 tok/s | 4511.1s (eta 47840s)
step 16400/188000 | lr 6.98e-04 | loss 0.9929 | ce 0.9923 | pde 0.00066 | thermo 0.00692 | quant 0.01464 | osc 0.0006 | val_bpb 1.367 | zeta 0.524 w0 1.073 | coeffs [-0.  0. -0.  0.  0.  0.  0.  0.] | 58,837 tok/s | 4566.8s (eta 47784s)
step 16600/188000 | lr 7.06e-04 | loss 0.9049 | ce 0.9043 | pde 0.00013 | thermo 0.00673 | quant 0.01458 | osc 0.0006 | val_bpb 1.363* | zeta 0.527 w0 1.069 | coeffs [ 0. -0. -0.  0.  0.  0.  0. -0.] | 58,841 tok/s | 4622.2s (eta 47725s)
step 16800/188000 | lr 7.15e-04 | loss 0.8948 | ce 0.8942 | pde 0.00012 | thermo 0.00743 | quant 0.01448 | osc 0.0006 | val_bpb 1.366 | zeta 0.530 w0 1.066 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 58,841 tok/s | 4677.9s (eta 47670s)
step 17000/188000 | lr 7.23e-04 | loss 0.9730 | ce 0.9724 | pde 0.00012 | thermo 0.00690 | quant 0.01459 | osc 0.0006 | val_bpb 1.367 | zeta 0.533 w0 1.061 | coeffs [-0.  0. -0. -0.  0.  0. -0.  0.] | 58,845 tok/s | 4733.2s (eta 47611s)
step 17200/188000 | lr 7.32e-04 | loss 0.9405 | ce 0.9400 | pde 0.00018 | thermo 0.00774 | quant 0.01453 | osc 0.0006 | val_bpb 1.363 | zeta 0.535 w0 1.058 | coeffs [-0. -0. -0. -0.  0. -0. -0. -0.] | 58,849 tok/s | 4788.6s (eta 47552s)
step 17400/188000 | lr 7.40e-04 | loss 0.9739 | ce 0.9734 | pde 0.00014 | thermo 0.00711 | quant 0.01458 | osc 0.0007 | val_bpb 1.365 | zeta 0.539 w0 1.054 | coeffs [ 0. -0. -0. -0.  0.  0.  0.  0.] | 58,853 tok/s | 4844.0s (eta 47493s)
step 17600/188000 | lr 7.49e-04 | loss 1.0309 | ce 1.0303 | pde 0.00013 | thermo 0.00861 | quant 0.01436 | osc 0.0007 | val_bpb 1.364 | zeta 0.542 w0 1.050 | coeffs [-0.  0. -0. -0.  0.  0.  0.  0.] | 58,856 tok/s | 4899.4s (eta 47435s)
step 17800/188000 | lr 7.57e-04 | loss 0.9159 | ce 0.9154 | pde 0.00013 | thermo 0.00761 | quant 0.01438 | osc 0.0008 | val_bpb 1.360* | zeta 0.545 w0 1.047 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 58,860 tok/s | 4954.7s (eta 47376s)
step 18000/188000 | lr 7.66e-04 | loss 0.8935 | ce 0.8930 | pde 0.00015 | thermo 0.00732 | quant 0.01456 | osc 0.0008 | val_bpb 1.356* | zeta 0.547 w0 1.044 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 58,860 tok/s | 5010.4s (eta 47321s)
step 18200/188000 | lr 7.74e-04 | loss 0.9248 | ce 0.9242 | pde 0.00017 | thermo 0.00783 | quant 0.01453 | osc 0.0008 | val_bpb 1.357 | zeta 0.551 w0 1.040 | coeffs [ 0.  0. -0. -0.  0.  0. -0. -0.] | 58,860 tok/s | 5066.1s (eta 47265s)
step 18400/188000 | lr 7.83e-04 | loss 0.9531 | ce 0.9526 | pde 0.00017 | thermo 0.00767 | quant 0.01449 | osc 0.0008 | val_bpb 1.356* | zeta 0.554 w0 1.037 | coeffs [ 0. -0. -0. -0.  0.  0. -0.  0.] | 58,863 tok/s | 5121.5s (eta 47207s)
step 18600/188000 | lr 7.91e-04 | loss 0.9813 | ce 0.9808 | pde 0.00012 | thermo 0.00747 | quant 0.01449 | osc 0.0010 | val_bpb 1.352* | zeta 0.556 w0 1.034 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 58,863 tok/s | 5177.2s (eta 47151s)
step 18800/188000 | lr 8.00e-04 | loss 0.9375 | ce 0.9369 | pde 0.00012 | thermo 0.00787 | quant 0.01450 | osc 0.0008 | val_bpb 1.351* | zeta 0.560 w0 1.031 | coeffs [ 0.  0. -0. -0.  0. -0. -0. -0.] | 58,863 tok/s | 5232.8s (eta 47095s)
step 19000/188000 | lr 8.00e-04 | loss 0.9346 | ce 0.9340 | pde 0.00011 | thermo 0.00786 | quant 0.01448 | osc 0.0008 | val_bpb 1.352 | zeta 0.563 w0 1.027 | coeffs [ 0. -0.  0. -0.  0. -0.  0.  0.] | 58,863 tok/s | 5288.5s (eta 47040s)
step 19200/188000 | lr 8.00e-04 | loss 0.9194 | ce 0.9188 | pde 0.00018 | thermo 0.00636 | quant 0.01449 | osc 0.0008 | val_bpb 1.350* | zeta 0.566 w0 1.024 | coeffs [ 0. -0. -0. -0.  0. -0.  0. -0.] | 58,866 tok/s | 5343.9s (eta 46981s)
step 19400/188000 | lr 8.00e-04 | loss 0.9525 | ce 0.9519 | pde 0.00019 | thermo 0.00853 | quant 0.01442 | osc 0.0007 | val_bpb 1.347* | zeta 0.569 w0 1.021 | coeffs [-0. -0.  0. -0.  0. -0. -0. -0.] | 58,866 tok/s | 5399.5s (eta 46926s)
step 19600/188000 | lr 8.00e-04 | loss 0.8833 | ce 0.8827 | pde 0.00021 | thermo 0.00798 | quant 0.01445 | osc 0.0007 | val_bpb 1.344* | zeta 0.571 w0 1.017 | coeffs [ 0. -0.  0. -0.  0. -0.  0.  0.] | 58,866 tok/s | 5455.2s (eta 46870s)
step 19800/188000 | lr 8.00e-04 | loss 0.9453 | ce 0.9447 | pde 0.00012 | thermo 0.00787 | quant 0.01440 | osc 0.0008 | val_bpb 1.345 | zeta 0.575 w0 1.015 | coeffs [-0. -0.  0. -0.  0.  0.  0. -0.] | 58,866 tok/s | 5510.9s (eta 46815s)
step 20000/188000 | lr 8.00e-04 | loss 0.8634 | ce 0.8628 | pde 0.00012 | thermo 0.00839 | quant 0.01443 | osc 0.0008 | val_bpb 1.340* | zeta 0.577 w0 1.012 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 58,869 tok/s | 5566.3s (eta 46757s)
step 20200/188000 | lr 8.00e-04 | loss 0.9842 | ce 0.9837 | pde 0.00018 | thermo 0.00679 | quant 0.01448 | osc 0.0007 | val_bpb 1.337* | zeta 0.580 w0 1.009 | coeffs [-0. -0. -0. -0.  0. -0. -0. -0.] | 58,869 tok/s | 5621.9s (eta 46701s)
step 20400/188000 | lr 8.00e-04 | loss 0.8897 | ce 0.8892 | pde 0.00018 | thermo 0.00759 | quant 0.01433 | osc 0.0007 | val_bpb 1.340 | zeta 0.582 w0 1.006 | coeffs [-0.  0.  0. -0.  0. -0.  0. -0.] | 58,869 tok/s | 5677.6s (eta 46645s)
step 20600/188000 | lr 8.00e-04 | loss 0.9692 | ce 0.9686 | pde 0.00015 | thermo 0.00747 | quant 0.01427 | osc 0.0007 | val_bpb 1.337 | zeta 0.586 w0 1.003 | coeffs [ 0.  0. -0. -0.  0. -0. -0. -0.] | 58,872 tok/s | 5733.0s (eta 46588s)
step 20800/188000 | lr 8.00e-04 | loss 0.9769 | ce 0.9764 | pde 0.00014 | thermo 0.00785 | quant 0.01436 | osc 0.0006 | val_bpb 1.338 | zeta 0.589 w0 1.000 | coeffs [ 0.  0.  0. -0.  0.  0. -0.  0.] | 58,874 tok/s | 5788.4s (eta 46530s)
step 21000/188000 | lr 8.00e-04 | loss 0.8552 | ce 0.8547 | pde 0.00016 | thermo 0.00757 | quant 0.01436 | osc 0.0005 | val_bpb 1.334* | zeta 0.590 w0 0.998 | coeffs [ 0. -0.  0.  0.  0. -0.  0.  0.] | 58,877 tok/s | 5843.7s (eta 46472s)
step 21200/188000 | lr 8.00e-04 | loss 0.9436 | ce 0.9430 | pde 0.00016 | thermo 0.00767 | quant 0.01443 | osc 0.0005 | val_bpb 1.328* | zeta 0.593 w0 0.996 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 58,877 tok/s | 5899.4s (eta 46416s)
step 21400/188000 | lr 8.00e-04 | loss 0.9434 | ce 0.9428 | pde 0.00015 | thermo 0.00883 | quant 0.01433 | osc 0.0005 | val_bpb 1.327* | zeta 0.596 w0 0.992 | coeffs [ 0.  0.  0.  0.  0. -0. -0.  0.] | 58,877 tok/s | 5955.1s (eta 46361s)
step 21600/188000 | lr 7.99e-04 | loss 0.9067 | ce 0.9062 | pde 0.00014 | thermo 0.00740 | quant 0.01451 | osc 0.0005 | val_bpb 1.325* | zeta 0.596 w0 0.990 | coeffs [-0. -0. -0.  0.  0. -0. -0.  0.] | 58,877 tok/s | 6010.8s (eta 46305s)
step 21800/188000 | lr 7.99e-04 | loss 0.9605 | ce 0.9600 | pde 0.00016 | thermo 0.00637 | quant 0.01439 | osc 0.0005 | val_bpb 1.328 | zeta 0.600 w0 0.988 | coeffs [-0.  0. -0.  0.  0. -0.  0. -0.] | 58,876 tok/s | 6066.5s (eta 46250s)
step 22000/188000 | lr 7.99e-04 | loss 0.8799 | ce 0.8794 | pde 0.00015 | thermo 0.00739 | quant 0.01436 | osc 0.0005 | val_bpb 1.327 | zeta 0.603 w0 0.986 | coeffs [-0. -0. -0.  0.  0.  0.  0. -0.] | 58,879 tok/s | 6121.9s (eta 46192s)
step 22200/188000 | lr 7.99e-04 | loss 0.9223 | ce 0.9218 | pde 0.00039 | thermo 0.00846 | quant 0.01427 | osc 0.0005 | val_bpb 1.322* | zeta 0.606 w0 0.984 | coeffs [-0. -0.  0.  0.  0. -0.  0. -0.] | 58,882 tok/s | 6177.2s (eta 46134s)
step 22400/188000 | lr 7.99e-04 | loss 0.9855 | ce 0.9850 | pde 0.00011 | thermo 0.00765 | quant 0.01420 | osc 0.0006 | val_bpb 1.321* | zeta 0.606 w0 0.982 | coeffs [-0.  0.  0. -0.  0. -0.  0. -0.] | 58,881 tok/s | 6232.9s (eta 46079s)
step 22600/188000 | lr 7.99e-04 | loss 0.9561 | ce 0.9555 | pde 0.00014 | thermo 0.00840 | quant 0.01422 | osc 0.0007 | val_bpb 1.321* | zeta 0.609 w0 0.979 | coeffs [ 0. -0.  0.  0.  0. -0.  0.  0.] | 58,881 tok/s | 6288.6s (eta 46023s)
step 22800/188000 | lr 7.99e-04 | loss 0.9492 | ce 0.9486 | pde 0.00013 | thermo 0.00806 | quant 0.01430 | osc 0.0006 | val_bpb 1.317* | zeta 0.611 w0 0.977 | coeffs [-0.  0.  0.  0.  0.  0.  0. -0.] | 58,881 tok/s | 6344.2s (eta 45968s)
step 23000/188000 | lr 7.99e-04 | loss 0.9470 | ce 0.9464 | pde 0.00014 | thermo 0.00703 | quant 0.01431 | osc 0.0006 | val_bpb 1.316* | zeta 0.617 w0 0.975 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 58,881 tok/s | 6399.9s (eta 45912s)
step 23200/188000 | lr 7.99e-04 | loss 0.7516 | ce 0.7511 | pde 0.00011 | thermo 0.00772 | quant 0.01424 | osc 0.0006 | val_bpb 1.322 | zeta 0.613 w0 0.977 | coeffs [ 0.  0.  0. -0.  0. -0.  0.  0.] | 58,881 tok/s | 6455.6s (eta 45857s)
step 23400/188000 | lr 7.99e-04 | loss 0.8658 | ce 0.8653 | pde 0.00014 | thermo 0.00730 | quant 0.01439 | osc 0.0005 | val_bpb 1.316 | zeta 0.614 w0 0.974 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 58,883 tok/s | 6511.0s (eta 45799s)
step 23600/188000 | lr 7.98e-04 | loss 0.9897 | ce 0.9892 | pde 0.00011 | thermo 0.00800 | quant 0.01416 | osc 0.0006 | val_bpb 1.311* | zeta 0.620 w0 0.972 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 58,886 tok/s | 6566.3s (eta 45742s)
step 23800/188000 | lr 7.98e-04 | loss 0.9380 | ce 0.9374 | pde 0.00017 | thermo 0.00709 | quant 0.01437 | osc 0.0006 | val_bpb 1.311* | zeta 0.625 w0 0.968 | coeffs [ 0.  0. -0. -0.  0. -0.  0.  0.] | 58,885 tok/s | 6622.0s (eta 45686s)
step 24000/188000 | lr 7.98e-04 | loss 0.8004 | ce 0.7999 | pde 0.00012 | thermo 0.00885 | quant 0.01417 | osc 0.0005 | val_bpb 1.314 | zeta 0.624 w0 0.966 | coeffs [ 0.  0.  0.  0.  0.  0. -0. -0.] | 58,885 tok/s | 6677.7s (eta 45631s)
step 24200/188000 | lr 7.98e-04 | loss 0.9753 | ce 0.9748 | pde 0.00016 | thermo 0.00799 | quant 0.01429 | osc 0.0004 | val_bpb 1.307* | zeta 0.626 w0 0.964 | coeffs [ 0.  0. -0. -0.  0. -0.  0.  0.] | 58,888 tok/s | 6733.0s (eta 45573s)
step 24400/188000 | lr 7.98e-04 | loss 0.8470 | ce 0.8465 | pde 0.00014 | thermo 0.00816 | quant 0.01438 | osc 0.0004 | val_bpb 1.305* | zeta 0.628 w0 0.962 | coeffs [ 0. -0.  0.  0.  0.  0.  0.  0.] | 58,887 tok/s | 6788.7s (eta 45518s)
step 24600/188000 | lr 7.98e-04 | loss 0.9010 | ce 0.9005 | pde 0.00014 | thermo 0.00790 | quant 0.01422 | osc 0.0004 | val_bpb 1.312 | zeta 0.631 w0 0.960 | coeffs [ 0.  0.  0.  0.  0. -0. -0. -0.] | 58,887 tok/s | 6844.4s (eta 45462s)
step 24800/188000 | lr 7.98e-04 | loss 0.7742 | ce 0.7737 | pde 0.00019 | thermo 0.00915 | quant 0.01402 | osc 0.0004 | val_bpb 1.306 | zeta 0.632 w0 0.957 | coeffs [-0. -0. -0.  0.  0. -0.  0.  0.] | 58,889 tok/s | 6899.8s (eta 45405s)
step 25000/188000 | lr 7.97e-04 | loss 0.8936 | ce 0.8931 | pde 0.00016 | thermo 0.00898 | quant 0.01405 | osc 0.0004 | val_bpb 1.305* | zeta 0.635 w0 0.954 | coeffs [ 0. -0. -0. -0.  0.  0.  0.  0.] | 58,892 tok/s | 6955.1s (eta 45348s)
step 25200/188000 | lr 7.97e-04 | loss 0.8343 | ce 0.8338 | pde 0.00018 | thermo 0.00757 | quant 0.01426 | osc 0.0004 | val_bpb 1.302* | zeta 0.636 w0 0.953 | coeffs [-0.  0.  0. -0.  0. -0.  0.  0.] | 58,891 tok/s | 7010.8s (eta 45292s)
step 25400/188000 | lr 7.97e-04 | loss 0.9399 | ce 0.9394 | pde 0.00018 | thermo 0.00918 | quant 0.01421 | osc 0.0003 | val_bpb 1.298* | zeta 0.640 w0 0.949 | coeffs [-0. -0. -0.  0.  0. -0. -0.  0.] | 58,891 tok/s | 7066.5s (eta 45237s)
step 25600/188000 | lr 7.97e-04 | loss 0.8663 | ce 0.8657 | pde 0.00016 | thermo 0.00887 | quant 0.01413 | osc 0.0004 | val_bpb 1.298* | zeta 0.642 w0 0.947 | coeffs [-0.  0.  0.  0.  0. -0.  0.  0.] | 58,891 tok/s | 7122.2s (eta 45181s)
step 25800/188000 | lr 7.97e-04 | loss 0.8270 | ce 0.8265 | pde 0.00017 | thermo 0.00818 | quant 0.01420 | osc 0.0003 | val_bpb 1.299 | zeta 0.645 w0 0.945 | coeffs [-0.  0. -0.  0.  0.  0.  0. -0.] | 58,891 tok/s | 7177.8s (eta 45126s)
step 26000/188000 | lr 7.96e-04 | loss 0.9920 | ce 0.9915 | pde 0.00012 | thermo 0.00790 | quant 0.01405 | osc 0.0003 | val_bpb 1.292* | zeta 0.647 w0 0.942 | coeffs [ 0.  0. -0. -0.  0.  0.  0. -0.] | 58,893 tok/s | 7233.2s (eta 45068s)
step 26200/188000 | lr 7.96e-04 | loss 0.9073 | ce 0.9068 | pde 0.00021 | thermo 0.00820 | quant 0.01414 | osc 0.0003 | val_bpb 1.294 | zeta 0.649 w0 0.940 | coeffs [-0.  0. -0. -0.  0. -0. -0. -0.] | 58,893 tok/s | 7288.9s (eta 45013s)
step 26400/188000 | lr 7.96e-04 | loss 0.8754 | ce 0.8749 | pde 0.00014 | thermo 0.00821 | quant 0.01412 | osc 0.0003 | val_bpb 1.293 | zeta 0.651 w0 0.938 | coeffs [ 0.  0.  0. -0.  0.  0.  0. -0.] | 58,895 tok/s | 7344.2s (eta 44956s)
step 26600/188000 | lr 7.96e-04 | loss 0.8969 | ce 0.8964 | pde 0.00016 | thermo 0.00766 | quant 0.01415 | osc 0.0003 | val_bpb 1.290* | zeta 0.655 w0 0.936 | coeffs [ 0. -0. -0.  0.  0. -0. -0.  0.] | 58,897 tok/s | 7399.6s (eta 44898s)
step 26800/188000 | lr 7.96e-04 | loss 0.8207 | ce 0.8202 | pde 0.00018 | thermo 0.00845 | quant 0.01428 | osc 0.0004 | val_bpb 1.291 | zeta 0.656 w0 0.934 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 58,897 tok/s | 7455.3s (eta 44843s)
step 27000/188000 | lr 7.95e-04 | loss 0.8198 | ce 0.8193 | pde 0.00018 | thermo 0.00799 | quant 0.01417 | osc 0.0004 | val_bpb 1.290* | zeta 0.657 w0 0.932 | coeffs [-0. -0.  0. -0.  0.  0. -0. -0.] | 58,899 tok/s | 7510.6s (eta 44786s)
step 27200/188000 | lr 7.95e-04 | loss 0.8151 | ce 0.8146 | pde 0.00024 | thermo 0.00883 | quant 0.01411 | osc 0.0003 | val_bpb 1.290 | zeta 0.661 w0 0.929 | coeffs [-0.  0.  0.  0.  0.  0. -0. -0.] | 58,898 tok/s | 7566.3s (eta 44730s)
step 27400/188000 | lr 7.95e-04 | loss 0.8623 | ce 0.8618 | pde 0.00014 | thermo 0.00891 | quant 0.01422 | osc 0.0003 | val_bpb 1.292 | zeta 0.662 w0 0.926 | coeffs [ 0.  0.  0. -0.  0. -0.  0.  0.] | 58,900 tok/s | 7621.7s (eta 44673s)
step 27600/188000 | lr 7.95e-04 | loss 0.8819 | ce 0.8814 | pde 0.00016 | thermo 0.00885 | quant 0.01406 | osc 0.0003 | val_bpb 1.290 | zeta 0.665 w0 0.925 | coeffs [-0. -0.  0.  0.  0. -0. -0.  0.] | 58,903 tok/s | 7677.1s (eta 44616s)
step 27800/188000 | lr 7.94e-04 | loss 0.9938 | ce 0.9933 | pde 0.00019 | thermo 0.00906 | quant 0.01411 | osc 0.0003 | val_bpb 1.287* | zeta 0.668 w0 0.922 | coeffs [-0.  0.  0. -0.  0.  0.  0. -0.] | 58,904 tok/s | 7732.4s (eta 44559s)
step 28000/188000 | lr 7.94e-04 | loss 0.8321 | ce 0.8316 | pde 0.00014 | thermo 0.00871 | quant 0.01409 | osc 0.0003 | val_bpb 1.284* | zeta 0.669 w0 0.920 | coeffs [ 0. -0. -0.  0.  0.  0. -0.  0.] | 58,904 tok/s | 7788.1s (eta 44503s)
step 28200/188000 | lr 7.94e-04 | loss 0.8835 | ce 0.8830 | pde 0.00014 | thermo 0.00962 | quant 0.01401 | osc 0.0003 | val_bpb 1.285 | zeta 0.673 w0 0.917 | coeffs [-0.  0. -0.  0.  0.  0. -0. -0.] | 58,904 tok/s | 7843.8s (eta 44448s)
step 28400/188000 | lr 7.94e-04 | loss 0.9089 | ce 0.9085 | pde 0.00017 | thermo 0.00922 | quant 0.01396 | osc 0.0003 | val_bpb 1.285 | zeta 0.677 w0 0.913 | coeffs [ 0. -0.  0.  0.  0.  0. -0. -0.] | 58,906 tok/s | 7899.1s (eta 44391s)
step 28600/188000 | lr 7.93e-04 | loss 0.8573 | ce 0.8568 | pde 0.00017 | thermo 0.00913 | quant 0.01407 | osc 0.0003 | val_bpb 1.284* | zeta 0.676 w0 0.911 | coeffs [-0. -0.  0. -0.  0.  0. -0.  0.] | 58,908 tok/s | 7954.5s (eta 44334s)
step 28800/188000 | lr 7.93e-04 | loss 0.8534 | ce 0.8528 | pde 0.00020 | thermo 0.00819 | quant 0.01425 | osc 0.0002 | val_bpb 1.284 | zeta 0.683 w0 0.908 | coeffs [-0. -0. -0. -0.  0. -0.  0. -0.] | 58,907 tok/s | 8010.2s (eta 44278s)
step 29000/188000 | lr 7.93e-04 | loss 0.9675 | ce 0.9670 | pde 0.00014 | thermo 0.00872 | quant 0.01406 | osc 0.0002 | val_bpb 1.281* | zeta 0.686 w0 0.904 | coeffs [ 0. -0. -0.  0.  0. -0. -0. -0.] | 58,909 tok/s | 8065.5s (eta 44221s)
step 29200/188000 | lr 7.93e-04 | loss 0.9292 | ce 0.9287 | pde 0.00017 | thermo 0.00813 | quant 0.01401 | osc 0.0003 | val_bpb 1.280* | zeta 0.688 w0 0.901 | coeffs [ 0. -0.  0.  0.  0.  0.  0.  0.] | 58,909 tok/s | 8121.2s (eta 44166s)
step 29400/188000 | lr 7.92e-04 | loss 0.9693 | ce 0.9688 | pde 0.00015 | thermo 0.00873 | quant 0.01411 | osc 0.0003 | val_bpb 1.280* | zeta 0.686 w0 0.901 | coeffs [-0.  0.  0.  0.  0. -0. -0. -0.] | 58,909 tok/s | 8176.9s (eta 44111s)
step 29600/188000 | lr 7.92e-04 | loss 0.8715 | ce 0.8710 | pde 0.00019 | thermo 0.00939 | quant 0.01402 | osc 0.0002 | val_bpb 1.279* | zeta 0.690 w0 0.898 | coeffs [-0. -0. -0.  0.  0. -0.  0. -0.] | 58,908 tok/s | 8232.5s (eta 44055s)
step 29800/188000 | lr 7.92e-04 | loss 0.7874 | ce 0.7869 | pde 0.00020 | thermo 0.00945 | quant 0.01401 | osc 0.0002 | val_bpb 1.279 | zeta 0.692 w0 0.894 | coeffs [ 0. -0.  0. -0.  0. -0. -0. -0.] | 58,908 tok/s | 8288.2s (eta 44000s)
step 30000/188000 | lr 7.91e-04 | loss 0.9077 | ce 0.9072 | pde 0.00019 | thermo 0.00861 | quant 0.01392 | osc 0.0003 | val_bpb 1.278* | zeta 0.694 w0 0.892 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 58,910 tok/s | 8343.6s (eta 43943s)
step 30200/188000 | lr 7.91e-04 | loss 0.8861 | ce 0.8856 | pde 0.00013 | thermo 0.00862 | quant 0.01407 | osc 0.0002 | val_bpb 1.279 | zeta 0.697 w0 0.888 | coeffs [ 0.  0.  0. -0.  0. -0. -0.  0.] | 58,910 tok/s | 8399.3s (eta 43888s)
step 30400/188000 | lr 7.91e-04 | loss 0.8861 | ce 0.8856 | pde 0.00019 | thermo 0.00871 | quant 0.01410 | osc 0.0003 | val_bpb 1.276* | zeta 0.700 w0 0.886 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 58,911 tok/s | 8454.6s (eta 43831s)
step 30600/188000 | lr 7.90e-04 | loss 0.9835 | ce 0.9830 | pde 0.00014 | thermo 0.00954 | quant 0.01409 | osc 0.0002 | val_bpb 1.275* | zeta 0.705 w0 0.882 | coeffs [-0. -0.  0.  0.  0.  0. -0.  0.] | 58,911 tok/s | 8510.3s (eta 43775s)
step 30800/188000 | lr 7.90e-04 | loss 0.8620 | ce 0.8615 | pde 0.00023 | thermo 0.00958 | quant 0.01403 | osc 0.0003 | val_bpb 1.276 | zeta 0.709 w0 0.879 | coeffs [-0. -0.  0. -0.  0.  0.  0. -0.] | 58,911 tok/s | 8566.0s (eta 43720s)
step 31000/188000 | lr 7.90e-04 | loss 0.9119 | ce 0.9114 | pde 0.00015 | thermo 0.00912 | quant 0.01403 | osc 0.0003 | val_bpb 1.275* | zeta 0.711 w0 0.877 | coeffs [-0.  0. -0.  0.  0. -0.  0.  0.] | 58,912 tok/s | 8621.3s (eta 43663s)
step 31200/188000 | lr 7.89e-04 | loss 0.8481 | ce 0.8475 | pde 0.00021 | thermo 0.01037 | quant 0.01396 | osc 0.0003 | val_bpb 1.273* | zeta 0.714 w0 0.873 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 58,912 tok/s | 8677.0s (eta 43608s)
step 31400/188000 | lr 7.89e-04 | loss 0.7702 | ce 0.7697 | pde 0.00016 | thermo 0.00912 | quant 0.01397 | osc 0.0003 | val_bpb 1.273 | zeta 0.718 w0 0.869 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 58,911 tok/s | 8732.7s (eta 43552s)
step 31600/188000 | lr 7.89e-04 | loss 0.9542 | ce 0.9536 | pde 0.00016 | thermo 0.01016 | quant 0.01388 | osc 0.0004 | val_bpb 1.270* | zeta 0.720 w0 0.865 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 58,913 tok/s | 8788.1s (eta 43496s)
step 31800/188000 | lr 7.88e-04 | loss 0.9804 | ce 0.9798 | pde 0.00016 | thermo 0.01052 | quant 0.01396 | osc 0.0005 | val_bpb 1.271 | zeta 0.728 w0 0.860 | coeffs [ 0.  0. -0. -0.  0. -0.  0. -0.] | 58,913 tok/s | 8843.8s (eta 43440s)
step 32000/188000 | lr 7.88e-04 | loss 0.8761 | ce 0.8756 | pde 0.00018 | thermo 0.00776 | quant 0.01411 | osc 0.0004 | val_bpb 1.268* | zeta 0.731 w0 0.855 | coeffs [-0. -0. -0. -0.  0. -0.  0.  0.] | 58,914 tok/s | 8899.2s (eta 43383s)
step 32200/188000 | lr 7.88e-04 | loss 0.9478 | ce 0.9473 | pde 0.00017 | thermo 0.00946 | quant 0.01396 | osc 0.0004 | val_bpb 1.269 | zeta 0.736 w0 0.853 | coeffs [-0. -0.  0.  0.  0.  0.  0. -0.] | 58,914 tok/s | 8954.8s (eta 43328s)
step 32400/188000 | lr 7.87e-04 | loss 0.8681 | ce 0.8676 | pde 0.00017 | thermo 0.00975 | quant 0.01380 | osc 0.0003 | val_bpb 1.268* | zeta 0.742 w0 0.849 | coeffs [ 0.  0.  0.  0.  0. -0.  0.  0.] | 58,915 tok/s | 9010.2s (eta 43271s)
step 32600/188000 | lr 7.87e-04 | loss 0.8879 | ce 0.8874 | pde 0.00022 | thermo 0.00908 | quant 0.01412 | osc 0.0003 | val_bpb 1.268 | zeta 0.745 w0 0.845 | coeffs [-0.  0. -0.  0.  0. -0.  0. -0.] | 58,915 tok/s | 9065.9s (eta 43216s)
step 32800/188000 | lr 7.87e-04 | loss 0.8148 | ce 0.8143 | pde 0.00025 | thermo 0.00846 | quant 0.01396 | osc 0.0004 | val_bpb 1.265* | zeta 0.751 w0 0.839 | coeffs [-0.  0.  0.  0.  0. -0. -0. -0.] | 58,917 tok/s | 9121.3s (eta 43159s)
step 33000/188000 | lr 7.86e-04 | loss 0.8732 | ce 0.8727 | pde 0.00019 | thermo 0.00919 | quant 0.01402 | osc 0.0002 | val_bpb 1.268 | zeta 0.752 w0 0.836 | coeffs [ 0. -0.  0. -0.  0.  0.  0. -0.] | 58,916 tok/s | 9176.9s (eta 43104s)
step 33200/188000 | lr 7.86e-04 | loss 0.8576 | ce 0.8572 | pde 0.00020 | thermo 0.00839 | quant 0.01416 | osc 0.0002 | val_bpb 1.265* | zeta 0.756 w0 0.831 | coeffs [ 0. -0.  0. -0.  0.  0. -0.  0.] | 58,916 tok/s | 9232.6s (eta 43048s)
step 33400/188000 | lr 7.85e-04 | loss 0.8664 | ce 0.8659 | pde 0.00021 | thermo 0.00957 | quant 0.01409 | osc 0.0002 | val_bpb 1.264* | zeta 0.764 w0 0.825 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 58,914 tok/s | 9288.5s (eta 42994s)
step 33600/188000 | lr 7.85e-04 | loss 0.8739 | ce 0.8734 | pde 0.00016 | thermo 0.00818 | quant 0.01406 | osc 0.0002 | val_bpb 1.264 | zeta 0.768 w0 0.821 | coeffs [-0.  0. -0.  0.  0. -0.  0.  0.] | 58,913 tok/s | 9344.3s (eta 42939s)
step 33800/188000 | lr 7.85e-04 | loss 0.9213 | ce 0.9208 | pde 0.00017 | thermo 0.00937 | quant 0.01403 | osc 0.0003 | val_bpb 1.262* | zeta 0.773 w0 0.816 | coeffs [-0. -0.  0.  0.  0.  0. -0.  0.] | 58,914 tok/s | 9399.8s (eta 42883s)
step 34000/188000 | lr 7.84e-04 | loss 0.8916 | ce 0.8911 | pde 0.00019 | thermo 0.00801 | quant 0.01407 | osc 0.0002 | val_bpb 1.265 | zeta 0.778 w0 0.811 | coeffs [ 0.  0.  0. -0.  0.  0.  0. -0.] | 58,912 tok/s | 9455.7s (eta 42829s)
step 34200/188000 | lr 7.84e-04 | loss 0.8475 | ce 0.8470 | pde 0.00019 | thermo 0.00881 | quant 0.01398 | osc 0.0002 | val_bpb 1.261* | zeta 0.783 w0 0.807 | coeffs [-0. -0. -0. -0.  0.  0. -0. -0.] | 58,913 tok/s | 9511.2s (eta 42772s)
step 34400/188000 | lr 7.83e-04 | loss 0.8376 | ce 0.8371 | pde 0.00022 | thermo 0.00894 | quant 0.01396 | osc 0.0003 | val_bpb 1.259* | zeta 0.791 w0 0.803 | coeffs [-0.  0.  0. -0.  0.  0.  0.  0.] | 58,913 tok/s | 9566.8s (eta 42717s)
step 34600/188000 | lr 7.83e-04 | loss 0.8608 | ce 0.8603 | pde 0.00023 | thermo 0.00922 | quant 0.01400 | osc 0.0002 | val_bpb 1.261 | zeta 0.796 w0 0.795 | coeffs [ 0.  0. -0.  0.  0.  0.  0.  0.] | 58,913 tok/s | 9622.5s (eta 42662s)
step 34800/188000 | lr 7.82e-04 | loss 0.9022 | ce 0.9018 | pde 0.00022 | thermo 0.00894 | quant 0.01403 | osc 0.0003 | val_bpb 1.257* | zeta 0.800 w0 0.790 | coeffs [ 0.  0.  0. -0.  0.  0.  0.  0.] | 58,914 tok/s | 9677.8s (eta 42605s)
step 35000/188000 | lr 7.82e-04 | loss 0.7911 | ce 0.7906 | pde 0.00016 | thermo 0.00803 | quant 0.01402 | osc 0.0003 | val_bpb 1.258 | zeta 0.809 w0 0.784 | coeffs [ 0.  0. -0. -0.  0. -0. -0.  0.] | 58,914 tok/s | 9733.5s (eta 42549s)
step 35200/188000 | lr 7.82e-04 | loss 0.8272 | ce 0.8267 | pde 0.00030 | thermo 0.00951 | quant 0.01402 | osc 0.0003 | val_bpb 1.259 | zeta 0.813 w0 0.779 | coeffs [-0. -0.  0.  0.  0. -0.  0.  0.] | 58,916 tok/s | 9788.8s (eta 42492s)
step 35400/188000 | lr 7.81e-04 | loss 0.9536 | ce 0.9531 | pde 0.00021 | thermo 0.00851 | quant 0.01408 | osc 0.0003 | val_bpb 1.260 | zeta 0.818 w0 0.774 | coeffs [ 0.  0.  0. -0.  0. -0.  0. -0.] | 58,917 tok/s | 9844.2s (eta 42436s)
step 35600/188000 | lr 7.81e-04 | loss 0.8920 | ce 0.8915 | pde 0.00024 | thermo 0.00990 | quant 0.01402 | osc 0.0003 | val_bpb 1.260 | zeta 0.825 w0 0.769 | coeffs [-0. -0. -0.  0.  0. -0. -0.  0.] | 58,919 tok/s | 9899.6s (eta 42379s)
step 35800/188000 | lr 7.80e-04 | loss 0.8428 | ce 0.8423 | pde 0.00018 | thermo 0.00889 | quant 0.01402 | osc 0.0003 | val_bpb 1.259 | zeta 0.834 w0 0.763 | coeffs [ 0. -0.  0. -0.  0.  0. -0.  0.] | 58,920 tok/s | 9955.0s (eta 42322s)
step 36000/188000 | lr 7.80e-04 | loss 0.9523 | ce 0.9519 | pde 0.00022 | thermo 0.00930 | quant 0.01413 | osc 0.0003 | val_bpb 1.255* | zeta 0.843 w0 0.756 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 58,921 tok/s | 10010.3s (eta 42266s)
step 36200/188000 | lr 7.79e-04 | loss 0.6961 | ce 0.6956 | pde 0.00020 | thermo 0.00861 | quant 0.01400 | osc 0.0003 | val_bpb 1.256 | zeta 0.850 w0 0.750 | coeffs [-0.  0. -0.  0.  0. -0.  0.  0.] | 58,921 tok/s | 10066.0s (eta 42210s)
step 36400/188000 | lr 7.79e-04 | loss 0.8964 | ce 0.8959 | pde 0.00018 | thermo 0.00833 | quant 0.01407 | osc 0.0008 | val_bpb 1.254* | zeta 0.861 w0 0.741 | coeffs [ 0.  0. -0.  0.  0. -0.  0. -0.] | 58,923 tok/s | 10121.4s (eta 42154s)
step 36600/188000 | lr 7.78e-04 | loss 0.9019 | ce 0.9014 | pde 0.00023 | thermo 0.00882 | quant 0.01385 | osc 0.0003 | val_bpb 1.253* | zeta 0.867 w0 0.737 | coeffs [-0.  0. -0. -0.  0. -0. -0.  0.] | 58,922 tok/s | 10177.0s (eta 42098s)
step 36800/188000 | lr 7.78e-04 | loss 0.8500 | ce 0.8496 | pde 0.00018 | thermo 0.00805 | quant 0.01413 | osc 0.0003 | val_bpb 1.254 | zeta 0.875 w0 0.730 | coeffs [-0.  0. -0.  0.  0. -0. -0. -0.] | 58,922 tok/s | 10232.7s (eta 42043s)
step 37000/188000 | lr 7.77e-04 | loss 0.9180 | ce 0.9175 | pde 0.00014 | thermo 0.00834 | quant 0.01400 | osc 0.0004 | val_bpb 1.250* | zeta 0.885 w0 0.721 | coeffs [ 0. -0.  0.  0.  0.  0.  0. -0.] | 58,923 tok/s | 10288.1s (eta 41986s)
step 37200/188000 | lr 7.77e-04 | loss 0.9077 | ce 0.9072 | pde 0.00021 | thermo 0.00970 | quant 0.01402 | osc 0.0004 | val_bpb 1.254 | zeta 0.894 w0 0.716 | coeffs [ 0.  0. -0.  0.  0.  0. -0. -0.] | 58,923 tok/s | 10343.7s (eta 41931s)
step 37400/188000 | lr 7.76e-04 | loss 0.7794 | ce 0.7789 | pde 0.00017 | thermo 0.00865 | quant 0.01402 | osc 0.0004 | val_bpb 1.252 | zeta 0.911 w0 0.706 | coeffs [-0. -0.  0. -0.  0.  0.  0. -0.] | 58,925 tok/s | 10399.1s (eta 41874s)
step 37600/188000 | lr 7.76e-04 | loss 0.9341 | ce 0.9336 | pde 0.00022 | thermo 0.00912 | quant 0.01399 | osc 0.0003 | val_bpb 1.250 | zeta 0.926 w0 0.694 | coeffs [-0.  0.  0.  0.  0. -0. -0. -0.] | 58,926 tok/s | 10454.4s (eta 41818s)
step 37800/188000 | lr 7.75e-04 | loss 0.8181 | ce 0.8176 | pde 0.00022 | thermo 0.00876 | quant 0.01409 | osc 0.0003 | val_bpb 1.251 | zeta 0.946 w0 0.680 | coeffs [ 0. -0.  0. -0.  0.  0.  0.  0.] | 58,927 tok/s | 10509.8s (eta 41761s)
step 38000/188000 | lr 7.75e-04 | loss 0.8482 | ce 0.8477 | pde 0.00017 | thermo 0.00784 | quant 0.01415 | osc 0.0003 | val_bpb 1.247* | zeta 0.968 w0 0.667 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 58,929 tok/s | 10565.2s (eta 41705s)
step 38200/188000 | lr 7.74e-04 | loss 0.8097 | ce 0.8093 | pde 0.00021 | thermo 0.00806 | quant 0.01409 | osc 0.0002 | val_bpb 1.253 | zeta 0.985 w0 0.654 | coeffs [ 0.  0. -0. -0.  0. -0. -0. -0.] | 58,928 tok/s | 10620.8s (eta 41649s)
step 38400/188000 | lr 7.74e-04 | loss 0.9311 | ce 0.9306 | pde 0.00019 | thermo 0.00935 | quant 0.01394 | osc 0.0002 | val_bpb 1.246* | zeta 0.993 w0 0.648 | coeffs [ 0. -0.  0.  0.  0. -0.  0. -0.] | 58,930 tok/s | 10676.2s (eta 41593s)
step 38600/188000 | lr 7.73e-04 | loss 0.7861 | ce 0.7856 | pde 0.00018 | thermo 0.00830 | quant 0.01407 | osc 0.0001 | val_bpb 1.249 | zeta 0.993 w0 0.647 | coeffs [-0. -0.  0. -0.  0.  0.  0. -0.] | 58,929 tok/s | 10731.9s (eta 41537s)
step 38800/188000 | lr 7.73e-04 | loss 0.9885 | ce 0.9880 | pde 0.00017 | thermo 0.01006 | quant 0.01397 | osc 0.0001 | val_bpb 1.248 | zeta 0.993 w0 0.647 | coeffs [-0.  0. -0. -0.  0. -0. -0.  0.] | 58,931 tok/s | 10787.2s (eta 41481s)
step 39000/188000 | lr 7.72e-04 | loss 0.8894 | ce 0.8889 | pde 0.00016 | thermo 0.00828 | quant 0.01410 | osc 0.0001 | val_bpb 1.247 | zeta 0.993 w0 0.647 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 58,932 tok/s | 10842.6s (eta 41424s)
step 39200/188000 | lr 7.72e-04 | loss 0.8188 | ce 0.8184 | pde 0.00017 | thermo 0.00819 | quant 0.01407 | osc 0.0001 | val_bpb 1.249 | zeta 0.994 w0 0.647 | coeffs [ 0. -0. -0.  0.  0. -0. -0. -0.] | 58,933 tok/s | 10897.9s (eta 41368s)
step 39400/188000 | lr 7.71e-04 | loss 0.7833 | ce 0.7829 | pde 0.00022 | thermo 0.00899 | quant 0.01412 | osc 0.0001 | val_bpb 1.249 | zeta 0.994 w0 0.646 | coeffs [-0.  0.  0. -0.  0.  0.  0. -0.] | 58,935 tok/s | 10953.3s (eta 41311s)
step 39600/188000 | lr 7.71e-04 | loss 0.8678 | ce 0.8674 | pde 0.00017 | thermo 0.00776 | quant 0.01416 | osc 0.0002 | val_bpb 1.248 | zeta 0.992 w0 0.647 | coeffs [-0.  0.  0.  0.  0.  0.  0.  0.] | 58,936 tok/s | 11008.7s (eta 41255s)
step 39800/188000 | lr 7.70e-04 | loss 0.8101 | ce 0.8097 | pde 0.00020 | thermo 0.00898 | quant 0.01413 | osc 0.0001 | val_bpb 1.246* | zeta 0.992 w0 0.648 | coeffs [-0. -0.  0.  0.  0. -0. -0.  0.] | 58,937 tok/s | 11064.0s (eta 41198s)
step 40000/188000 | lr 7.69e-04 | loss 0.8572 | ce 0.8568 | pde 0.00023 | thermo 0.00972 | quant 0.01408 | osc 0.0001 | val_bpb 1.245* | zeta 0.992 w0 0.647 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 58,937 tok/s | 11119.7s (eta 41143s)
step 40200/188000 | lr 7.69e-04 | loss 0.8739 | ce 0.8734 | pde 0.00017 | thermo 0.00845 | quant 0.01406 | osc 0.0001 | val_bpb 1.244* | zeta 0.993 w0 0.646 | coeffs [-0. -0.  0. -0.  0.  0. -0.  0.] | 58,937 tok/s | 11175.3s (eta 41087s)
step 40400/188000 | lr 7.68e-04 | loss 0.9219 | ce 0.9214 | pde 0.00019 | thermo 0.00904 | quant 0.01392 | osc 0.0001 | val_bpb 1.243* | zeta 0.993 w0 0.646 | coeffs [-0. -0. -0. -0.  0.  0. -0.  0.] | 58,936 tok/s | 11231.0s (eta 41032s)
step 40600/188000 | lr 7.68e-04 | loss 0.8233 | ce 0.8229 | pde 0.00019 | thermo 0.00901 | quant 0.01392 | osc 0.0001 | val_bpb 1.240* | zeta 0.993 w0 0.647 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 58,936 tok/s | 11286.6s (eta 40977s)
step 40800/188000 | lr 7.67e-04 | loss 0.9411 | ce 0.9407 | pde 0.00017 | thermo 0.00787 | quant 0.01410 | osc 0.0001 | val_bpb 1.242 | zeta 0.993 w0 0.646 | coeffs [ 0.  0. -0. -0.  0. -0. -0.  0.] | 58,936 tok/s | 11342.3s (eta 40921s)
step 41000/188000 | lr 7.66e-04 | loss 0.8813 | ce 0.8808 | pde 0.00014 | thermo 0.00738 | quant 0.01406 | osc 0.0002 | val_bpb 1.243 | zeta 0.990 w0 0.648 | coeffs [ 0. -0. -0. -0.  0.  0. -0. -0.] | 58,937 tok/s | 11397.6s (eta 40865s)
step 41200/188000 | lr 7.66e-04 | loss 0.7467 | ce 0.7463 | pde 0.00018 | thermo 0.00874 | quant 0.01402 | osc 0.0001 | val_bpb 1.244 | zeta 0.993 w0 0.647 | coeffs [-0.  0. -0. -0.  0.  0. -0. -0.] | 58,938 tok/s | 11453.0s (eta 40808s)
step 41400/188000 | lr 7.65e-04 | loss 0.8609 | ce 0.8604 | pde 0.00020 | thermo 0.00911 | quant 0.01400 | osc 0.0001 | val_bpb 1.240 | zeta 0.992 w0 0.647 | coeffs [-0.  0. -0.  0.  0. -0. -0. -0.] | 58,939 tok/s | 11508.4s (eta 40752s)
step 41600/188000 | lr 7.65e-04 | loss 0.8787 | ce 0.8782 | pde 0.00019 | thermo 0.00878 | quant 0.01413 | osc 0.0001 | val_bpb 1.239* | zeta 0.993 w0 0.647 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 58,941 tok/s | 11563.7s (eta 40695s)
step 41800/188000 | lr 7.64e-04 | loss 0.8359 | ce 0.8354 | pde 0.00021 | thermo 0.00838 | quant 0.01404 | osc 0.0001 | val_bpb 1.240 | zeta 0.993 w0 0.646 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 58,940 tok/s | 11619.4s (eta 40640s)
step 42000/188000 | lr 7.63e-04 | loss 0.7910 | ce 0.7906 | pde 0.00015 | thermo 0.00842 | quant 0.01410 | osc 0.0001 | val_bpb 1.239* | zeta 0.994 w0 0.646 | coeffs [ 0. -0.  0. -0.  0.  0.  0. -0.] | 58,942 tok/s | 11674.8s (eta 40584s)
step 42200/188000 | lr 7.63e-04 | loss 0.7739 | ce 0.7734 | pde 0.00018 | thermo 0.00832 | quant 0.01401 | osc 0.0001 | val_bpb 1.235* | zeta 0.993 w0 0.646 | coeffs [-0. -0. -0. -0.  0.  0. -0.  0.] | 58,941 tok/s | 11730.5s (eta 40529s)
step 42400/188000 | lr 7.62e-04 | loss 0.8208 | ce 0.8204 | pde 0.00017 | thermo 0.00820 | quant 0.01393 | osc 0.0001 | val_bpb 1.237 | zeta 0.994 w0 0.645 | coeffs [-0. -0.  0.  0.  0.  0.  0. -0.] | 58,940 tok/s | 11786.2s (eta 40473s)
step 42600/188000 | lr 7.62e-04 | loss 0.8123 | ce 0.8118 | pde 0.00027 | thermo 0.00911 | quant 0.01412 | osc 0.0001 | val_bpb 1.240 | zeta 0.992 w0 0.646 | coeffs [-0. -0.  0. -0.  0. -0.  0. -0.] | 58,941 tok/s | 11841.6s (eta 40417s)
step 42800/188000 | lr 7.61e-04 | loss 0.9361 | ce 0.9357 | pde 0.00017 | thermo 0.00904 | quant 0.01385 | osc 0.0001 | val_bpb 1.238 | zeta 0.993 w0 0.646 | coeffs [ 0. -0.  0.  0.  0. -0. -0.  0.] | 58,943 tok/s | 11896.9s (eta 40361s)
step 43000/188000 | lr 7.60e-04 | loss 0.8913 | ce 0.8908 | pde 0.00028 | thermo 0.00989 | quant 0.01396 | osc 0.0001 | val_bpb 1.236 | zeta 0.993 w0 0.646 | coeffs [-0.  0. -0. -0.  0.  0. -0. -0.] | 58,944 tok/s | 11952.3s (eta 40304s)
step 43200/188000 | lr 7.60e-04 | loss 0.8369 | ce 0.8365 | pde 0.00021 | thermo 0.00885 | quant 0.01407 | osc 0.0001 | val_bpb 1.235* | zeta 0.994 w0 0.645 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 58,945 tok/s | 12007.7s (eta 40248s)
step 43400/188000 | lr 7.59e-04 | loss 0.8490 | ce 0.8486 | pde 0.00022 | thermo 0.00968 | quant 0.01397 | osc 0.0001 | val_bpb 1.237 | zeta 0.994 w0 0.645 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 58,944 tok/s | 12063.4s (eta 40193s)
step 43600/188000 | lr 7.58e-04 | loss 0.8537 | ce 0.8533 | pde 0.00022 | thermo 0.00819 | quant 0.01411 | osc 0.0001 | val_bpb 1.238 | zeta 0.992 w0 0.645 | coeffs [-0. -0.  0. -0.  0.  0. -0. -0.] | 58,945 tok/s | 12118.7s (eta 40136s)
step 43800/188000 | lr 7.58e-04 | loss 0.8985 | ce 0.8981 | pde 0.00019 | thermo 0.00806 | quant 0.01413 | osc 0.0001 | val_bpb 1.236 | zeta 0.993 w0 0.645 | coeffs [-0.  0. -0.  0.  0. -0. -0. -0.] | 58,946 tok/s | 12174.1s (eta 40080s)
step 44000/188000 | lr 7.57e-04 | loss 0.8662 | ce 0.8658 | pde 0.00025 | thermo 0.00917 | quant 0.01401 | osc 0.0001 | val_bpb 1.236 | zeta 0.994 w0 0.645 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 58,947 tok/s | 12229.5s (eta 40024s)
step 44200/188000 | lr 7.56e-04 | loss 0.7432 | ce 0.7427 | pde 0.00024 | thermo 0.00891 | quant 0.01406 | osc 0.0001 | val_bpb 1.232* | zeta 0.993 w0 0.645 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 58,948 tok/s | 12284.8s (eta 39967s)
step 44400/188000 | lr 7.56e-04 | loss 0.7610 | ce 0.7606 | pde 0.00016 | thermo 0.00733 | quant 0.01404 | osc 0.0005 | val_bpb 1.233 | zeta 0.987 w0 0.645 | coeffs [-0. -0. -0. -0.  0.  0. -0.  0.] | 58,948 tok/s | 12340.5s (eta 39912s)
step 44600/188000 | lr 7.55e-04 | loss 0.7978 | ce 0.7974 | pde 0.00024 | thermo 0.00965 | quant 0.01386 | osc 0.0001 | val_bpb 1.232 | zeta 0.993 w0 0.645 | coeffs [-0. -0. -0. -0.  0.  0. -0. -0.] | 58,949 tok/s | 12395.9s (eta 39856s)
step 44800/188000 | lr 7.54e-04 | loss 0.8732 | ce 0.8728 | pde 0.00026 | thermo 0.00969 | quant 0.01388 | osc 0.0004 | val_bpb 1.235 | zeta 0.986 w0 0.646 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 58,950 tok/s | 12451.2s (eta 39800s)
step 45000/188000 | lr 7.54e-04 | loss 0.8518 | ce 0.8514 | pde 0.00019 | thermo 0.00886 | quant 0.01393 | osc 0.0001 | val_bpb 1.233 | zeta 0.993 w0 0.645 | coeffs [-0. -0. -0. -0.  0. -0. -0. -0.] | 58,951 tok/s | 12506.6s (eta 39743s)
step 45200/188000 | lr 7.53e-04 | loss 0.8731 | ce 0.8727 | pde 0.00015 | thermo 0.00808 | quant 0.01397 | osc 0.0001 | val_bpb 1.234 | zeta 0.993 w0 0.644 | coeffs [-0. -0.  0.  0.  0. -0. -0. -0.] | 58,952 tok/s | 12562.0s (eta 39687s)
step 45400/188000 | lr 7.52e-04 | loss 0.8380 | ce 0.8376 | pde 0.00019 | thermo 0.00851 | quant 0.01394 | osc 0.0001 | val_bpb 1.230* | zeta 0.994 w0 0.644 | coeffs [-0. -0.  0. -0.  0. -0. -0.  0.] | 58,953 tok/s | 12617.3s (eta 39631s)
step 45600/188000 | lr 7.51e-04 | loss 0.9082 | ce 0.9078 | pde 0.00023 | thermo 0.00961 | quant 0.01402 | osc 0.0001 | val_bpb 1.234 | zeta 0.993 w0 0.644 | coeffs [-0.  0. -0. -0.  0.  0.  0.  0.] | 58,953 tok/s | 12673.0s (eta 39575s)
step 45800/188000 | lr 7.51e-04 | loss 0.8629 | ce 0.8625 | pde 0.00045 | thermo 0.00894 | quant 0.01388 | osc 0.0001 | val_bpb 1.228* | zeta 0.994 w0 0.644 | coeffs [-0. -0. -0.  0.  0.  0. -0. -0.] | 58,954 tok/s | 12728.4s (eta 39519s)
step 46000/188000 | lr 7.50e-04 | loss 0.8830 | ce 0.8825 | pde 0.00022 | thermo 0.00962 | quant 0.01386 | osc 0.0001 | val_bpb 1.231 | zeta 0.994 w0 0.644 | coeffs [-0.  0.  0. -0.  0.  0. -0. -0.] | 58,954 tok/s | 12784.0s (eta 39464s)
step 46200/188000 | lr 7.49e-04 | loss 0.8613 | ce 0.8608 | pde 0.00019 | thermo 0.00894 | quant 0.01393 | osc 0.0001 | val_bpb 1.228* | zeta 0.994 w0 0.644 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 58,955 tok/s | 12839.4s (eta 39408s)
step 46400/188000 | lr 7.49e-04 | loss 0.8221 | ce 0.8217 | pde 0.00022 | thermo 0.00959 | quant 0.01384 | osc 0.0001 | val_bpb 1.231 | zeta 0.994 w0 0.644 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 58,954 tok/s | 12895.1s (eta 39352s)
step 46600/188000 | lr 7.48e-04 | loss 0.8443 | ce 0.8439 | pde 0.00022 | thermo 0.00897 | quant 0.01387 | osc 0.0001 | val_bpb 1.229 | zeta 0.994 w0 0.644 | coeffs [-0. -0.  0.  0.  0. -0.  0.  0.] | 58,955 tok/s | 12950.4s (eta 39296s)
step 46800/188000 | lr 7.47e-04 | loss 0.9409 | ce 0.9404 | pde 0.00018 | thermo 0.00850 | quant 0.01391 | osc 0.0001 | val_bpb 1.226* | zeta 0.994 w0 0.644 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 58,956 tok/s | 13005.8s (eta 39240s)
step 47000/188000 | lr 7.46e-04 | loss 0.9439 | ce 0.9435 | pde 0.00020 | thermo 0.00985 | quant 0.01389 | osc 0.0001 | val_bpb 1.225* | zeta 0.994 w0 0.644 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 58,956 tok/s | 13061.5s (eta 39184s)
step 47200/188000 | lr 7.46e-04 | loss 0.8926 | ce 0.8922 | pde 0.00017 | thermo 0.00764 | quant 0.01398 | osc 0.0001 | val_bpb 1.225* | zeta 0.994 w0 0.644 | coeffs [-0. -0. -0. -0.  0.  0.  0. -0.] | 58,955 tok/s | 13117.1s (eta 39129s)
step 47400/188000 | lr 7.45e-04 | loss 0.7304 | ce 0.7300 | pde 0.00023 | thermo 0.00944 | quant 0.01398 | osc 0.0001 | val_bpb 1.226 | zeta 0.994 w0 0.644 | coeffs [-0.  0. -0.  0.  0. -0.  0. -0.] | 58,955 tok/s | 13172.8s (eta 39074s)
step 47600/188000 | lr 7.44e-04 | loss 0.8208 | ce 0.8204 | pde 0.00021 | thermo 0.00934 | quant 0.01390 | osc 0.0001 | val_bpb 1.227 | zeta 0.994 w0 0.644 | coeffs [-0. -0. -0.  0.  0. -0.  0. -0.] | 58,956 tok/s | 13228.2s (eta 39018s)
step 47800/188000 | lr 7.43e-04 | loss 0.7694 | ce 0.7690 | pde 0.00019 | thermo 0.00871 | quant 0.01392 | osc 0.0002 | val_bpb 1.225 | zeta 0.992 w0 0.644 | coeffs [-0. -0.  0. -0.  0. -0. -0. -0.] | 58,957 tok/s | 13283.5s (eta 38961s)
step 48000/188000 | lr 7.43e-04 | loss 0.8448 | ce 0.8444 | pde 0.00018 | thermo 0.00913 | quant 0.01384 | osc 0.0001 | val_bpb 1.222* | zeta 0.992 w0 0.644 | coeffs [-0.  0.  0.  0.  0.  0. -0. -0.] | 58,958 tok/s | 13338.9s (eta 38905s)
step 48200/188000 | lr 7.42e-04 | loss 0.8246 | ce 0.8242 | pde 0.00018 | thermo 0.00771 | quant 0.01406 | osc 0.0001 | val_bpb 1.227 | zeta 0.992 w0 0.644 | coeffs [-0.  0. -0. -0.  0.  0.  0. -0.] | 58,957 tok/s | 13394.6s (eta 38850s)
step 48400/188000 | lr 7.41e-04 | loss 0.8211 | ce 0.8206 | pde 0.00022 | thermo 0.00842 | quant 0.01384 | osc 0.0001 | val_bpb 1.226 | zeta 0.993 w0 0.644 | coeffs [-0. -0.  0. -0.  0. -0. -0.  0.] | 58,958 tok/s | 13450.0s (eta 38794s)
step 48600/188000 | lr 7.40e-04 | loss 0.9471 | ce 0.9467 | pde 0.00020 | thermo 0.00878 | quant 0.01376 | osc 0.0002 | val_bpb 1.224 | zeta 0.989 w0 0.647 | coeffs [-0.  0.  0.  0.  0. -0. -0. -0.] | 58,959 tok/s | 13505.3s (eta 38737s)
step 48800/188000 | lr 7.40e-04 | loss 0.8804 | ce 0.8800 | pde 0.00018 | thermo 0.00992 | quant 0.01368 | osc 0.0002 | val_bpb 1.222 | zeta 0.993 w0 0.645 | coeffs [-0.  0.  0. -0.  0. -0. -0.  0.] | 58,960 tok/s | 13560.7s (eta 38681s)
step 49000/188000 | lr 7.39e-04 | loss 0.7857 | ce 0.7853 | pde 0.00020 | thermo 0.00933 | quant 0.01384 | osc 0.0002 | val_bpb 1.226 | zeta 0.993 w0 0.644 | coeffs [-0.  0.  0. -0.  0.  0.  0. -0.] | 58,961 tok/s | 13616.1s (eta 38625s)
step 49200/188000 | lr 7.38e-04 | loss 0.8281 | ce 0.8277 | pde 0.00023 | thermo 0.00944 | quant 0.01384 | osc 0.0002 | val_bpb 1.224 | zeta 0.994 w0 0.644 | coeffs [-0. -0.  0. -0.  0.  0. -0. -0.] | 58,962 tok/s | 13671.4s (eta 38569s)
step 49400/188000 | lr 7.37e-04 | loss 0.7557 | ce 0.7552 | pde 0.00021 | thermo 0.00954 | quant 0.01376 | osc 0.0002 | val_bpb 1.224 | zeta 0.993 w0 0.644 | coeffs [-0.  0.  0. -0. -0. -0.  0.  0.] | 58,963 tok/s | 13726.8s (eta 38513s)
step 49600/188000 | lr 7.36e-04 | loss 0.7574 | ce 0.7569 | pde 0.00020 | thermo 0.00844 | quant 0.01387 | osc 0.0002 | val_bpb 1.223 | zeta 0.994 w0 0.644 | coeffs [-0.  0. -0.  0. -0. -0. -0.  0.] | 58,964 tok/s | 13782.2s (eta 38457s)
step 49800/188000 | lr 7.36e-04 | loss 0.9040 | ce 0.9035 | pde 0.00019 | thermo 0.00905 | quant 0.01385 | osc 0.0002 | val_bpb 1.219* | zeta 0.993 w0 0.644 | coeffs [-0.  0. -0. -0.  0.  0.  0.  0.] | 58,965 tok/s | 13837.5s (eta 38401s)
step 50000/188000 | lr 7.35e-04 | loss 0.8364 | ce 0.8360 | pde 0.00021 | thermo 0.00903 | quant 0.01391 | osc 0.0002 | val_bpb 1.219* | zeta 0.993 w0 0.644 | coeffs [-0. -0. -0. -0. -0. -0. -0. -0.] | 58,964 tok/s | 13893.2s (eta 38345s)
step 50200/188000 | lr 7.34e-04 | loss 0.8604 | ce 0.8600 | pde 0.00021 | thermo 0.00913 | quant 0.01371 | osc 0.0002 | val_bpb 1.220 | zeta 0.993 w0 0.645 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 58,964 tok/s | 13948.8s (eta 38290s)
step 50400/188000 | lr 7.33e-04 | loss 0.8391 | ce 0.8387 | pde 0.00015 | thermo 0.00772 | quant 0.01404 | osc 0.0002 | val_bpb 1.220 | zeta 0.994 w0 0.644 | coeffs [ 0.  0. -0. -0.  0.  0.  0.  0.] | 58,965 tok/s | 14004.2s (eta 38234s)
step 50600/188000 | lr 7.32e-04 | loss 0.8454 | ce 0.8450 | pde 0.00018 | thermo 0.00798 | quant 0.01394 | osc 0.0001 | val_bpb 1.220 | zeta 0.994 w0 0.644 | coeffs [-0.  0.  0.  0. -0.  0. -0. -0.] | 58,966 tok/s | 14059.6s (eta 38178s)
step 50800/188000 | lr 7.31e-04 | loss 0.8048 | ce 0.8043 | pde 0.00024 | thermo 0.00925 | quant 0.01392 | osc 0.0002 | val_bpb 1.220 | zeta 0.992 w0 0.644 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 58,967 tok/s | 14114.9s (eta 38121s)
step 51000/188000 | lr 7.31e-04 | loss 0.8875 | ce 0.8870 | pde 0.00016 | thermo 0.00833 | quant 0.01382 | osc 0.0001 | val_bpb 1.221 | zeta 0.993 w0 0.644 | coeffs [-0.  0. -0. -0. -0. -0. -0.  0.] | 58,967 tok/s | 14170.3s (eta 38065s)
step 51200/188000 | lr 7.30e-04 | loss 0.7775 | ce 0.7771 | pde 0.00021 | thermo 0.00950 | quant 0.01368 | osc 0.0001 | val_bpb 1.218* | zeta 0.993 w0 0.644 | coeffs [-0.  0.  0.  0.  0. -0. -0. -0.] | 58,968 tok/s | 14225.6s (eta 38009s)
step 51400/188000 | lr 7.29e-04 | loss 0.8269 | ce 0.8265 | pde 0.00023 | thermo 0.00958 | quant 0.01379 | osc 0.0001 | val_bpb 1.217* | zeta 0.994 w0 0.644 | coeffs [-0. -0.  0. -0. -0.  0.  0. -0.] | 58,968 tok/s | 14281.3s (eta 37954s)
step 51600/188000 | lr 7.28e-04 | loss 0.8213 | ce 0.8209 | pde 0.00025 | thermo 0.01006 | quant 0.01376 | osc 0.0001 | val_bpb 1.217 | zeta 0.994 w0 0.644 | coeffs [ 0. -0.  0. -0.  0. -0. -0.  0.] | 58,968 tok/s | 14336.9s (eta 37898s)
step 51800/188000 | lr 7.27e-04 | loss 0.7303 | ce 0.7298 | pde 0.00021 | thermo 0.00810 | quant 0.01393 | osc 0.0001 | val_bpb 1.218 | zeta 0.993 w0 0.644 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 58,969 tok/s | 14392.3s (eta 37842s)
step 52000/188000 | lr 7.26e-04 | loss 0.8027 | ce 0.8023 | pde 0.00024 | thermo 0.00841 | quant 0.01395 | osc 0.0002 | val_bpb 1.220 | zeta 0.994 w0 0.643 | coeffs [ 0. -0.  0.  0. -0. -0.  0. -0.] | 58,969 tok/s | 14447.6s (eta 37786s)
step 52200/188000 | lr 7.26e-04 | loss 0.8306 | ce 0.8302 | pde 0.00022 | thermo 0.00967 | quant 0.01377 | osc 0.0002 | val_bpb 1.221 | zeta 0.993 w0 0.643 | coeffs [-0.  0. -0. -0.  0. -0. -0. -0.] | 58,970 tok/s | 14503.0s (eta 37730s)
step 52400/188000 | lr 7.25e-04 | loss 0.8920 | ce 0.8916 | pde 0.00019 | thermo 0.00899 | quant 0.01367 | osc 0.0002 | val_bpb 1.217 | zeta 0.993 w0 0.644 | coeffs [-0.  0.  0. -0. -0. -0. -0. -0.] | 58,971 tok/s | 14558.4s (eta 37674s)
step 52600/188000 | lr 7.24e-04 | loss 0.7535 | ce 0.7531 | pde 0.00017 | thermo 0.00844 | quant 0.01381 | osc 0.0002 | val_bpb 1.216* | zeta 0.993 w0 0.644 | coeffs [-0. -0. -0.  0. -0.  0. -0. -0.] | 58,972 tok/s | 14613.7s (eta 37618s)
step 52800/188000 | lr 7.23e-04 | loss 0.8100 | ce 0.8096 | pde 0.00025 | thermo 0.00884 | quant 0.01394 | osc 0.0002 | val_bpb 1.216 | zeta 0.994 w0 0.643 | coeffs [-0.  0. -0. -0.  0. -0.  0. -0.] | 58,971 tok/s | 14669.4s (eta 37563s)
step 53000/188000 | lr 7.22e-04 | loss 0.7741 | ce 0.7737 | pde 0.00022 | thermo 0.00828 | quant 0.01394 | osc 0.0001 | val_bpb 1.218 | zeta 0.994 w0 0.644 | coeffs [-0.  0. -0.  0.  0. -0.  0. -0.] | 58,972 tok/s | 14724.7s (eta 37506s)
step 53200/188000 | lr 7.21e-04 | loss 0.7960 | ce 0.7956 | pde 0.00025 | thermo 0.00912 | quant 0.01400 | osc 0.0002 | val_bpb 1.218 | zeta 0.993 w0 0.643 | coeffs [-0. -0. -0. -0.  0. -0. -0. -0.] | 58,973 tok/s | 14780.1s (eta 37450s)
step 53400/188000 | lr 7.20e-04 | loss 0.7787 | ce 0.7783 | pde 0.00023 | thermo 0.00855 | quant 0.01395 | osc 0.0002 | val_bpb 1.214* | zeta 0.993 w0 0.644 | coeffs [-0. -0. -0.  0. -0. -0. -0.  0.] | 58,974 tok/s | 14835.5s (eta 37394s)
step 53600/188000 | lr 7.19e-04 | loss 0.8859 | ce 0.8855 | pde 0.00020 | thermo 0.00870 | quant 0.01382 | osc 0.0002 | val_bpb 1.217 | zeta 0.992 w0 0.644 | coeffs [-0. -0. -0. -0. -0. -0. -0. -0.] | 58,974 tok/s | 14891.1s (eta 37339s)
step 53800/188000 | lr 7.18e-04 | loss 0.8088 | ce 0.8085 | pde 0.00028 | thermo 0.00827 | quant 0.01391 | osc 0.0002 | val_bpb 1.217 | zeta 0.993 w0 0.644 | coeffs [ 0. -0. -0.  0.  0. -0. -0. -0.] | 58,974 tok/s | 14946.5s (eta 37283s)
step 54000/188000 | lr 7.18e-04 | loss 0.8783 | ce 0.8779 | pde 0.00022 | thermo 0.00862 | quant 0.01383 | osc 0.0002 | val_bpb 1.216 | zeta 0.993 w0 0.643 | coeffs [-0. -0. -0.  0.  0.  0. -0. -0.] | 58,975 tok/s | 15001.9s (eta 37227s)
step 54200/188000 | lr 7.17e-04 | loss 0.8039 | ce 0.8035 | pde 0.00023 | thermo 0.00874 | quant 0.01390 | osc 0.0002 | val_bpb 1.213* | zeta 0.994 w0 0.644 | coeffs [-0. -0.  0.  0.  0. -0.  0.  0.] | 58,976 tok/s | 15057.2s (eta 37171s)
step 54400/188000 | lr 7.16e-04 | loss 0.8456 | ce 0.8452 | pde 0.00021 | thermo 0.00785 | quant 0.01383 | osc 0.0002 | val_bpb 1.213* | zeta 0.991 w0 0.645 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 58,975 tok/s | 15112.9s (eta 37115s)
step 54600/188000 | lr 7.15e-04 | loss 0.7541 | ce 0.7537 | pde 0.00021 | thermo 0.00809 | quant 0.01391 | osc 0.0002 | val_bpb 1.214 | zeta 0.993 w0 0.645 | coeffs [ 0.  0. -0. -0.  0. -0. -0. -0.] | 58,975 tok/s | 15168.6s (eta 37060s)
step 54800/188000 | lr 7.14e-04 | loss 0.8466 | ce 0.8462 | pde 0.00027 | thermo 0.01014 | quant 0.01375 | osc 0.0002 | val_bpb 1.212* | zeta 0.994 w0 0.644 | coeffs [-0.  0.  0.  0.  0. -0. -0.  0.] | 58,976 tok/s | 15223.9s (eta 37004s)
step 55000/188000 | lr 7.13e-04 | loss 0.8133 | ce 0.8129 | pde 0.00026 | thermo 0.00932 | quant 0.01390 | osc 0.0002 | val_bpb 1.213 | zeta 0.993 w0 0.644 | coeffs [-0. -0. -0. -0.  0.  0. -0.  0.] | 58,975 tok/s | 15279.6s (eta 36949s)
step 55200/188000 | lr 7.12e-04 | loss 0.8745 | ce 0.8740 | pde 0.00021 | thermo 0.00894 | quant 0.01377 | osc 0.0002 | val_bpb 1.214 | zeta 0.994 w0 0.644 | coeffs [-0.  0. -0.  0. -0.  0.  0. -0.] | 58,976 tok/s | 15334.9s (eta 36893s)
step 55400/188000 | lr 7.11e-04 | loss 0.8452 | ce 0.8447 | pde 0.00017 | thermo 0.00849 | quant 0.01375 | osc 0.0003 | val_bpb 1.214 | zeta 0.992 w0 0.645 | coeffs [ 0.  0.  0.  0.  0. -0. -0.  0.] | 58,977 tok/s | 15390.3s (eta 36837s)
step 55600/188000 | lr 7.10e-04 | loss 0.8186 | ce 0.8182 | pde 0.00024 | thermo 0.00958 | quant 0.01378 | osc 0.0002 | val_bpb 1.213 | zeta 0.993 w0 0.645 | coeffs [-0. -0. -0. -0. -0.  0. -0. -0.] | 58,978 tok/s | 15445.7s (eta 36781s)
step 55800/188000 | lr 7.09e-04 | loss 0.8154 | ce 0.8150 | pde 0.00024 | thermo 0.01008 | quant 0.01372 | osc 0.0004 | val_bpb 1.218 | zeta 0.989 w0 0.646 | coeffs [-0. -0. -0. -0. -0. -0.  0. -0.] | 58,978 tok/s | 15501.0s (eta 36725s)
step 56000/188000 | lr 7.08e-04 | loss 0.7765 | ce 0.7761 | pde 0.00021 | thermo 0.00883 | quant 0.01385 | osc 0.0002 | val_bpb 1.213 | zeta 0.993 w0 0.645 | coeffs [ 0. -0.  0. -0. -0.  0.  0.  0.] | 58,979 tok/s | 15556.4s (eta 36669s)
step 56200/188000 | lr 7.07e-04 | loss 0.8739 | ce 0.8735 | pde 0.00023 | thermo 0.00823 | quant 0.01396 | osc 0.0002 | val_bpb 1.209* | zeta 0.993 w0 0.644 | coeffs [-0.  0. -0. -0. -0.  0.  0. -0.] | 58,980 tok/s | 15611.8s (eta 36613s)
step 56400/188000 | lr 7.06e-04 | loss 0.8495 | ce 0.8492 | pde 0.00023 | thermo 0.00676 | quant 0.01418 | osc 0.0001 | val_bpb 1.211 | zeta 0.994 w0 0.644 | coeffs [-0. -0. -0. -0. -0. -0. -0.  0.] | 58,980 tok/s | 15667.4s (eta 36557s)
step 56600/188000 | lr 7.05e-04 | loss 0.8018 | ce 0.8015 | pde 0.00018 | thermo 0.00462 | quant 0.01448 | osc 0.0001 | val_bpb 1.210 | zeta 0.994 w0 0.644 | coeffs [-0. -0. -0. -0.  0.  0.  0. -0.] | 58,980 tok/s | 15722.8s (eta 36501s)
step 56800/188000 | lr 7.04e-04 | loss 0.7810 | ce 0.7807 | pde 0.00020 | thermo 0.00370 | quant 0.01465 | osc 0.0001 | val_bpb 1.208* | zeta 0.993 w0 0.644 | coeffs [-0. -0.  0.  0.  0.  0.  0.  0.] | 58,981 tok/s | 15778.2s (eta 36445s)
step 57000/188000 | lr 7.04e-04 | loss 0.8380 | ce 0.8377 | pde 0.00021 | thermo 0.00425 | quant 0.01479 | osc 0.0001 | val_bpb 1.210 | zeta 0.995 w0 0.644 | coeffs [-0. -0.  0. -0. -0.  0. -0. -0.] | 58,980 tok/s | 15833.8s (eta 36390s)
step 57200/188000 | lr 7.03e-04 | loss 0.8620 | ce 0.8617 | pde 0.00009 | thermo 0.00359 | quant 0.01468 | osc 0.0001 | val_bpb 1.210 | zeta 0.994 w0 0.644 | coeffs [-0.  0. -0. -0.  0. -0.  0. -0.] | 58,981 tok/s | 15889.2s (eta 36334s)
step 57400/188000 | lr 7.02e-04 | loss 0.8993 | ce 0.8991 | pde 0.00007 | thermo 0.00365 | quant 0.01484 | osc 0.0001 | val_bpb 1.211 | zeta 0.992 w0 0.645 | coeffs [-0. -0.  0. -0. -0.  0. -0. -0.] | 58,982 tok/s | 15944.6s (eta 36278s)
step 57600/188000 | lr 7.01e-04 | loss 0.8577 | ce 0.8574 | pde 0.00003 | thermo 0.00356 | quant 0.01481 | osc 0.0001 | val_bpb 1.211 | zeta 0.994 w0 0.645 | coeffs [-0. -0.  0. -0.  0.  0.  0.  0.] | 58,983 tok/s | 15999.9s (eta 36222s)
step 57800/188000 | lr 7.00e-04 | loss 0.7629 | ce 0.7627 | pde 0.00002 | thermo 0.00270 | quant 0.01482 | osc 0.0001 | val_bpb 1.207* | zeta 0.993 w0 0.645 | coeffs [-0. -0.  0. -0.  0. -0. -0. -0.] | 58,983 tok/s | 16055.3s (eta 36166s)
step 58000/188000 | lr 6.99e-04 | loss 0.8719 | ce 0.8717 | pde 0.00003 | thermo 0.00347 | quant 0.01483 | osc 0.0001 | val_bpb 1.205* | zeta 0.994 w0 0.646 | coeffs [-0.  0.  0.  0.  0.  0.  0.  0.] | 58,983 tok/s | 16111.0s (eta 36111s)
step 58200/188000 | lr 6.98e-04 | loss 0.7837 | ce 0.7835 | pde 0.00002 | thermo 0.00343 | quant 0.01488 | osc 0.0001 | val_bpb 1.206 | zeta 0.994 w0 0.646 | coeffs [-0. -0. -0.  0.  0. -0.  0. -0.] | 58,983 tok/s | 16166.6s (eta 36055s)
step 58400/188000 | lr 6.97e-04 | loss 0.7723 | ce 0.7721 | pde 0.00001 | thermo 0.00262 | quant 0.01485 | osc 0.0001 | val_bpb 1.212 | zeta 0.993 w0 0.647 | coeffs [-0. -0. -0.  0. -0. -0. -0. -0.] | 58,983 tok/s | 16222.0s (eta 35999s)
step 58600/188000 | lr 6.96e-04 | loss 0.8768 | ce 0.8765 | pde 0.00001 | thermo 0.00313 | quant 0.01498 | osc 0.0001 | val_bpb 1.206 | zeta 0.993 w0 0.647 | coeffs [-0. -0. -0.  0. -0.  0. -0. -0.] | 58,984 tok/s | 16277.4s (eta 35944s)
step 58800/188000 | lr 6.95e-04 | loss 0.9246 | ce 0.9243 | pde 0.00001 | thermo 0.00347 | quant 0.01493 | osc 0.0001 | val_bpb 1.207 | zeta 0.993 w0 0.647 | coeffs [-0.  0.  0.  0.  0. -0. -0.  0.] | 58,985 tok/s | 16332.7s (eta 35888s)
step 59000/188000 | lr 6.94e-04 | loss 0.8470 | ce 0.8468 | pde 0.00001 | thermo 0.00272 | quant 0.01491 | osc 0.0001 | val_bpb 1.202* | zeta 0.993 w0 0.648 | coeffs [-0. -0. -0. -0.  0. -0.  0. -0.] | 58,985 tok/s | 16388.1s (eta 35832s)
step 59200/188000 | lr 6.93e-04 | loss 0.7892 | ce 0.7890 | pde 0.00001 | thermo 0.00227 | quant 0.01490 | osc 0.0001 | val_bpb 1.206 | zeta 0.994 w0 0.647 | coeffs [ 0. -0. -0.  0.  0.  0.  0. -0.] | 58,985 tok/s | 16443.8s (eta 35776s)
step 59400/188000 | lr 6.92e-04 | loss 0.9208 | ce 0.9206 | pde 0.00001 | thermo 0.00255 | quant 0.01488 | osc 0.0001 | val_bpb 1.206 | zeta 0.994 w0 0.648 | coeffs [-0. -0. -0.  0.  0. -0.  0. -0.] | 58,985 tok/s | 16499.2s (eta 35720s)
step 59600/188000 | lr 6.91e-04 | loss 0.8782 | ce 0.8780 | pde 0.00001 | thermo 0.00282 | quant 0.01490 | osc 0.0001 | val_bpb 1.203 | zeta 0.994 w0 0.648 | coeffs [-0.  0.  0. -0. -0.  0. -0.  0.] | 58,986 tok/s | 16554.5s (eta 35664s)
step 59800/188000 | lr 6.90e-04 | loss 0.8640 | ce 0.8638 | pde 0.00001 | thermo 0.00274 | quant 0.01489 | osc 0.0001 | val_bpb 1.204 | zeta 0.993 w0 0.649 | coeffs [-0.  0. -0.  0. -0.  0.  0. -0.] | 58,987 tok/s | 16609.9s (eta 35609s)
step 60000/188000 | lr 6.89e-04 | loss 0.7977 | ce 0.7975 | pde 0.00001 | thermo 0.00315 | quant 0.01494 | osc 0.0001 | val_bpb 1.203 | zeta 0.994 w0 0.648 | coeffs [-0. -0.  0. -0. -0.  0.  0. -0.] | 58,987 tok/s | 16665.3s (eta 35553s)
step 60200/188000 | lr 6.88e-04 | loss 0.8262 | ce 0.8260 | pde 0.00001 | thermo 0.00263 | quant 0.01492 | osc 0.0001 | val_bpb 1.206 | zeta 0.994 w0 0.649 | coeffs [-0. -0.  0. -0. -0.  0. -0.  0.] | 58,988 tok/s | 16720.6s (eta 35497s)
step 60400/188000 | lr 6.86e-04 | loss 0.8966 | ce 0.8963 | pde 0.00000 | thermo 0.00251 | quant 0.01492 | osc 0.0001 | val_bpb 1.203 | zeta 0.993 w0 0.650 | coeffs [-0. -0.  0. -0. -0. -0.  0. -0.] | 58,989 tok/s | 16776.0s (eta 35441s)
step 60600/188000 | lr 6.85e-04 | loss 0.8355 | ce 0.8353 | pde 0.00001 | thermo 0.00288 | quant 0.01493 | osc 0.0001 | val_bpb 1.203 | zeta 0.993 w0 0.650 | coeffs [-0.  0. -0. -0.  0.  0. -0. -0.] | 58,989 tok/s | 16831.3s (eta 35385s)
step 60800/188000 | lr 6.84e-04 | loss 0.8287 | ce 0.8284 | pde 0.00001 | thermo 0.00292 | quant 0.01496 | osc 0.0001 | val_bpb 1.203 | zeta 0.992 w0 0.651 | coeffs [-0. -0. -0.  0. -0. -0. -0. -0.] | 58,990 tok/s | 16886.7s (eta 35329s)
step 61000/188000 | lr 6.83e-04 | loss 0.8806 | ce 0.8804 | pde 0.00002 | thermo 0.00274 | quant 0.01487 | osc 0.0001 | val_bpb 1.203 | zeta 0.992 w0 0.652 | coeffs [ 0.  0. -0. -0. -0. -0.  0. -0.] | 58,991 tok/s | 16942.0s (eta 35273s)
step 61200/188000 | lr 6.82e-04 | loss 0.8384 | ce 0.8382 | pde 0.00000 | thermo 0.00254 | quant 0.01496 | osc 0.0001 | val_bpb 1.205 | zeta 0.993 w0 0.651 | coeffs [-0.  0. -0. -0. -0. -0. -0. -0.] | 58,991 tok/s | 16997.4s (eta 35217s)
step 61400/188000 | lr 6.81e-04 | loss 0.8192 | ce 0.8190 | pde 0.00003 | thermo 0.00265 | quant 0.01493 | osc 0.0001 | val_bpb 1.203 | zeta 0.994 w0 0.650 | coeffs [ 0.  0.  0. -0. -0.  0.  0. -0.] | 58,992 tok/s | 17052.8s (eta 35161s)
step 61600/188000 | lr 6.80e-04 | loss 0.8417 | ce 0.8415 | pde 0.00001 | thermo 0.00291 | quant 0.01491 | osc 0.0001 | val_bpb 1.204 | zeta 0.994 w0 0.650 | coeffs [ 0.  0. -0.  0.  0. -0.  0. -0.] | 58,993 tok/s | 17108.2s (eta 35105s)
step 61800/188000 | lr 6.79e-04 | loss 0.7753 | ce 0.7751 | pde 0.00001 | thermo 0.00238 | quant 0.01491 | osc 0.0001 | val_bpb 1.201* | zeta 0.994 w0 0.651 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 58,993 tok/s | 17163.5s (eta 35049s)
step 62000/188000 | lr 6.78e-04 | loss 0.8295 | ce 0.8293 | pde 0.00000 | thermo 0.00250 | quant 0.01495 | osc 0.0001 | val_bpb 1.201 | zeta 0.994 w0 0.651 | coeffs [-0. -0.  0. -0. -0.  0. -0.  0.] | 58,993 tok/s | 17219.2s (eta 34994s)
step 62200/188000 | lr 6.77e-04 | loss 0.8495 | ce 0.8493 | pde 0.00001 | thermo 0.00224 | quant 0.01484 | osc 0.0001 | val_bpb 1.200* | zeta 0.993 w0 0.652 | coeffs [-0. -0.  0. -0.  0.  0. -0.  0.] | 58,993 tok/s | 17274.5s (eta 34938s)
step 62400/188000 | lr 6.76e-04 | loss 0.7522 | ce 0.7520 | pde 0.00009 | thermo 0.00242 | quant 0.01485 | osc 0.0002 | val_bpb 1.202 | zeta 0.993 w0 0.652 | coeffs [-0.  0.  0.  0.  0.  0. -0. -0.] | 58,993 tok/s | 17330.2s (eta 34883s)
step 62600/188000 | lr 6.75e-04 | loss 0.7386 | ce 0.7384 | pde 0.00001 | thermo 0.00234 | quant 0.01494 | osc 0.0003 | val_bpb 1.201 | zeta 0.994 w0 0.653 | coeffs [ 0. -0. -0.  0.  0. -0. -0.  0.] | 58,994 tok/s | 17385.5s (eta 34827s)
step 62800/188000 | lr 6.74e-04 | loss 0.8419 | ce 0.8417 | pde 0.00001 | thermo 0.00224 | quant 0.01486 | osc 0.0003 | val_bpb 1.198* | zeta 0.993 w0 0.654 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 58,994 tok/s | 17440.9s (eta 34771s)
step 63000/188000 | lr 6.73e-04 | loss 0.8603 | ce 0.8601 | pde 0.00000 | thermo 0.00276 | quant 0.01493 | osc 0.0003 | val_bpb 1.196* | zeta 0.993 w0 0.654 | coeffs [-0. -0.  0.  0. -0.  0.  0.  0.] | 58,994 tok/s | 17496.6s (eta 34715s)
step 63200/188000 | lr 6.72e-04 | loss 0.7836 | ce 0.7833 | pde 0.00002 | thermo 0.00257 | quant 0.01495 | osc 0.0002 | val_bpb 1.196* | zeta 0.993 w0 0.654 | coeffs [-0.  0. -0.  0. -0. -0. -0.  0.] | 58,994 tok/s | 17552.2s (eta 34660s)
step 63400/188000 | lr 6.71e-04 | loss 0.8144 | ce 0.8142 | pde 0.00002 | thermo 0.00234 | quant 0.01487 | osc 0.0002 | val_bpb 1.197 | zeta 0.993 w0 0.655 | coeffs [-0. -0. -0.  0.  0. -0.  0.  0.] | 58,993 tok/s | 17607.9s (eta 34605s)
step 63600/188000 | lr 6.69e-04 | loss 0.8955 | ce 0.8953 | pde 0.00000 | thermo 0.00248 | quant 0.01489 | osc 0.0002 | val_bpb 1.196 | zeta 0.993 w0 0.655 | coeffs [ 0. -0. -0.  0.  0. -0.  0. -0.] | 58,994 tok/s | 17663.2s (eta 34549s)
step 63800/188000 | lr 6.68e-04 | loss 0.7963 | ce 0.7961 | pde 0.00003 | thermo 0.00247 | quant 0.01492 | osc 0.0003 | val_bpb 1.199 | zeta 0.993 w0 0.656 | coeffs [-0.  0.  0. -0. -0.  0. -0.  0.] | 58,994 tok/s | 17718.6s (eta 34493s)
step 64000/188000 | lr 6.67e-04 | loss 0.8962 | ce 0.8960 | pde 0.00000 | thermo 0.00243 | quant 0.01488 | osc 0.0003 | val_bpb 1.197 | zeta 0.993 w0 0.656 | coeffs [-0.  0. -0. -0.  0.  0. -0. -0.] | 58,995 tok/s | 17773.9s (eta 34437s)
step 64200/188000 | lr 6.66e-04 | loss 0.8087 | ce 0.8085 | pde 0.00002 | thermo 0.00240 | quant 0.01484 | osc 0.0003 | val_bpb 1.198 | zeta 0.994 w0 0.656 | coeffs [ 0.  0.  0.  0.  0. -0.  0. -0.] | 58,996 tok/s | 17829.3s (eta 34381s)
step 64400/188000 | lr 6.65e-04 | loss 0.8222 | ce 0.8220 | pde 0.00000 | thermo 0.00259 | quant 0.01498 | osc 0.0003 | val_bpb 1.198 | zeta 0.994 w0 0.656 | coeffs [ 0.  0. -0.  0. -0. -0. -0. -0.] | 58,996 tok/s | 17884.7s (eta 34325s)
step 64600/188000 | lr 6.64e-04 | loss 0.8954 | ce 0.8952 | pde 0.00003 | thermo 0.00242 | quant 0.01495 | osc 0.0003 | val_bpb 1.200 | zeta 0.994 w0 0.657 | coeffs [-0. -0. -0.  0.  0.  0. -0.  0.] | 58,997 tok/s | 17940.0s (eta 34269s)
step 64800/188000 | lr 6.63e-04 | loss 0.7645 | ce 0.7644 | pde 0.00000 | thermo 0.00260 | quant 0.01486 | osc 0.0003 | val_bpb 1.198 | zeta 0.994 w0 0.657 | coeffs [-0.  0. -0. -0.  0. -0. -0. -0.] | 58,997 tok/s | 17995.4s (eta 34214s)
step 65000/188000 | lr 6.62e-04 | loss 0.9121 | ce 0.9119 | pde 0.00000 | thermo 0.00242 | quant 0.01488 | osc 0.0003 | val_bpb 1.199 | zeta 0.994 w0 0.658 | coeffs [ 0. -0. -0. -0. -0.  0. -0.  0.] | 58,998 tok/s | 18050.8s (eta 34158s)
step 65200/188000 | lr 6.61e-04 | loss 0.8038 | ce 0.8035 | pde 0.00000 | thermo 0.00285 | quant 0.01494 | osc 0.0003 | val_bpb 1.197 | zeta 0.993 w0 0.659 | coeffs [-0. -0.  0.  0. -0.  0.  0.  0.] | 58,999 tok/s | 18106.1s (eta 34102s)
step 65400/188000 | lr 6.59e-04 | loss 0.7827 | ce 0.7825 | pde 0.00000 | thermo 0.00249 | quant 0.01485 | osc 0.0003 | val_bpb 1.196 | zeta 0.993 w0 0.660 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 58,999 tok/s | 18161.5s (eta 34046s)
step 65600/188000 | lr 6.58e-04 | loss 0.7738 | ce 0.7736 | pde 0.00001 | thermo 0.00250 | quant 0.01485 | osc 0.0003 | val_bpb 1.196 | zeta 0.993 w0 0.660 | coeffs [-0. -0.  0. -0.  0. -0.  0.  0.] | 59,000 tok/s | 18216.9s (eta 33990s)
step 65800/188000 | lr 6.57e-04 | loss 0.8259 | ce 0.8257 | pde 0.00001 | thermo 0.00251 | quant 0.01491 | osc 0.0002 | val_bpb 1.196* | zeta 0.993 w0 0.661 | coeffs [ 0.  0. -0.  0.  0.  0. -0.  0.] | 59,000 tok/s | 18272.2s (eta 33934s)
step 66000/188000 | lr 6.56e-04 | loss 0.7796 | ce 0.7794 | pde 0.00001 | thermo 0.00217 | quant 0.01487 | osc 0.0002 | val_bpb 1.198 | zeta 0.993 w0 0.660 | coeffs [-0.  0. -0. -0.  0.  0.  0. -0.] | 59,000 tok/s | 18327.9s (eta 33879s)
step 66200/188000 | lr 6.55e-04 | loss 0.8669 | ce 0.8667 | pde 0.00000 | thermo 0.00243 | quant 0.01489 | osc 0.0002 | val_bpb 1.197 | zeta 0.994 w0 0.661 | coeffs [-0.  0.  0. -0.  0. -0.  0. -0.] | 59,000 tok/s | 18383.3s (eta 33823s)
step 66400/188000 | lr 6.54e-04 | loss 0.8308 | ce 0.8306 | pde 0.00000 | thermo 0.00225 | quant 0.01491 | osc 0.0002 | val_bpb 1.197 | zeta 0.993 w0 0.661 | coeffs [ 0. -0.  0.  0.  0.  0.  0.  0.] | 59,001 tok/s | 18438.6s (eta 33767s)
step 66600/188000 | lr 6.53e-04 | loss 0.8424 | ce 0.8423 | pde 0.00001 | thermo 0.00250 | quant 0.01490 | osc 0.0002 | val_bpb 1.193* | zeta 0.994 w0 0.661 | coeffs [-0.  0.  0. -0. -0.  0.  0.  0.] | 59,002 tok/s | 18494.0s (eta 33711s)
step 66800/188000 | lr 6.51e-04 | loss 0.7485 | ce 0.7483 | pde 0.00001 | thermo 0.00217 | quant 0.01485 | osc 0.0002 | val_bpb 1.194 | zeta 0.993 w0 0.661 | coeffs [-0.  0. -0.  0. -0. -0. -0. -0.] | 59,001 tok/s | 18549.7s (eta 33656s)
step 67000/188000 | lr 6.50e-04 | loss 0.8655 | ce 0.8653 | pde 0.00000 | thermo 0.00252 | quant 0.01486 | osc 0.0002 | val_bpb 1.195 | zeta 0.992 w0 0.663 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 59,002 tok/s | 18605.0s (eta 33600s)
step 67200/188000 | lr 6.49e-04 | loss 0.9232 | ce 0.9231 | pde 0.00001 | thermo 0.00237 | quant 0.01482 | osc 0.0002 | val_bpb 1.194 | zeta 0.994 w0 0.662 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 59,002 tok/s | 18660.4s (eta 33544s)
step 67400/188000 | lr 6.48e-04 | loss 0.8042 | ce 0.8040 | pde 0.00000 | thermo 0.00228 | quant 0.01489 | osc 0.0002 | val_bpb 1.195 | zeta 0.993 w0 0.662 | coeffs [ 0.  0.  0.  0.  0.  0. -0. -0.] | 59,003 tok/s | 18715.7s (eta 33488s)
step 67600/188000 | lr 6.47e-04 | loss 0.9026 | ce 0.9024 | pde 0.00001 | thermo 0.00254 | quant 0.01491 | osc 0.0002 | val_bpb 1.192* | zeta 0.993 w0 0.663 | coeffs [-0.  0. -0.  0.  0. -0. -0. -0.] | 59,003 tok/s | 18771.1s (eta 33433s)
step 67800/188000 | lr 6.46e-04 | loss 0.8022 | ce 0.8020 | pde 0.00000 | thermo 0.00223 | quant 0.01484 | osc 0.0002 | val_bpb 1.193 | zeta 0.993 w0 0.663 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 59,003 tok/s | 18826.8s (eta 33377s)
step 68000/188000 | lr 6.44e-04 | loss 0.7993 | ce 0.7991 | pde 0.00000 | thermo 0.00225 | quant 0.01482 | osc 0.0002 | val_bpb 1.194 | zeta 0.993 w0 0.663 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 59,004 tok/s | 18882.1s (eta 33321s)
step 68200/188000 | lr 6.43e-04 | loss 0.7946 | ce 0.7944 | pde 0.00000 | thermo 0.00255 | quant 0.01500 | osc 0.0002 | val_bpb 1.193 | zeta 0.993 w0 0.664 | coeffs [ 0.  0.  0.  0. -0.  0.  0. -0.] | 59,004 tok/s | 18937.5s (eta 33266s)
step 68400/188000 | lr 6.42e-04 | loss 0.8469 | ce 0.8467 | pde 0.00001 | thermo 0.00234 | quant 0.01481 | osc 0.0002 | val_bpb 1.191* | zeta 0.994 w0 0.663 | coeffs [-0.  0.  0. -0.  0.  0. -0. -0.] | 59,005 tok/s | 18992.9s (eta 33210s)
step 68600/188000 | lr 6.41e-04 | loss 0.8578 | ce 0.8576 | pde 0.00002 | thermo 0.00246 | quant 0.01483 | osc 0.0002 | val_bpb 1.193 | zeta 0.993 w0 0.665 | coeffs [ 0.  0.  0. -0.  0.  0. -0.  0.] | 59,004 tok/s | 19048.5s (eta 33154s)
step 68800/188000 | lr 6.40e-04 | loss 0.8363 | ce 0.8361 | pde 0.00000 | thermo 0.00241 | quant 0.01487 | osc 0.0002 | val_bpb 1.191* | zeta 0.993 w0 0.664 | coeffs [-0.  0.  0.  0. -0.  0.  0.  0.] | 59,005 tok/s | 19103.9s (eta 33099s)
step 69000/188000 | lr 6.38e-04 | loss 0.8297 | ce 0.8295 | pde 0.00000 | thermo 0.00276 | quant 0.01492 | osc 0.0002 | val_bpb 1.190* | zeta 0.994 w0 0.665 | coeffs [-0. -0. -0. -0.  0.  0.  0. -0.] | 59,004 tok/s | 19159.5s (eta 33043s)
step 69200/188000 | lr 6.37e-04 | loss 0.8566 | ce 0.8564 | pde 0.00000 | thermo 0.00249 | quant 0.01494 | osc 0.0002 | val_bpb 1.192 | zeta 0.994 w0 0.666 | coeffs [ 0. -0. -0.  0. -0.  0.  0.  0.] | 59,004 tok/s | 19215.2s (eta 32988s)
step 69400/188000 | lr 6.36e-04 | loss 0.7923 | ce 0.7921 | pde 0.00001 | thermo 0.00236 | quant 0.01484 | osc 0.0002 | val_bpb 1.192 | zeta 0.993 w0 0.667 | coeffs [-0. -0.  0. -0.  0.  0.  0. -0.] | 59,004 tok/s | 19270.6s (eta 32932s)
step 69600/188000 | lr 6.35e-04 | loss 0.9346 | ce 0.9344 | pde 0.00000 | thermo 0.00241 | quant 0.01494 | osc 0.0002 | val_bpb 1.189* | zeta 0.994 w0 0.666 | coeffs [ 0.  0. -0. -0. -0.  0.  0. -0.] | 59,005 tok/s | 19325.9s (eta 32876s)
step 69800/188000 | lr 6.34e-04 | loss 0.8521 | ce 0.8519 | pde 0.00001 | thermo 0.00253 | quant 0.01488 | osc 0.0002 | val_bpb 1.189 | zeta 0.994 w0 0.666 | coeffs [-0.  0.  0. -0. -0.  0.  0.  0.] | 59,005 tok/s | 19381.6s (eta 32821s)
step 70000/188000 | lr 6.32e-04 | loss 0.8182 | ce 0.8180 | pde 0.00000 | thermo 0.00220 | quant 0.01481 | osc 0.0001 | val_bpb 1.190 | zeta 0.993 w0 0.667 | coeffs [-0.  0.  0. -0. -0.  0. -0. -0.] | 59,005 tok/s | 19437.0s (eta 32765s)
step 70200/188000 | lr 6.31e-04 | loss 0.8766 | ce 0.8764 | pde 0.00000 | thermo 0.00212 | quant 0.01490 | osc 0.0001 | val_bpb 1.188* | zeta 0.993 w0 0.667 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 59,006 tok/s | 19492.3s (eta 32709s)
step 70400/188000 | lr 6.30e-04 | loss 0.8315 | ce 0.8313 | pde 0.00000 | thermo 0.00256 | quant 0.01490 | osc 0.0001 | val_bpb 1.190 | zeta 0.994 w0 0.667 | coeffs [ 0. -0.  0.  0. -0. -0. -0. -0.] | 59,005 tok/s | 19548.0s (eta 32654s)
step 70600/188000 | lr 6.29e-04 | loss 0.7778 | ce 0.7776 | pde 0.00000 | thermo 0.00234 | quant 0.01481 | osc 0.0001 | val_bpb 1.188 | zeta 0.993 w0 0.667 | coeffs [ 0.  0. -0. -0. -0.  0.  0. -0.] | 59,006 tok/s | 19603.3s (eta 32598s)
step 70800/188000 | lr 6.28e-04 | loss 0.8575 | ce 0.8573 | pde 0.00001 | thermo 0.00270 | quant 0.01487 | osc 0.0002 | val_bpb 1.190 | zeta 0.993 w0 0.667 | coeffs [ 0.  0. -0.  0.  0. -0. -0.  0.] | 59,006 tok/s | 19658.7s (eta 32542s)
step 71000/188000 | lr 6.26e-04 | loss 0.9193 | ce 0.9191 | pde 0.00000 | thermo 0.00256 | quant 0.01490 | osc 0.0001 | val_bpb 1.191 | zeta 0.994 w0 0.667 | coeffs [-0.  0. -0. -0.  0. -0. -0. -0.] | 59,007 tok/s | 19714.1s (eta 32487s)
step 71200/188000 | lr 6.25e-04 | loss 0.7256 | ce 0.7254 | pde 0.00001 | thermo 0.00213 | quant 0.01480 | osc 0.0001 | val_bpb 1.190 | zeta 0.993 w0 0.668 | coeffs [ 0. -0. -0. -0. -0. -0. -0. -0.] | 59,007 tok/s | 19769.4s (eta 32431s)
step 71400/188000 | lr 6.24e-04 | loss 0.8580 | ce 0.8579 | pde 0.00000 | thermo 0.00248 | quant 0.01487 | osc 0.0001 | val_bpb 1.189 | zeta 0.993 w0 0.668 | coeffs [-0.  0.  0.  0.  0.  0. -0. -0.] | 59,008 tok/s | 19824.8s (eta 32375s)
step 71600/188000 | lr 6.23e-04 | loss 0.8121 | ce 0.8119 | pde 0.00001 | thermo 0.00303 | quant 0.01488 | osc 0.0001 | val_bpb 1.188 | zeta 0.993 w0 0.669 | coeffs [-0.  0. -0.  0. -0.  0. -0. -0.] | 59,008 tok/s | 19880.1s (eta 32319s)
step 71800/188000 | lr 6.21e-04 | loss 0.8148 | ce 0.8146 | pde 0.00001 | thermo 0.00209 | quant 0.01482 | osc 0.0001 | val_bpb 1.189 | zeta 0.993 w0 0.668 | coeffs [-0. -0. -0.  0.  0.  0.  0. -0.] | 59,009 tok/s | 19935.5s (eta 32263s)
step 72000/188000 | lr 6.20e-04 | loss 0.8216 | ce 0.8214 | pde 0.00000 | thermo 0.00257 | quant 0.01494 | osc 0.0001 | val_bpb 1.192 | zeta 0.994 w0 0.667 | coeffs [-0.  0. -0.  0.  0.  0.  0.  0.] | 59,009 tok/s | 19990.9s (eta 32208s)
step 72200/188000 | lr 6.19e-04 | loss 0.7469 | ce 0.7467 | pde 0.00002 | thermo 0.00225 | quant 0.01488 | osc 0.0001 | val_bpb 1.186* | zeta 0.994 w0 0.668 | coeffs [-0. -0.  0.  0. -0.  0.  0.  0.] | 59,010 tok/s | 20046.2s (eta 32152s)
step 72400/188000 | lr 6.18e-04 | loss 0.7480 | ce 0.7478 | pde 0.00001 | thermo 0.00240 | quant 0.01488 | osc 0.0001 | val_bpb 1.187 | zeta 0.992 w0 0.668 | coeffs [-0.  0.  0. -0. -0.  0. -0. -0.] | 59,009 tok/s | 20101.9s (eta 32096s)
step 72600/188000 | lr 6.16e-04 | loss 0.6637 | ce 0.6635 | pde 0.00005 | thermo 0.00248 | quant 0.01489 | osc 0.0001 | val_bpb 1.185* | zeta 0.994 w0 0.668 | coeffs [-0.  0.  0. -0. -0. -0.  0.  0.] | 59,010 tok/s | 20157.3s (eta 32041s)
step 72800/188000 | lr 6.15e-04 | loss 0.8383 | ce 0.8381 | pde 0.00000 | thermo 0.00215 | quant 0.01483 | osc 0.0001 | val_bpb 1.184* | zeta 0.994 w0 0.668 | coeffs [-0. -0. -0.  0. -0.  0. -0. -0.] | 59,010 tok/s | 20212.9s (eta 31985s)
step 73000/188000 | lr 6.14e-04 | loss 0.7861 | ce 0.7859 | pde 0.00000 | thermo 0.00234 | quant 0.01490 | osc 0.0001 | val_bpb 1.184* | zeta 0.995 w0 0.668 | coeffs [-0.  0.  0.  0. -0.  0.  0. -0.] | 59,009 tok/s | 20268.6s (eta 31930s)
step 73200/188000 | lr 6.13e-04 | loss 0.7853 | ce 0.7851 | pde 0.00004 | thermo 0.00206 | quant 0.01488 | osc 0.0002 | val_bpb 1.185 | zeta 0.994 w0 0.669 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,009 tok/s | 20324.3s (eta 31875s)
step 73400/188000 | lr 6.11e-04 | loss 0.8333 | ce 0.8331 | pde 0.00000 | thermo 0.00225 | quant 0.01482 | osc 0.0002 | val_bpb 1.184* | zeta 0.993 w0 0.670 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 59,009 tok/s | 20379.6s (eta 31819s)
step 73600/188000 | lr 6.10e-04 | loss 0.8124 | ce 0.8122 | pde 0.00001 | thermo 0.00210 | quant 0.01488 | osc 0.0001 | val_bpb 1.186 | zeta 0.994 w0 0.669 | coeffs [ 0.  0. -0.  0.  0. -0.  0. -0.] | 59,009 tok/s | 20435.3s (eta 31764s)
step 73800/188000 | lr 6.09e-04 | loss 0.8237 | ce 0.8235 | pde 0.00000 | thermo 0.00238 | quant 0.01491 | osc 0.0001 | val_bpb 1.184 | zeta 0.993 w0 0.670 | coeffs [ 0. -0. -0.  0.  0. -0. -0. -0.] | 59,009 tok/s | 20490.7s (eta 31708s)
step 74000/188000 | lr 6.08e-04 | loss 0.8293 | ce 0.8291 | pde 0.00000 | thermo 0.00238 | quant 0.01485 | osc 0.0001 | val_bpb 1.184 | zeta 0.994 w0 0.670 | coeffs [ 0. -0.  0.  0. -0.  0.  0.  0.] | 59,010 tok/s | 20546.1s (eta 31652s)
step 74200/188000 | lr 6.06e-04 | loss 0.7759 | ce 0.7757 | pde 0.00001 | thermo 0.00242 | quant 0.01485 | osc 0.0001 | val_bpb 1.185 | zeta 0.993 w0 0.670 | coeffs [-0. -0. -0. -0.  0. -0.  0.  0.] | 59,010 tok/s | 20601.5s (eta 31596s)
step 74400/188000 | lr 6.05e-04 | loss 0.8414 | ce 0.8412 | pde 0.00001 | thermo 0.00250 | quant 0.01489 | osc 0.0001 | val_bpb 1.183* | zeta 0.993 w0 0.671 | coeffs [ 0. -0.  0.  0. -0.  0.  0.  0.] | 59,010 tok/s | 20656.8s (eta 31541s)
step 74600/188000 | lr 6.04e-04 | loss 0.8116 | ce 0.8114 | pde 0.00002 | thermo 0.00253 | quant 0.01492 | osc 0.0001 | val_bpb 1.184 | zeta 0.993 w0 0.671 | coeffs [-0.  0.  0.  0.  0.  0.  0. -0.] | 59,010 tok/s | 20712.5s (eta 31485s)
step 74800/188000 | lr 6.03e-04 | loss 0.7820 | ce 0.7819 | pde 0.00002 | thermo 0.00257 | quant 0.01487 | osc 0.0001 | val_bpb 1.185 | zeta 0.994 w0 0.671 | coeffs [ 0. -0. -0.  0.  0. -0.  0.  0.] | 59,011 tok/s | 20767.9s (eta 31429s)
step 75000/188000 | lr 6.01e-04 | loss 0.7699 | ce 0.7697 | pde 0.00000 | thermo 0.00269 | quant 0.01489 | osc 0.0001 | val_bpb 1.182* | zeta 0.992 w0 0.672 | coeffs [-0.  0.  0. -0. -0. -0. -0.  0.] | 59,011 tok/s | 20823.2s (eta 31374s)
step 75200/188000 | lr 6.00e-04 | loss 0.7604 | ce 0.7602 | pde 0.00000 | thermo 0.00264 | quant 0.01484 | osc 0.0001 | val_bpb 1.180* | zeta 0.993 w0 0.672 | coeffs [ 0.  0. -0.  0. -0. -0.  0. -0.] | 59,011 tok/s | 20878.9s (eta 31318s)
step 75400/188000 | lr 5.99e-04 | loss 0.7835 | ce 0.7834 | pde 0.00000 | thermo 0.00269 | quant 0.01487 | osc 0.0001 | val_bpb 1.182 | zeta 0.993 w0 0.673 | coeffs [ 0. -0. -0.  0.  0.  0.  0. -0.] | 59,010 tok/s | 20934.6s (eta 31263s)
step 75600/188000 | lr 5.97e-04 | loss 0.6872 | ce 0.6870 | pde 0.00000 | thermo 0.00197 | quant 0.01487 | osc 0.0001 | val_bpb 1.183 | zeta 0.993 w0 0.673 | coeffs [ 0. -0.  0. -0. -0. -0.  0. -0.] | 59,011 tok/s | 20990.0s (eta 31207s)
step 75800/188000 | lr 5.96e-04 | loss 0.8471 | ce 0.8469 | pde 0.00001 | thermo 0.00220 | quant 0.01489 | osc 0.0001 | val_bpb 1.183 | zeta 0.995 w0 0.672 | coeffs [-0. -0. -0. -0. -0. -0.  0.  0.] | 59,011 tok/s | 21045.3s (eta 31152s)
step 76000/188000 | lr 5.95e-04 | loss 0.7829 | ce 0.7827 | pde 0.00002 | thermo 0.00234 | quant 0.01486 | osc 0.0001 | val_bpb 1.182 | zeta 0.994 w0 0.672 | coeffs [-0. -0.  0.  0.  0.  0.  0. -0.] | 59,012 tok/s | 21100.7s (eta 31096s)
step 76200/188000 | lr 5.94e-04 | loss 0.8485 | ce 0.8483 | pde 0.00002 | thermo 0.00237 | quant 0.01490 | osc 0.0001 | val_bpb 1.181 | zeta 0.994 w0 0.672 | coeffs [ 0. -0.  0. -0. -0. -0.  0.  0.] | 59,012 tok/s | 21156.1s (eta 31040s)
step 76400/188000 | lr 5.92e-04 | loss 0.7654 | ce 0.7652 | pde 0.00000 | thermo 0.00265 | quant 0.01494 | osc 0.0001 | val_bpb 1.182 | zeta 0.994 w0 0.673 | coeffs [ 0.  0. -0.  0.  0. -0.  0.  0.] | 59,012 tok/s | 21211.4s (eta 30984s)
step 76600/188000 | lr 5.91e-04 | loss 0.8129 | ce 0.8127 | pde 0.00002 | thermo 0.00239 | quant 0.01489 | osc 0.0001 | val_bpb 1.180* | zeta 0.993 w0 0.673 | coeffs [ 0. -0. -0.  0.  0.  0. -0. -0.] | 59,013 tok/s | 21266.8s (eta 30928s)
step 76800/188000 | lr 5.90e-04 | loss 0.8577 | ce 0.8575 | pde 0.00001 | thermo 0.00273 | quant 0.01488 | osc 0.0002 | val_bpb 1.182 | zeta 0.993 w0 0.675 | coeffs [-0.  0. -0.  0.  0.  0. -0.  0.] | 59,013 tok/s | 21322.4s (eta 30873s)
step 77000/188000 | lr 5.88e-04 | loss 0.7961 | ce 0.7960 | pde 0.00001 | thermo 0.00229 | quant 0.01490 | osc 0.0002 | val_bpb 1.180* | zeta 0.994 w0 0.675 | coeffs [ 0.  0. -0.  0. -0.  0.  0.  0.] | 59,013 tok/s | 21377.8s (eta 30817s)
step 77200/188000 | lr 5.87e-04 | loss 0.8187 | ce 0.8185 | pde 0.00000 | thermo 0.00258 | quant 0.01492 | osc 0.0002 | val_bpb 1.180 | zeta 0.994 w0 0.675 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 59,013 tok/s | 21433.5s (eta 30762s)
step 77400/188000 | lr 5.86e-04 | loss 0.7338 | ce 0.7336 | pde 0.00002 | thermo 0.00222 | quant 0.01491 | osc 0.0002 | val_bpb 1.180 | zeta 0.993 w0 0.676 | coeffs [ 0.  0.  0.  0.  0.  0.  0. -0.] | 59,013 tok/s | 21488.9s (eta 30706s)
step 77600/188000 | lr 5.84e-04 | loss 0.7662 | ce 0.7660 | pde 0.00001 | thermo 0.00210 | quant 0.01487 | osc 0.0001 | val_bpb 1.180 | zeta 0.994 w0 0.676 | coeffs [ 0. -0.  0.  0.  0. -0. -0.  0.] | 59,013 tok/s | 21544.2s (eta 30651s)
step 77800/188000 | lr 5.83e-04 | loss 0.7606 | ce 0.7604 | pde 0.00000 | thermo 0.00262 | quant 0.01492 | osc 0.0001 | val_bpb 1.180* | zeta 0.994 w0 0.676 | coeffs [-0.  0.  0.  0. -0. -0.  0. -0.] | 59,014 tok/s | 21599.6s (eta 30595s)
step 78000/188000 | lr 5.82e-04 | loss 0.8620 | ce 0.8619 | pde 0.00000 | thermo 0.00251 | quant 0.01490 | osc 0.0001 | val_bpb 1.179* | zeta 0.993 w0 0.676 | coeffs [ 0.  0. -0. -0.  0.  0.  0.  0.] | 59,014 tok/s | 21655.2s (eta 30539s)
step 78200/188000 | lr 5.80e-04 | loss 0.7147 | ce 0.7145 | pde 0.00001 | thermo 0.00235 | quant 0.01487 | osc 0.0002 | val_bpb 1.179 | zeta 0.990 w0 0.679 | coeffs [ 0. -0.  0. -0.  0. -0. -0.  0.] | 59,013 tok/s | 21710.9s (eta 30484s)
step 78400/188000 | lr 5.79e-04 | loss 0.8124 | ce 0.8122 | pde 0.00001 | thermo 0.00241 | quant 0.01495 | osc 0.0001 | val_bpb 1.178* | zeta 0.992 w0 0.678 | coeffs [ 0.  0. -0. -0.  0.  0.  0. -0.] | 59,014 tok/s | 21766.3s (eta 30428s)
step 78600/188000 | lr 5.78e-04 | loss 0.7889 | ce 0.7887 | pde 0.00001 | thermo 0.00231 | quant 0.01485 | osc 0.0002 | val_bpb 1.181 | zeta 0.993 w0 0.677 | coeffs [-0.  0.  0.  0.  0. -0.  0. -0.] | 59,013 tok/s | 21821.9s (eta 30373s)
step 78800/188000 | lr 5.76e-04 | loss 0.7943 | ce 0.7942 | pde 0.00001 | thermo 0.00220 | quant 0.01484 | osc 0.0002 | val_bpb 1.178 | zeta 0.994 w0 0.678 | coeffs [ 0.  0. -0.  0.  0.  0.  0. -0.] | 59,014 tok/s | 21877.3s (eta 30317s)
step 79000/188000 | lr 5.75e-04 | loss 0.7703 | ce 0.7702 | pde 0.00000 | thermo 0.00235 | quant 0.01485 | osc 0.0002 | val_bpb 1.178 | zeta 0.993 w0 0.678 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 59,014 tok/s | 21932.6s (eta 30262s)
step 79200/188000 | lr 5.74e-04 | loss 0.8006 | ce 0.8004 | pde 0.00002 | thermo 0.00266 | quant 0.01494 | osc 0.0002 | val_bpb 1.177* | zeta 0.994 w0 0.678 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 59,015 tok/s | 21988.0s (eta 30206s)
step 79400/188000 | lr 5.72e-04 | loss 0.8634 | ce 0.8632 | pde 0.00000 | thermo 0.00246 | quant 0.01486 | osc 0.0001 | val_bpb 1.175* | zeta 0.994 w0 0.678 | coeffs [ 0.  0. -0. -0. -0. -0.  0.  0.] | 59,014 tok/s | 22043.7s (eta 30150s)
step 79600/188000 | lr 5.71e-04 | loss 0.8201 | ce 0.8199 | pde 0.00000 | thermo 0.00215 | quant 0.01481 | osc 0.0002 | val_bpb 1.176 | zeta 0.993 w0 0.679 | coeffs [-0. -0. -0.  0.  0. -0. -0.  0.] | 59,014 tok/s | 22099.3s (eta 30095s)
step 79800/188000 | lr 5.70e-04 | loss 0.8492 | ce 0.8490 | pde 0.00001 | thermo 0.00285 | quant 0.01500 | osc 0.0001 | val_bpb 1.176 | zeta 0.994 w0 0.679 | coeffs [ 0.  0. -0. -0. -0.  0.  0.  0.] | 59,014 tok/s | 22154.7s (eta 30039s)
step 80000/188000 | lr 5.68e-04 | loss 0.8311 | ce 0.8309 | pde 0.00002 | thermo 0.00243 | quant 0.01488 | osc 0.0001 | val_bpb 1.177 | zeta 0.993 w0 0.679 | coeffs [-0.  0. -0.  0.  0. -0.  0.  0.] | 59,015 tok/s | 22210.1s (eta 29984s)
step 80200/188000 | lr 5.67e-04 | loss 0.7926 | ce 0.7924 | pde 0.00000 | thermo 0.00201 | quant 0.01482 | osc 0.0001 | val_bpb 1.177 | zeta 0.993 w0 0.679 | coeffs [-0. -0.  0.  0.  0.  0.  0. -0.] | 59,015 tok/s | 22265.5s (eta 29928s)
step 80400/188000 | lr 5.66e-04 | loss 0.7642 | ce 0.7640 | pde 0.00000 | thermo 0.00242 | quant 0.01487 | osc 0.0001 | val_bpb 1.177 | zeta 0.993 w0 0.679 | coeffs [ 0. -0.  0.  0. -0.  0.  0.  0.] | 59,015 tok/s | 22320.9s (eta 29872s)
step 80600/188000 | lr 5.64e-04 | loss 0.7603 | ce 0.7601 | pde 0.00002 | thermo 0.00264 | quant 0.01489 | osc 0.0001 | val_bpb 1.174* | zeta 0.994 w0 0.679 | coeffs [ 0.  0. -0.  0. -0. -0. -0. -0.] | 59,016 tok/s | 22376.3s (eta 29816s)
step 80800/188000 | lr 5.63e-04 | loss 0.8030 | ce 0.8028 | pde 0.00000 | thermo 0.00209 | quant 0.01488 | osc 0.0001 | val_bpb 1.175 | zeta 0.994 w0 0.679 | coeffs [-0. -0.  0.  0. -0. -0. -0. -0.] | 59,015 tok/s | 22431.9s (eta 29761s)
step 81000/188000 | lr 5.62e-04 | loss 0.8608 | ce 0.8606 | pde 0.00000 | thermo 0.00253 | quant 0.01490 | osc 0.0001 | val_bpb 1.172* | zeta 0.994 w0 0.680 | coeffs [ 0. -0. -0.  0. -0.  0. -0. -0.] | 59,016 tok/s | 22487.3s (eta 29705s)
step 81200/188000 | lr 5.60e-04 | loss 0.7976 | ce 0.7974 | pde 0.00000 | thermo 0.00225 | quant 0.01486 | osc 0.0001 | val_bpb 1.175 | zeta 0.994 w0 0.680 | coeffs [-0.  0. -0.  0.  0. -0. -0. -0.] | 59,015 tok/s | 22542.9s (eta 29650s)
step 81400/188000 | lr 5.59e-04 | loss 0.7727 | ce 0.7725 | pde 0.00000 | thermo 0.00190 | quant 0.01479 | osc 0.0001 | val_bpb 1.175 | zeta 0.994 w0 0.680 | coeffs [-0.  0. -0.  0.  0.  0.  0. -0.] | 59,016 tok/s | 22598.3s (eta 29594s)
step 81600/188000 | lr 5.58e-04 | loss 0.8403 | ce 0.8401 | pde 0.00000 | thermo 0.00225 | quant 0.01482 | osc 0.0001 | val_bpb 1.177 | zeta 0.993 w0 0.681 | coeffs [-0. -0.  0. -0.  0.  0. -0. -0.] | 59,016 tok/s | 22653.7s (eta 29539s)
step 81800/188000 | lr 5.56e-04 | loss 0.8606 | ce 0.8604 | pde 0.00000 | thermo 0.00220 | quant 0.01482 | osc 0.0001 | val_bpb 1.174 | zeta 0.995 w0 0.680 | coeffs [ 0.  0.  0.  0. -0. -0.  0.  0.] | 59,017 tok/s | 22709.0s (eta 29483s)
step 82000/188000 | lr 5.55e-04 | loss 0.7694 | ce 0.7692 | pde 0.00000 | thermo 0.00236 | quant 0.01488 | osc 0.0001 | val_bpb 1.177 | zeta 0.994 w0 0.680 | coeffs [ 0.  0.  0. -0. -0. -0.  0.  0.] | 59,017 tok/s | 22764.4s (eta 29427s)
step 82200/188000 | lr 5.53e-04 | loss 0.7488 | ce 0.7487 | pde 0.00000 | thermo 0.00185 | quant 0.01488 | osc 0.0001 | val_bpb 1.175 | zeta 0.994 w0 0.680 | coeffs [-0.  0. -0. -0.  0. -0. -0. -0.] | 59,017 tok/s | 22819.8s (eta 29371s)
step 82400/188000 | lr 5.52e-04 | loss 0.7546 | ce 0.7545 | pde 0.00000 | thermo 0.00228 | quant 0.01483 | osc 0.0001 | val_bpb 1.174 | zeta 0.993 w0 0.681 | coeffs [ 0. -0. -0.  0. -0. -0.  0.  0.] | 59,018 tok/s | 22875.1s (eta 29316s)
step 82600/188000 | lr 5.51e-04 | loss 0.7753 | ce 0.7751 | pde 0.00002 | thermo 0.00209 | quant 0.01480 | osc 0.0001 | val_bpb 1.173 | zeta 0.994 w0 0.681 | coeffs [-0.  0.  0. -0.  0.  0. -0. -0.] | 59,018 tok/s | 22930.5s (eta 29260s)
step 82800/188000 | lr 5.49e-04 | loss 0.8301 | ce 0.8299 | pde 0.00001 | thermo 0.00233 | quant 0.01484 | osc 0.0001 | val_bpb 1.170* | zeta 0.994 w0 0.681 | coeffs [-0.  0.  0. -0. -0. -0.  0. -0.] | 59,019 tok/s | 22985.9s (eta 29204s)
step 83000/188000 | lr 5.48e-04 | loss 0.8143 | ce 0.8141 | pde 0.00000 | thermo 0.00219 | quant 0.01490 | osc 0.0001 | val_bpb 1.172 | zeta 0.995 w0 0.681 | coeffs [-0. -0. -0.  0. -0. -0.  0.  0.] | 59,018 tok/s | 23041.5s (eta 29149s)
step 83200/188000 | lr 5.47e-04 | loss 0.8552 | ce 0.8550 | pde 0.00001 | thermo 0.00230 | quant 0.01489 | osc 0.0001 | val_bpb 1.174 | zeta 0.994 w0 0.682 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 59,019 tok/s | 23096.9s (eta 29093s)
step 83400/188000 | lr 5.45e-04 | loss 0.8576 | ce 0.8574 | pde 0.00000 | thermo 0.00223 | quant 0.01489 | osc 0.0001 | val_bpb 1.171 | zeta 0.994 w0 0.682 | coeffs [ 0.  0.  0.  0.  0. -0.  0. -0.] | 59,019 tok/s | 23152.2s (eta 29037s)
step 83600/188000 | lr 5.44e-04 | loss 0.8501 | ce 0.8499 | pde 0.00000 | thermo 0.00247 | quant 0.01485 | osc 0.0001 | val_bpb 1.171 | zeta 0.994 w0 0.682 | coeffs [ 0.  0.  0. -0. -0.  0.  0. -0.] | 59,020 tok/s | 23207.6s (eta 28982s)
step 83800/188000 | lr 5.42e-04 | loss 0.7564 | ce 0.7562 | pde 0.00000 | thermo 0.00186 | quant 0.01484 | osc 0.0001 | val_bpb 1.171 | zeta 0.994 w0 0.682 | coeffs [ 0. -0.  0. -0. -0.  0. -0. -0.] | 59,020 tok/s | 23263.0s (eta 28926s)
step 84000/188000 | lr 5.41e-04 | loss 0.7677 | ce 0.7676 | pde 0.00000 | thermo 0.00216 | quant 0.01486 | osc 0.0002 | val_bpb 1.171 | zeta 0.992 w0 0.682 | coeffs [ 0.  0. -0.  0. -0.  0.  0. -0.] | 59,020 tok/s | 23318.3s (eta 28870s)
step 84200/188000 | lr 5.40e-04 | loss 0.8532 | ce 0.8530 | pde 0.00000 | thermo 0.00241 | quant 0.01489 | osc 0.0001 | val_bpb 1.170 | zeta 0.994 w0 0.683 | coeffs [ 0.  0.  0.  0.  0.  0.  0. -0.] | 59,021 tok/s | 23373.7s (eta 28815s)
step 84400/188000 | lr 5.38e-04 | loss 0.7167 | ce 0.7165 | pde 0.00001 | thermo 0.00235 | quant 0.01494 | osc 0.0001 | val_bpb 1.173 | zeta 0.994 w0 0.682 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 59,021 tok/s | 23429.1s (eta 28759s)
step 84600/188000 | lr 5.37e-04 | loss 0.7698 | ce 0.7696 | pde 0.00000 | thermo 0.00203 | quant 0.01487 | osc 0.0001 | val_bpb 1.173 | zeta 0.994 w0 0.682 | coeffs [ 0. -0.  0.  0.  0.  0.  0. -0.] | 59,021 tok/s | 23484.4s (eta 28703s)
step 84800/188000 | lr 5.35e-04 | loss 0.7571 | ce 0.7569 | pde 0.00000 | thermo 0.00219 | quant 0.01487 | osc 0.0001 | val_bpb 1.172 | zeta 0.994 w0 0.683 | coeffs [-0. -0. -0.  0. -0. -0. -0.  0.] | 59,022 tok/s | 23539.8s (eta 28648s)
step 85000/188000 | lr 5.34e-04 | loss 0.7746 | ce 0.7744 | pde 0.00001 | thermo 0.00198 | quant 0.01479 | osc 0.0001 | val_bpb 1.172 | zeta 0.994 w0 0.682 | coeffs [ 0. -0. -0. -0.  0. -0. -0. -0.] | 59,022 tok/s | 23595.2s (eta 28592s)
step 85200/188000 | lr 5.33e-04 | loss 0.7432 | ce 0.7430 | pde 0.00001 | thermo 0.00229 | quant 0.01489 | osc 0.0001 | val_bpb 1.171 | zeta 0.994 w0 0.683 | coeffs [-0. -0.  0. -0. -0.  0.  0.  0.] | 59,023 tok/s | 23650.6s (eta 28536s)
step 85400/188000 | lr 5.31e-04 | loss 0.8478 | ce 0.8477 | pde 0.00000 | thermo 0.00212 | quant 0.01480 | osc 0.0001 | val_bpb 1.170* | zeta 0.995 w0 0.683 | coeffs [ 0. -0. -0.  0. -0. -0.  0. -0.] | 59,023 tok/s | 23705.9s (eta 28480s)
step 85600/188000 | lr 5.30e-04 | loss 0.8216 | ce 0.8215 | pde 0.00000 | thermo 0.00197 | quant 0.01483 | osc 0.0001 | val_bpb 1.171 | zeta 0.993 w0 0.683 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 59,023 tok/s | 23761.6s (eta 28425s)
step 85800/188000 | lr 5.28e-04 | loss 0.8032 | ce 0.8030 | pde 0.00000 | thermo 0.00243 | quant 0.01488 | osc 0.0001 | val_bpb 1.169* | zeta 0.994 w0 0.683 | coeffs [ 0. -0.  0.  0. -0. -0. -0. -0.] | 59,023 tok/s | 23817.0s (eta 28369s)
step 86000/188000 | lr 5.27e-04 | loss 0.8326 | ce 0.8324 | pde 0.00000 | thermo 0.00270 | quant 0.01496 | osc 0.0001 | val_bpb 1.168* | zeta 0.994 w0 0.683 | coeffs [-0. -0. -0.  0. -0.  0.  0. -0.] | 59,023 tok/s | 23872.6s (eta 28314s)
step 86200/188000 | lr 5.26e-04 | loss 0.8295 | ce 0.8293 | pde 0.00000 | thermo 0.00204 | quant 0.01487 | osc 0.0001 | val_bpb 1.166* | zeta 0.994 w0 0.684 | coeffs [ 0. -0. -0.  0.  0.  0. -0.  0.] | 59,022 tok/s | 23928.3s (eta 28259s)
step 86400/188000 | lr 5.24e-04 | loss 0.8751 | ce 0.8749 | pde 0.00000 | thermo 0.00240 | quant 0.01482 | osc 0.0001 | val_bpb 1.169 | zeta 0.994 w0 0.684 | coeffs [-0.  0. -0. -0. -0. -0.  0.  0.] | 59,021 tok/s | 23984.2s (eta 28204s)
step 86600/188000 | lr 5.23e-04 | loss 0.7295 | ce 0.7293 | pde 0.00000 | thermo 0.00231 | quant 0.01490 | osc 0.0001 | val_bpb 1.167 | zeta 0.994 w0 0.684 | coeffs [-0.  0. -0.  0.  0.  0.  0.  0.] | 59,021 tok/s | 24039.9s (eta 28148s)
step 86800/188000 | lr 5.21e-04 | loss 0.8636 | ce 0.8634 | pde 0.00000 | thermo 0.00189 | quant 0.01482 | osc 0.0001 | val_bpb 1.166* | zeta 0.994 w0 0.684 | coeffs [ 0.  0. -0. -0. -0.  0. -0. -0.] | 59,020 tok/s | 24095.8s (eta 28093s)
step 87000/188000 | lr 5.20e-04 | loss 0.7937 | ce 0.7935 | pde 0.00002 | thermo 0.00240 | quant 0.01488 | osc 0.0001 | val_bpb 1.167 | zeta 0.994 w0 0.684 | coeffs [-0. -0.  0.  0.  0.  0.  0.  0.] | 59,019 tok/s | 24151.6s (eta 28038s)
step 87200/188000 | lr 5.19e-04 | loss 0.7332 | ce 0.7330 | pde 0.00000 | thermo 0.00235 | quant 0.01489 | osc 0.0001 | val_bpb 1.168 | zeta 0.995 w0 0.684 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 59,019 tok/s | 24207.2s (eta 27983s)
step 87400/188000 | lr 5.17e-04 | loss 0.7741 | ce 0.7739 | pde 0.00009 | thermo 0.00254 | quant 0.01490 | osc 0.0001 | val_bpb 1.168 | zeta 0.993 w0 0.684 | coeffs [ 0. -0.  0.  0. -0.  0. -0. -0.] | 59,019 tok/s | 24262.8s (eta 27927s)
step 87600/188000 | lr 5.16e-04 | loss 0.7580 | ce 0.7579 | pde 0.00000 | thermo 0.00194 | quant 0.01487 | osc 0.0001 | val_bpb 1.166 | zeta 0.994 w0 0.684 | coeffs [ 0. -0. -0.  0. -0.  0.  0. -0.] | 59,019 tok/s | 24318.2s (eta 27871s)
step 87800/188000 | lr 5.14e-04 | loss 0.8374 | ce 0.8372 | pde 0.00000 | thermo 0.00229 | quant 0.01486 | osc 0.0001 | val_bpb 1.167 | zeta 0.994 w0 0.684 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 59,020 tok/s | 24373.5s (eta 27816s)
step 88000/188000 | lr 5.13e-04 | loss 0.8517 | ce 0.8515 | pde 0.00000 | thermo 0.00257 | quant 0.01494 | osc 0.0001 | val_bpb 1.166* | zeta 0.994 w0 0.684 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 59,020 tok/s | 24428.9s (eta 27760s)
step 88200/188000 | lr 5.11e-04 | loss 0.8641 | ce 0.8639 | pde 0.00000 | thermo 0.00238 | quant 0.01490 | osc 0.0001 | val_bpb 1.166* | zeta 0.995 w0 0.684 | coeffs [-0. -0.  0.  0.  0.  0.  0.  0.] | 59,019 tok/s | 24484.6s (eta 27705s)
step 88400/188000 | lr 5.10e-04 | loss 0.8240 | ce 0.8238 | pde 0.00000 | thermo 0.00222 | quant 0.01487 | osc 0.0001 | val_bpb 1.166 | zeta 0.995 w0 0.684 | coeffs [-0. -0.  0.  0.  0. -0.  0. -0.] | 59,019 tok/s | 24540.3s (eta 27649s)
step 88600/188000 | lr 5.09e-04 | loss 0.8555 | ce 0.8553 | pde 0.00000 | thermo 0.00197 | quant 0.01479 | osc 0.0001 | val_bpb 1.168 | zeta 0.995 w0 0.684 | coeffs [-0. -0. -0. -0.  0.  0. -0. -0.] | 59,019 tok/s | 24595.7s (eta 27594s)
step 88800/188000 | lr 5.07e-04 | loss 0.8490 | ce 0.8489 | pde 0.00000 | thermo 0.00218 | quant 0.01480 | osc 0.0001 | val_bpb 1.164* | zeta 0.995 w0 0.685 | coeffs [-0.  0.  0. -0. -0.  0. -0. -0.] | 59,020 tok/s | 24651.0s (eta 27538s)
step 89000/188000 | lr 5.06e-04 | loss 0.7688 | ce 0.7686 | pde 0.00000 | thermo 0.00211 | quant 0.01486 | osc 0.0001 | val_bpb 1.168 | zeta 0.995 w0 0.685 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 59,019 tok/s | 24706.7s (eta 27483s)
step 89200/188000 | lr 5.04e-04 | loss 0.7571 | ce 0.7569 | pde 0.00000 | thermo 0.00228 | quant 0.01490 | osc 0.0001 | val_bpb 1.164* | zeta 0.995 w0 0.685 | coeffs [-0.  0.  0. -0.  0.  0.  0. -0.] | 59,020 tok/s | 24762.1s (eta 27427s)
step 89400/188000 | lr 5.03e-04 | loss 0.8234 | ce 0.8232 | pde 0.00000 | thermo 0.00216 | quant 0.01483 | osc 0.0001 | val_bpb 1.164* | zeta 0.994 w0 0.686 | coeffs [-0.  0.  0. -0.  0.  0. -0. -0.] | 59,019 tok/s | 24817.9s (eta 27372s)
step 89600/188000 | lr 5.01e-04 | loss 0.8109 | ce 0.8107 | pde 0.00000 | thermo 0.00232 | quant 0.01483 | osc 0.0001 | val_bpb 1.165 | zeta 0.994 w0 0.686 | coeffs [ 0.  0. -0.  0.  0.  0.  0. -0.] | 59,019 tok/s | 24873.6s (eta 27317s)
step 89800/188000 | lr 5.00e-04 | loss 0.9174 | ce 0.9172 | pde 0.00000 | thermo 0.00247 | quant 0.01495 | osc 0.0001 | val_bpb 1.162* | zeta 0.994 w0 0.686 | coeffs [ 0.  0.  0. -0.  0. -0.  0.  0.] | 59,019 tok/s | 24929.0s (eta 27261s)
step 90000/188000 | lr 4.98e-04 | loss 0.8893 | ce 0.8891 | pde 0.00000 | thermo 0.00227 | quant 0.01495 | osc 0.0001 | val_bpb 1.160* | zeta 0.994 w0 0.686 | coeffs [ 0.  0. -0. -0. -0.  0.  0. -0.] | 59,018 tok/s | 24984.7s (eta 27206s)
step 90200/188000 | lr 4.97e-04 | loss 0.8145 | ce 0.8143 | pde 0.00000 | thermo 0.00203 | quant 0.01484 | osc 0.0001 | val_bpb 1.162 | zeta 0.994 w0 0.686 | coeffs [ 0.  0.  0.  0. -0.  0.  0. -0.] | 59,018 tok/s | 25040.4s (eta 27150s)
step 90400/188000 | lr 4.96e-04 | loss 0.8139 | ce 0.8137 | pde 0.00000 | thermo 0.00215 | quant 0.01487 | osc 0.0001 | val_bpb 1.165 | zeta 0.994 w0 0.686 | coeffs [ 0. -0.  0. -0.  0.  0. -0.  0.] | 59,018 tok/s | 25095.9s (eta 27095s)
step 90600/188000 | lr 4.94e-04 | loss 0.7970 | ce 0.7969 | pde 0.00000 | thermo 0.00227 | quant 0.01487 | osc 0.0001 | val_bpb 1.163 | zeta 0.994 w0 0.686 | coeffs [ 0.  0.  0. -0.  0. -0. -0.  0.] | 59,019 tok/s | 25151.2s (eta 27039s)
step 90800/188000 | lr 4.93e-04 | loss 0.8832 | ce 0.8830 | pde 0.00001 | thermo 0.00208 | quant 0.01484 | osc 0.0001 | val_bpb 1.164 | zeta 0.993 w0 0.687 | coeffs [ 0.  0. -0.  0.  0. -0.  0.  0.] | 59,019 tok/s | 25206.6s (eta 26983s)
step 91000/188000 | lr 4.91e-04 | loss 0.7965 | ce 0.7963 | pde 0.00001 | thermo 0.00215 | quant 0.01485 | osc 0.0001 | val_bpb 1.160* | zeta 0.994 w0 0.687 | coeffs [ 0.  0.  0.  0. -0.  0. -0.  0.] | 59,019 tok/s | 25261.9s (eta 26928s)
step 91200/188000 | lr 4.90e-04 | loss 0.8493 | ce 0.8491 | pde 0.00000 | thermo 0.00279 | quant 0.01489 | osc 0.0001 | val_bpb 1.162 | zeta 0.995 w0 0.687 | coeffs [-0. -0.  0.  0. -0. -0.  0.  0.] | 59,019 tok/s | 25317.6s (eta 26872s)
step 91400/188000 | lr 4.88e-04 | loss 0.7503 | ce 0.7501 | pde 0.00000 | thermo 0.00293 | quant 0.01490 | osc 0.0001 | val_bpb 1.162 | zeta 0.994 w0 0.687 | coeffs [-0.  0.  0. -0. -0. -0. -0.  0.] | 59,019 tok/s | 25373.0s (eta 26817s)
step 91600/188000 | lr 4.87e-04 | loss 0.7975 | ce 0.7974 | pde 0.00000 | thermo 0.00215 | quant 0.01478 | osc 0.0001 | val_bpb 1.161 | zeta 0.995 w0 0.687 | coeffs [ 0. -0.  0. -0. -0. -0.  0.  0.] | 59,020 tok/s | 25428.4s (eta 26761s)
step 91800/188000 | lr 4.85e-04 | loss 0.8470 | ce 0.8469 | pde 0.00000 | thermo 0.00224 | quant 0.01485 | osc 0.0002 | val_bpb 1.162 | zeta 0.995 w0 0.687 | coeffs [ 0. -0. -0.  0.  0.  0.  0. -0.] | 59,020 tok/s | 25483.8s (eta 26705s)
step 92000/188000 | lr 4.84e-04 | loss 0.8298 | ce 0.8297 | pde 0.00000 | thermo 0.00214 | quant 0.01482 | osc 0.0001 | val_bpb 1.163 | zeta 0.994 w0 0.688 | coeffs [-0.  0. -0. -0. -0.  0.  0. -0.] | 59,020 tok/s | 25539.2s (eta 26650s)
step 92200/188000 | lr 4.83e-04 | loss 0.7741 | ce 0.7739 | pde 0.00001 | thermo 0.00225 | quant 0.01489 | osc 0.0001 | val_bpb 1.160* | zeta 0.994 w0 0.689 | coeffs [-0. -0.  0. -0.  0. -0.  0.  0.] | 59,020 tok/s | 25594.6s (eta 26594s)
step 92400/188000 | lr 4.81e-04 | loss 0.7832 | ce 0.7830 | pde 0.00001 | thermo 0.00202 | quant 0.01481 | osc 0.0001 | val_bpb 1.163 | zeta 0.995 w0 0.688 | coeffs [-0. -0.  0. -0.  0.  0. -0.  0.] | 59,020 tok/s | 25650.3s (eta 26539s)
step 92600/188000 | lr 4.80e-04 | loss 0.7996 | ce 0.7994 | pde 0.00003 | thermo 0.00208 | quant 0.01484 | osc 0.0001 | val_bpb 1.160 | zeta 0.994 w0 0.688 | coeffs [-0.  0. -0.  0. -0.  0.  0.  0.] | 59,020 tok/s | 25705.7s (eta 26483s)
step 92800/188000 | lr 4.78e-04 | loss 0.8766 | ce 0.8764 | pde 0.00000 | thermo 0.00266 | quant 0.01486 | osc 0.0001 | val_bpb 1.161 | zeta 0.994 w0 0.689 | coeffs [-0.  0. -0.  0. -0. -0. -0.  0.] | 59,021 tok/s | 25761.1s (eta 26427s)
step 93000/188000 | lr 4.77e-04 | loss 0.8171 | ce 0.8170 | pde 0.00007 | thermo 0.00218 | quant 0.01484 | osc 0.0001 | val_bpb 1.160 | zeta 0.994 w0 0.689 | coeffs [-0.  0. -0. -0.  0.  0. -0.  0.] | 59,021 tok/s | 25816.5s (eta 26372s)
step 93200/188000 | lr 4.75e-04 | loss 0.8222 | ce 0.8221 | pde 0.00000 | thermo 0.00236 | quant 0.01481 | osc 0.0001 | val_bpb 1.159* | zeta 0.994 w0 0.689 | coeffs [ 0.  0.  0. -0. -0.  0. -0.  0.] | 59,021 tok/s | 25871.9s (eta 26316s)
step 93400/188000 | lr 4.74e-04 | loss 0.7397 | ce 0.7396 | pde 0.00000 | thermo 0.00229 | quant 0.01485 | osc 0.0001 | val_bpb 1.160 | zeta 0.995 w0 0.688 | coeffs [ 0.  0.  0.  0. -0. -0.  0.  0.] | 59,021 tok/s | 25927.7s (eta 26261s)
step 93600/188000 | lr 4.72e-04 | loss 0.8378 | ce 0.8376 | pde 0.00000 | thermo 0.00222 | quant 0.01482 | osc 0.0001 | val_bpb 1.160 | zeta 0.995 w0 0.688 | coeffs [-0. -0. -0. -0.  0.  0.  0.  0.] | 59,021 tok/s | 25983.0s (eta 26205s)
step 93800/188000 | lr 4.71e-04 | loss 0.7904 | ce 0.7902 | pde 0.00000 | thermo 0.00198 | quant 0.01482 | osc 0.0001 | val_bpb 1.161 | zeta 0.994 w0 0.689 | coeffs [-0.  0. -0.  0. -0.  0. -0.  0.] | 59,021 tok/s | 26038.5s (eta 26150s)
step 94000/188000 | lr 4.69e-04 | loss 0.8583 | ce 0.8581 | pde 0.00001 | thermo 0.00218 | quant 0.01484 | osc 0.0001 | val_bpb 1.161 | zeta 0.994 w0 0.689 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 59,021 tok/s | 26093.9s (eta 26094s)
step 94200/188000 | lr 4.68e-04 | loss 0.7148 | ce 0.7146 | pde 0.00000 | thermo 0.00254 | quant 0.01485 | osc 0.0001 | val_bpb 1.156* | zeta 0.995 w0 0.689 | coeffs [ 0.  0. -0. -0. -0. -0.  0.  0.] | 59,021 tok/s | 26149.4s (eta 26038s)
step 94400/188000 | lr 4.67e-04 | loss 0.7837 | ce 0.7835 | pde 0.00000 | thermo 0.00214 | quant 0.01483 | osc 0.0001 | val_bpb 1.158 | zeta 0.995 w0 0.689 | coeffs [-0. -0. -0. -0.  0. -0.  0.  0.] | 59,021 tok/s | 26205.2s (eta 25983s)
step 94600/188000 | lr 4.65e-04 | loss 0.8044 | ce 0.8043 | pde 0.00000 | thermo 0.00205 | quant 0.01481 | osc 0.0001 | val_bpb 1.159 | zeta 0.993 w0 0.690 | coeffs [-0.  0.  0.  0. -0. -0. -0. -0.] | 59,021 tok/s | 26260.5s (eta 25927s)
step 94800/188000 | lr 4.64e-04 | loss 0.7946 | ce 0.7945 | pde 0.00001 | thermo 0.00207 | quant 0.01484 | osc 0.0001 | val_bpb 1.157 | zeta 0.995 w0 0.690 | coeffs [-0.  0. -0. -0. -0.  0. -0. -0.] | 59,021 tok/s | 26316.0s (eta 25872s)
step 95000/188000 | lr 4.62e-04 | loss 0.7944 | ce 0.7943 | pde 0.00000 | thermo 0.00230 | quant 0.01482 | osc 0.0001 | val_bpb 1.157 | zeta 0.995 w0 0.689 | coeffs [-0.  0.  0.  0. -0. -0. -0.  0.] | 59,022 tok/s | 26371.3s (eta 25816s)
step 95200/188000 | lr 4.61e-04 | loss 0.8198 | ce 0.8197 | pde 0.00000 | thermo 0.00209 | quant 0.01488 | osc 0.0001 | val_bpb 1.157 | zeta 0.995 w0 0.689 | coeffs [-0. -0. -0.  0.  0.  0. -0. -0.] | 59,022 tok/s | 26426.5s (eta 25760s)
step 95400/188000 | lr 4.59e-04 | loss 0.7632 | ce 0.7631 | pde 0.00000 | thermo 0.00206 | quant 0.01484 | osc 0.0001 | val_bpb 1.154* | zeta 0.994 w0 0.690 | coeffs [ 0.  0. -0. -0.  0. -0. -0. -0.] | 59,023 tok/s | 26481.9s (eta 25705s)
step 95600/188000 | lr 4.58e-04 | loss 0.7963 | ce 0.7961 | pde 0.00005 | thermo 0.00231 | quant 0.01485 | osc 0.0001 | val_bpb 1.156 | zeta 0.995 w0 0.689 | coeffs [-0. -0. -0.  0. -0.  0.  0. -0.] | 59,023 tok/s | 26537.5s (eta 25649s)
step 95800/188000 | lr 4.56e-04 | loss 0.7067 | ce 0.7065 | pde 0.00000 | thermo 0.00205 | quant 0.01486 | osc 0.0001 | val_bpb 1.158 | zeta 0.994 w0 0.690 | coeffs [-0. -0.  0. -0. -0.  0. -0.  0.] | 59,023 tok/s | 26592.8s (eta 25593s)
step 96000/188000 | lr 4.55e-04 | loss 0.7340 | ce 0.7338 | pde 0.00000 | thermo 0.00217 | quant 0.01491 | osc 0.0001 | val_bpb 1.157 | zeta 0.994 w0 0.690 | coeffs [ 0.  0. -0. -0. -0.  0. -0.  0.] | 59,024 tok/s | 26648.1s (eta 25538s)
step 96200/188000 | lr 4.53e-04 | loss 0.7661 | ce 0.7659 | pde 0.00000 | thermo 0.00221 | quant 0.01489 | osc 0.0001 | val_bpb 1.156 | zeta 0.995 w0 0.690 | coeffs [-0. -0.  0. -0.  0. -0. -0. -0.] | 59,024 tok/s | 26703.4s (eta 25482s)
step 96400/188000 | lr 4.52e-04 | loss 0.7524 | ce 0.7523 | pde 0.00002 | thermo 0.00215 | quant 0.01483 | osc 0.0001 | val_bpb 1.156 | zeta 0.994 w0 0.690 | coeffs [ 0.  0. -0. -0. -0.  0. -0.  0.] | 59,025 tok/s | 26758.7s (eta 25426s)
step 96600/188000 | lr 4.50e-04 | loss 0.8022 | ce 0.8020 | pde 0.00000 | thermo 0.00212 | quant 0.01484 | osc 0.0001 | val_bpb 1.155 | zeta 0.995 w0 0.690 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 59,025 tok/s | 26814.0s (eta 25371s)
step 96800/188000 | lr 4.49e-04 | loss 0.7483 | ce 0.7481 | pde 0.00001 | thermo 0.00194 | quant 0.01484 | osc 0.0001 | val_bpb 1.156 | zeta 0.994 w0 0.691 | coeffs [ 0. -0.  0. -0.  0.  0.  0. -0.] | 59,025 tok/s | 26869.3s (eta 25315s)
step 97000/188000 | lr 4.47e-04 | loss 0.8915 | ce 0.8913 | pde 0.00001 | thermo 0.00253 | quant 0.01492 | osc 0.0001 | val_bpb 1.155 | zeta 0.994 w0 0.690 | coeffs [-0.  0.  0.  0. -0. -0. -0. -0.] | 59,026 tok/s | 26924.6s (eta 25259s)
step 97200/188000 | lr 4.46e-04 | loss 0.7604 | ce 0.7602 | pde 0.00000 | thermo 0.00215 | quant 0.01483 | osc 0.0001 | val_bpb 1.152* | zeta 0.993 w0 0.691 | coeffs [-0. -0. -0.  0. -0.  0. -0.  0.] | 59,026 tok/s | 26979.9s (eta 25203s)
step 97400/188000 | lr 4.44e-04 | loss 0.8042 | ce 0.8040 | pde 0.00000 | thermo 0.00217 | quant 0.01485 | osc 0.0001 | val_bpb 1.155 | zeta 0.995 w0 0.690 | coeffs [-0. -0. -0. -0.  0.  0.  0.  0.] | 59,026 tok/s | 27035.5s (eta 25148s)
step 97600/188000 | lr 4.43e-04 | loss 0.7626 | ce 0.7625 | pde 0.00000 | thermo 0.00225 | quant 0.01487 | osc 0.0001 | val_bpb 1.153 | zeta 0.995 w0 0.690 | coeffs [-0. -0.  0. -0.  0.  0. -0. -0.] | 59,027 tok/s | 27090.8s (eta 25092s)
step 97800/188000 | lr 4.42e-04 | loss 0.7945 | ce 0.7944 | pde 0.00000 | thermo 0.00224 | quant 0.01482 | osc 0.0001 | val_bpb 1.153 | zeta 0.995 w0 0.690 | coeffs [-0.  0. -0. -0.  0.  0.  0. -0.] | 59,027 tok/s | 27146.1s (eta 25037s)
step 98000/188000 | lr 4.40e-04 | loss 0.8055 | ce 0.8053 | pde 0.00000 | thermo 0.00225 | quant 0.01485 | osc 0.0001 | val_bpb 1.151* | zeta 0.995 w0 0.691 | coeffs [ 0.  0. -0.  0.  0. -0.  0.  0.] | 59,028 tok/s | 27201.3s (eta 24981s)
step 98200/188000 | lr 4.39e-04 | loss 0.8276 | ce 0.8275 | pde 0.00000 | thermo 0.00219 | quant 0.01480 | osc 0.0001 | val_bpb 1.154 | zeta 0.995 w0 0.691 | coeffs [ 0. -0.  0.  0. -0.  0.  0. -0.] | 59,027 tok/s | 27256.9s (eta 24925s)
step 98400/188000 | lr 4.37e-04 | loss 0.7613 | ce 0.7612 | pde 0.00000 | thermo 0.00196 | quant 0.01477 | osc 0.0001 | val_bpb 1.154 | zeta 0.995 w0 0.691 | coeffs [-0. -0.  0. -0. -0.  0.  0.  0.] | 59,028 tok/s | 27312.3s (eta 24870s)
step 98600/188000 | lr 4.36e-04 | loss 0.7609 | ce 0.7607 | pde 0.00000 | thermo 0.00218 | quant 0.01486 | osc 0.0001 | val_bpb 1.152 | zeta 0.995 w0 0.691 | coeffs [-0.  0.  0.  0. -0.  0.  0.  0.] | 59,028 tok/s | 27367.6s (eta 24814s)
step 98800/188000 | lr 4.34e-04 | loss 0.7694 | ce 0.7693 | pde 0.00001 | thermo 0.00223 | quant 0.01482 | osc 0.0001 | val_bpb 1.153 | zeta 0.994 w0 0.692 | coeffs [-0.  0. -0. -0. -0. -0. -0.  0.] | 59,029 tok/s | 27422.9s (eta 24758s)
step 99000/188000 | lr 4.33e-04 | loss 0.7128 | ce 0.7126 | pde 0.00001 | thermo 0.00222 | quant 0.01482 | osc 0.0001 | val_bpb 1.155 | zeta 0.995 w0 0.691 | coeffs [ 0.  0. -0.  0.  0.  0. -0. -0.] | 59,029 tok/s | 27478.2s (eta 24703s)
step 99200/188000 | lr 4.31e-04 | loss 0.9199 | ce 0.9198 | pde 0.00000 | thermo 0.00208 | quant 0.01485 | osc 0.0001 | val_bpb 1.154 | zeta 0.995 w0 0.692 | coeffs [-0. -0. -0.  0. -0. -0.  0. -0.] | 59,030 tok/s | 27533.4s (eta 24647s)
step 99400/188000 | lr 4.30e-04 | loss 0.8167 | ce 0.8166 | pde 0.00000 | thermo 0.00218 | quant 0.01485 | osc 0.0001 | val_bpb 1.152 | zeta 0.995 w0 0.692 | coeffs [ 0.  0. -0.  0. -0.  0.  0.  0.] | 59,030 tok/s | 27588.8s (eta 24591s)
step 99600/188000 | lr 4.28e-04 | loss 0.7370 | ce 0.7368 | pde 0.00000 | thermo 0.00229 | quant 0.01490 | osc 0.0001 | val_bpb 1.153 | zeta 0.994 w0 0.692 | coeffs [-0. -0.  0.  0. -0.  0. -0. -0.] | 59,031 tok/s | 27644.1s (eta 24535s)
step 99800/188000 | lr 4.27e-04 | loss 0.7647 | ce 0.7645 | pde 0.00000 | thermo 0.00225 | quant 0.01485 | osc 0.0001 | val_bpb 1.152 | zeta 0.995 w0 0.692 | coeffs [-0.  0. -0. -0. -0. -0.  0. -0.] | 59,031 tok/s | 27699.4s (eta 24480s)
step 100000/188000 | lr 4.25e-04 | loss 0.7736 | ce 0.7734 | pde 0.00000 | thermo 0.00197 | quant 0.01482 | osc 0.0001 | val_bpb 1.150* | zeta 0.995 w0 0.692 | coeffs [-0. -0. -0. -0. -0. -0. -0. -0.] | 59,032 tok/s | 27754.6s (eta 24424s)
step 100200/188000 | lr 4.24e-04 | loss 0.7605 | ce 0.7603 | pde 0.00004 | thermo 0.00217 | quant 0.01488 | osc 0.0001 | val_bpb 1.152 | zeta 0.995 w0 0.692 | coeffs [-0. -0.  0. -0. -0.  0.  0.  0.] | 59,031 tok/s | 27810.3s (eta 24369s)
step 100400/188000 | lr 4.22e-04 | loss 0.7471 | ce 0.7470 | pde 0.00000 | thermo 0.00210 | quant 0.01486 | osc 0.0001 | val_bpb 1.150 | zeta 0.994 w0 0.693 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 59,032 tok/s | 27865.6s (eta 24313s)
step 100600/188000 | lr 4.21e-04 | loss 0.7840 | ce 0.7838 | pde 0.00000 | thermo 0.00224 | quant 0.01487 | osc 0.0001 | val_bpb 1.149* | zeta 0.995 w0 0.692 | coeffs [-0. -0.  0.  0.  0. -0. -0. -0.] | 59,032 tok/s | 27920.9s (eta 24257s)
step 100800/188000 | lr 4.19e-04 | loss 0.7560 | ce 0.7558 | pde 0.00001 | thermo 0.00257 | quant 0.01486 | osc 0.0001 | val_bpb 1.150 | zeta 0.995 w0 0.693 | coeffs [-0. -0. -0.  0. -0.  0. -0. -0.] | 59,032 tok/s | 27976.5s (eta 24202s)
step 101000/188000 | lr 4.18e-04 | loss 0.7965 | ce 0.7963 | pde 0.00000 | thermo 0.00199 | quant 0.01493 | osc 0.0001 | val_bpb 1.149* | zeta 0.995 w0 0.692 | coeffs [ 0. -0.  0.  0.  0. -0.  0.  0.] | 59,032 tok/s | 28031.8s (eta 24146s)
step 101200/188000 | lr 4.16e-04 | loss 0.6920 | ce 0.6918 | pde 0.00001 | thermo 0.00221 | quant 0.01485 | osc 0.0001 | val_bpb 1.150 | zeta 0.995 w0 0.693 | coeffs [ 0.  0.  0. -0.  0.  0. -0.  0.] | 59,032 tok/s | 28087.4s (eta 24091s)
step 101400/188000 | lr 4.15e-04 | loss 0.7360 | ce 0.7359 | pde 0.00001 | thermo 0.00199 | quant 0.01482 | osc 0.0001 | val_bpb 1.148* | zeta 0.995 w0 0.693 | coeffs [-0.  0.  0. -0.  0. -0. -0.  0.] | 59,033 tok/s | 28142.7s (eta 24035s)
step 101600/188000 | lr 4.13e-04 | loss 0.8665 | ce 0.8663 | pde 0.00000 | thermo 0.00218 | quant 0.01483 | osc 0.0001 | val_bpb 1.147* | zeta 0.995 w0 0.693 | coeffs [-0. -0.  0.  0. -0.  0. -0. -0.] | 59,032 tok/s | 28198.3s (eta 23980s)
step 101800/188000 | lr 4.12e-04 | loss 0.7495 | ce 0.7494 | pde 0.00000 | thermo 0.00218 | quant 0.01485 | osc 0.0001 | val_bpb 1.150 | zeta 0.995 w0 0.693 | coeffs [-0.  0.  0. -0.  0.  0.  0. -0.] | 59,032 tok/s | 28253.9s (eta 23924s)
step 102000/188000 | lr 4.10e-04 | loss 0.7295 | ce 0.7293 | pde 0.00000 | thermo 0.00208 | quant 0.01476 | osc 0.0001 | val_bpb 1.148 | zeta 0.995 w0 0.693 | coeffs [-0.  0.  0. -0.  0.  0. -0. -0.] | 59,033 tok/s | 28309.2s (eta 23869s)
step 102200/188000 | lr 4.09e-04 | loss 0.7616 | ce 0.7614 | pde 0.00000 | thermo 0.00237 | quant 0.01487 | osc 0.0001 | val_bpb 1.148 | zeta 0.995 w0 0.693 | coeffs [-0.  0.  0.  0. -0.  0. -0. -0.] | 59,033 tok/s | 28364.5s (eta 23813s)
step 102400/188000 | lr 4.07e-04 | loss 0.8293 | ce 0.8291 | pde 0.00000 | thermo 0.00218 | quant 0.01487 | osc 0.0001 | val_bpb 1.146* | zeta 0.995 w0 0.693 | coeffs [-0. -0.  0.  0. -0.  0. -0. -0.] | 59,034 tok/s | 28419.8s (eta 23757s)
step 102600/188000 | lr 4.06e-04 | loss 0.8168 | ce 0.8166 | pde 0.00002 | thermo 0.00226 | quant 0.01485 | osc 0.0001 | val_bpb 1.148 | zeta 0.995 w0 0.694 | coeffs [ 0. -0.  0. -0. -0.  0.  0.  0.] | 59,033 tok/s | 28475.3s (eta 23702s)
step 102800/188000 | lr 4.04e-04 | loss 0.8247 | ce 0.8246 | pde 0.00000 | thermo 0.00206 | quant 0.01483 | osc 0.0001 | val_bpb 1.148 | zeta 0.994 w0 0.694 | coeffs [-0. -0.  0. -0.  0. -0. -0. -0.] | 59,034 tok/s | 28530.6s (eta 23646s)
step 103000/188000 | lr 4.03e-04 | loss 0.8393 | ce 0.8391 | pde 0.00000 | thermo 0.00211 | quant 0.01487 | osc 0.0001 | val_bpb 1.148 | zeta 0.994 w0 0.694 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 59,034 tok/s | 28585.9s (eta 23590s)
step 103200/188000 | lr 4.01e-04 | loss 0.8100 | ce 0.8098 | pde 0.00000 | thermo 0.00237 | quant 0.01482 | osc 0.0001 | val_bpb 1.146* | zeta 0.994 w0 0.694 | coeffs [-0.  0. -0. -0. -0. -0.  0. -0.] | 59,035 tok/s | 28641.2s (eta 23535s)
step 103400/188000 | lr 4.00e-04 | loss 0.7099 | ce 0.7097 | pde 0.00000 | thermo 0.00238 | quant 0.01485 | osc 0.0001 | val_bpb 1.145* | zeta 0.995 w0 0.694 | coeffs [-0. -0.  0.  0.  0. -0. -0. -0.] | 59,035 tok/s | 28696.8s (eta 23479s)
step 103600/188000 | lr 3.99e-04 | loss 0.6998 | ce 0.6997 | pde 0.00001 | thermo 0.00190 | quant 0.01487 | osc 0.0001 | val_bpb 1.146 | zeta 0.995 w0 0.694 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,034 tok/s | 28752.4s (eta 23424s)
step 103800/188000 | lr 3.97e-04 | loss 0.8266 | ce 0.8265 | pde 0.00000 | thermo 0.00198 | quant 0.01484 | osc 0.0001 | val_bpb 1.145 | zeta 0.994 w0 0.694 | coeffs [ 0. -0. -0. -0. -0. -0.  0. -0.] | 59,035 tok/s | 28807.7s (eta 23368s)
step 104000/188000 | lr 3.96e-04 | loss 0.8605 | ce 0.8604 | pde 0.00000 | thermo 0.00218 | quant 0.01486 | osc 0.0001 | val_bpb 1.145 | zeta 0.995 w0 0.694 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 59,035 tok/s | 28863.0s (eta 23312s)
step 104200/188000 | lr 3.94e-04 | loss 0.8007 | ce 0.8005 | pde 0.00000 | thermo 0.00208 | quant 0.01481 | osc 0.0001 | val_bpb 1.148 | zeta 0.995 w0 0.694 | coeffs [-0. -0.  0. -0.  0. -0. -0.  0.] | 59,036 tok/s | 28918.3s (eta 23257s)
step 104400/188000 | lr 3.93e-04 | loss 0.7145 | ce 0.7143 | pde 0.00000 | thermo 0.00224 | quant 0.01490 | osc 0.0001 | val_bpb 1.145* | zeta 0.995 w0 0.694 | coeffs [ 0. -0. -0. -0. -0. -0. -0.  0.] | 59,036 tok/s | 28973.5s (eta 23201s)
step 104600/188000 | lr 3.91e-04 | loss 0.7736 | ce 0.7734 | pde 0.00000 | thermo 0.00222 | quant 0.01483 | osc 0.0001 | val_bpb 1.142* | zeta 0.995 w0 0.695 | coeffs [-0.  0. -0. -0.  0.  0. -0.  0.] | 59,036 tok/s | 29029.1s (eta 23146s)
step 104800/188000 | lr 3.90e-04 | loss 0.8075 | ce 0.8074 | pde 0.00000 | thermo 0.00209 | quant 0.01482 | osc 0.0001 | val_bpb 1.146 | zeta 0.995 w0 0.695 | coeffs [-0.  0. -0. -0.  0. -0. -0.  0.] | 59,036 tok/s | 29084.7s (eta 23090s)
step 105000/188000 | lr 3.88e-04 | loss 0.8110 | ce 0.8108 | pde 0.00000 | thermo 0.00230 | quant 0.01489 | osc 0.0001 | val_bpb 1.144 | zeta 0.995 w0 0.695 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 59,036 tok/s | 29140.0s (eta 23034s)
step 105200/188000 | lr 3.87e-04 | loss 0.7661 | ce 0.7659 | pde 0.00003 | thermo 0.00226 | quant 0.01485 | osc 0.0001 | val_bpb 1.143 | zeta 0.995 w0 0.694 | coeffs [-0.  0.  0. -0. -0. -0. -0.  0.] | 59,037 tok/s | 29195.3s (eta 22979s)
step 105400/188000 | lr 3.85e-04 | loss 0.7947 | ce 0.7945 | pde 0.00000 | thermo 0.00206 | quant 0.01487 | osc 0.0001 | val_bpb 1.143 | zeta 0.995 w0 0.695 | coeffs [-0. -0.  0. -0. -0.  0. -0. -0.] | 59,037 tok/s | 29250.6s (eta 22923s)
step 105600/188000 | lr 3.84e-04 | loss 0.7752 | ce 0.7750 | pde 0.00000 | thermo 0.00234 | quant 0.01481 | osc 0.0001 | val_bpb 1.144 | zeta 0.994 w0 0.695 | coeffs [ 0.  0.  0.  0.  0.  0. -0.  0.] | 59,038 tok/s | 29305.9s (eta 22867s)
step 105800/188000 | lr 3.82e-04 | loss 0.8378 | ce 0.8377 | pde 0.00003 | thermo 0.00208 | quant 0.01487 | osc 0.0001 | val_bpb 1.141* | zeta 0.994 w0 0.696 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 59,038 tok/s | 29361.1s (eta 22812s)
step 106000/188000 | lr 3.81e-04 | loss 0.7106 | ce 0.7104 | pde 0.00000 | thermo 0.00183 | quant 0.01482 | osc 0.0001 | val_bpb 1.144 | zeta 0.995 w0 0.695 | coeffs [-0. -0. -0.  0. -0. -0.  0. -0.] | 59,038 tok/s | 29416.7s (eta 22756s)
step 106200/188000 | lr 3.79e-04 | loss 0.8846 | ce 0.8844 | pde 0.00001 | thermo 0.00241 | quant 0.01488 | osc 0.0001 | val_bpb 1.143 | zeta 0.994 w0 0.696 | coeffs [ 0.  0.  0.  0. -0.  0. -0. -0.] | 59,038 tok/s | 29472.0s (eta 22701s)
step 106400/188000 | lr 3.78e-04 | loss 0.8333 | ce 0.8331 | pde 0.00000 | thermo 0.00201 | quant 0.01486 | osc 0.0001 | val_bpb 1.143 | zeta 0.995 w0 0.695 | coeffs [ 0. -0. -0.  0. -0. -0. -0. -0.] | 59,039 tok/s | 29527.3s (eta 22645s)
step 106600/188000 | lr 3.76e-04 | loss 0.7209 | ce 0.7208 | pde 0.00000 | thermo 0.00218 | quant 0.01486 | osc 0.0001 | val_bpb 1.141* | zeta 0.994 w0 0.696 | coeffs [-0.  0.  0. -0.  0.  0. -0. -0.] | 59,039 tok/s | 29582.6s (eta 22589s)
step 106800/188000 | lr 3.75e-04 | loss 0.7739 | ce 0.7737 | pde 0.00000 | thermo 0.00197 | quant 0.01484 | osc 0.0001 | val_bpb 1.142 | zeta 0.995 w0 0.696 | coeffs [ 0.  0. -0. -0.  0.  0. -0.  0.] | 59,039 tok/s | 29638.2s (eta 22534s)
step 107000/188000 | lr 3.73e-04 | loss 0.7389 | ce 0.7388 | pde 0.00000 | thermo 0.00224 | quant 0.01486 | osc 0.0001 | val_bpb 1.140* | zeta 0.996 w0 0.695 | coeffs [-0.  0. -0.  0.  0.  0.  0.  0.] | 59,039 tok/s | 29693.5s (eta 22478s)
step 107200/188000 | lr 3.72e-04 | loss 0.7702 | ce 0.7700 | pde 0.00001 | thermo 0.00202 | quant 0.01482 | osc 0.0001 | val_bpb 1.141 | zeta 0.995 w0 0.695 | coeffs [-0. -0.  0.  0. -0. -0.  0.  0.] | 59,039 tok/s | 29749.1s (eta 22423s)
step 107400/188000 | lr 3.70e-04 | loss 0.7873 | ce 0.7871 | pde 0.00000 | thermo 0.00220 | quant 0.01485 | osc 0.0001 | val_bpb 1.141 | zeta 0.995 w0 0.696 | coeffs [ 0.  0.  0.  0. -0.  0. -0. -0.] | 59,040 tok/s | 29804.4s (eta 22367s)
step 107600/188000 | lr 3.69e-04 | loss 0.8171 | ce 0.8170 | pde 0.00000 | thermo 0.00187 | quant 0.01485 | osc 0.0001 | val_bpb 1.140 | zeta 0.995 w0 0.696 | coeffs [-0. -0.  0.  0.  0. -0. -0. -0.] | 59,040 tok/s | 29859.7s (eta 22312s)
step 107800/188000 | lr 3.67e-04 | loss 0.7260 | ce 0.7258 | pde 0.00001 | thermo 0.00213 | quant 0.01481 | osc 0.0001 | val_bpb 1.140* | zeta 0.995 w0 0.696 | coeffs [-0.  0.  0. -0.  0. -0.  0.  0.] | 59,040 tok/s | 29915.0s (eta 22256s)
step 108000/188000 | lr 3.66e-04 | loss 0.7951 | ce 0.7949 | pde 0.00000 | thermo 0.00203 | quant 0.01482 | osc 0.0001 | val_bpb 1.141 | zeta 0.995 w0 0.696 | coeffs [ 0.  0. -0.  0.  0.  0.  0.  0.] | 59,040 tok/s | 29970.6s (eta 22200s)
step 108200/188000 | lr 3.64e-04 | loss 0.8149 | ce 0.8147 | pde 0.00000 | thermo 0.00187 | quant 0.01481 | osc 0.0001 | val_bpb 1.137* | zeta 0.995 w0 0.696 | coeffs [ 0.  0. -0.  0. -0.  0. -0.  0.] | 59,041 tok/s | 30025.9s (eta 22145s)
step 108400/188000 | lr 3.63e-04 | loss 0.7816 | ce 0.7814 | pde 0.00000 | thermo 0.00195 | quant 0.01478 | osc 0.0001 | val_bpb 1.139 | zeta 0.995 w0 0.696 | coeffs [-0.  0. -0.  0. -0. -0.  0. -0.] | 59,041 tok/s | 30081.4s (eta 22089s)
step 108600/188000 | lr 3.61e-04 | loss 0.8816 | ce 0.8815 | pde 0.00001 | thermo 0.00214 | quant 0.01484 | osc 0.0001 | val_bpb 1.138 | zeta 0.996 w0 0.695 | coeffs [ 0. -0. -0. -0. -0.  0.  0.  0.] | 59,041 tok/s | 30136.7s (eta 22034s)
step 108800/188000 | lr 3.60e-04 | loss 0.7793 | ce 0.7792 | pde 0.00000 | thermo 0.00224 | quant 0.01488 | osc 0.0001 | val_bpb 1.138 | zeta 0.995 w0 0.696 | coeffs [ 0. -0.  0. -0. -0.  0. -0.  0.] | 59,041 tok/s | 30192.0s (eta 21978s)
step 109000/188000 | lr 3.58e-04 | loss 0.7631 | ce 0.7629 | pde 0.00000 | thermo 0.00214 | quant 0.01484 | osc 0.0001 | val_bpb 1.137* | zeta 0.996 w0 0.696 | coeffs [-0.  0.  0.  0. -0. -0. -0.  0.] | 59,042 tok/s | 30247.3s (eta 21922s)
step 109200/188000 | lr 3.57e-04 | loss 0.6943 | ce 0.6941 | pde 0.00000 | thermo 0.00214 | quant 0.01485 | osc 0.0001 | val_bpb 1.137* | zeta 0.995 w0 0.696 | coeffs [ 0. -0. -0.  0.  0.  0. -0. -0.] | 59,042 tok/s | 30302.9s (eta 21867s)
step 109400/188000 | lr 3.56e-04 | loss 0.8331 | ce 0.8329 | pde 0.00000 | thermo 0.00238 | quant 0.01486 | osc 0.0001 | val_bpb 1.136* | zeta 0.995 w0 0.696 | coeffs [-0.  0.  0.  0. -0. -0.  0.  0.] | 59,042 tok/s | 30358.4s (eta 21811s)
step 109600/188000 | lr 3.54e-04 | loss 0.7616 | ce 0.7614 | pde 0.00008 | thermo 0.00218 | quant 0.01492 | osc 0.0001 | val_bpb 1.139 | zeta 0.995 w0 0.696 | coeffs [ 0.  0.  0. -0.  0. -0. -0.  0.] | 59,041 tok/s | 30414.0s (eta 21756s)
step 109800/188000 | lr 3.53e-04 | loss 0.7642 | ce 0.7641 | pde 0.00000 | thermo 0.00204 | quant 0.01486 | osc 0.0001 | val_bpb 1.137 | zeta 0.995 w0 0.696 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,042 tok/s | 30469.3s (eta 21700s)
step 110000/188000 | lr 3.51e-04 | loss 0.7844 | ce 0.7843 | pde 0.00000 | thermo 0.00220 | quant 0.01487 | osc 0.0001 | val_bpb 1.137 | zeta 0.995 w0 0.696 | coeffs [-0.  0. -0.  0.  0. -0.  0.  0.] | 59,042 tok/s | 30524.6s (eta 21645s)
step 110200/188000 | lr 3.50e-04 | loss 0.7771 | ce 0.7770 | pde 0.00000 | thermo 0.00221 | quant 0.01486 | osc 0.0001 | val_bpb 1.138 | zeta 0.995 w0 0.697 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,043 tok/s | 30579.9s (eta 21589s)
step 110400/188000 | lr 3.48e-04 | loss 0.7379 | ce 0.7377 | pde 0.00000 | thermo 0.00190 | quant 0.01484 | osc 0.0001 | val_bpb 1.139 | zeta 0.995 w0 0.697 | coeffs [-0. -0. -0.  0. -0. -0.  0. -0.] | 59,043 tok/s | 30635.2s (eta 21533s)
step 110600/188000 | lr 3.47e-04 | loss 0.7289 | ce 0.7287 | pde 0.00001 | thermo 0.00205 | quant 0.01481 | osc 0.0001 | val_bpb 1.137 | zeta 0.996 w0 0.697 | coeffs [-0. -0.  0. -0. -0. -0.  0. -0.] | 59,043 tok/s | 30690.5s (eta 21478s)
step 110800/188000 | lr 3.45e-04 | loss 0.7756 | ce 0.7754 | pde 0.00000 | thermo 0.00215 | quant 0.01480 | osc 0.0001 | val_bpb 1.136 | zeta 0.995 w0 0.697 | coeffs [-0. -0.  0. -0.  0. -0. -0.  0.] | 59,044 tok/s | 30745.8s (eta 21422s)
step 111000/188000 | lr 3.44e-04 | loss 0.7641 | ce 0.7640 | pde 0.00000 | thermo 0.00210 | quant 0.01484 | osc 0.0001 | val_bpb 1.135* | zeta 0.995 w0 0.697 | coeffs [-0.  0.  0. -0.  0.  0.  0.  0.] | 59,044 tok/s | 30801.1s (eta 21367s)
step 111200/188000 | lr 3.42e-04 | loss 0.7188 | ce 0.7187 | pde 0.00000 | thermo 0.00207 | quant 0.01482 | osc 0.0001 | val_bpb 1.137 | zeta 0.995 w0 0.697 | coeffs [-0.  0. -0.  0.  0.  0.  0. -0.] | 59,044 tok/s | 30856.6s (eta 21311s)
step 111400/188000 | lr 3.41e-04 | loss 0.7207 | ce 0.7205 | pde 0.00001 | thermo 0.00187 | quant 0.01483 | osc 0.0001 | val_bpb 1.134* | zeta 0.995 w0 0.697 | coeffs [ 0. -0. -0.  0.  0.  0.  0. -0.] | 59,044 tok/s | 30911.9s (eta 21255s)
step 111600/188000 | lr 3.39e-04 | loss 0.7624 | ce 0.7623 | pde 0.00001 | thermo 0.00203 | quant 0.01484 | osc 0.0001 | val_bpb 1.132* | zeta 0.995 w0 0.698 | coeffs [-0. -0.  0. -0. -0.  0.  0. -0.] | 59,044 tok/s | 30967.5s (eta 21200s)
step 111800/188000 | lr 3.38e-04 | loss 0.8161 | ce 0.8159 | pde 0.00000 | thermo 0.00220 | quant 0.01486 | osc 0.0001 | val_bpb 1.134 | zeta 0.994 w0 0.698 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 59,044 tok/s | 31023.1s (eta 21145s)
step 112000/188000 | lr 3.36e-04 | loss 0.7726 | ce 0.7724 | pde 0.00000 | thermo 0.00215 | quant 0.01487 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [ 0.  0. -0.  0. -0. -0. -0.  0.] | 59,044 tok/s | 31078.4s (eta 21089s)
step 112200/188000 | lr 3.35e-04 | loss 0.8174 | ce 0.8172 | pde 0.00000 | thermo 0.00214 | quant 0.01485 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [-0.  0.  0. -0. -0. -0. -0.  0.] | 59,045 tok/s | 31133.7s (eta 21033s)
step 112400/188000 | lr 3.33e-04 | loss 0.8253 | ce 0.8252 | pde 0.00000 | thermo 0.00216 | quant 0.01487 | osc 0.0001 | val_bpb 1.135 | zeta 0.995 w0 0.698 | coeffs [-0.  0. -0.  0.  0.  0.  0. -0.] | 59,045 tok/s | 31189.0s (eta 20978s)
step 112600/188000 | lr 3.32e-04 | loss 0.8162 | ce 0.8160 | pde 0.00000 | thermo 0.00221 | quant 0.01484 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [ 0.  0.  0.  0. -0. -0.  0.  0.] | 59,046 tok/s | 31244.3s (eta 20922s)
step 112800/188000 | lr 3.31e-04 | loss 0.8188 | ce 0.8186 | pde 0.00000 | thermo 0.00222 | quant 0.01482 | osc 0.0001 | val_bpb 1.134 | zeta 0.994 w0 0.698 | coeffs [ 0. -0.  0. -0. -0.  0. -0.  0.] | 59,046 tok/s | 31299.6s (eta 20866s)
step 113000/188000 | lr 3.29e-04 | loss 0.8017 | ce 0.8016 | pde 0.00000 | thermo 0.00208 | quant 0.01481 | osc 0.0001 | val_bpb 1.134 | zeta 0.994 w0 0.698 | coeffs [ 0.  0.  0.  0.  0. -0. -0. -0.] | 59,046 tok/s | 31354.9s (eta 20811s)
step 113200/188000 | lr 3.28e-04 | loss 0.7627 | ce 0.7625 | pde 0.00000 | thermo 0.00219 | quant 0.01495 | osc 0.0001 | val_bpb 1.136 | zeta 0.995 w0 0.698 | coeffs [-0. -0. -0. -0. -0.  0.  0.  0.] | 59,047 tok/s | 31410.2s (eta 20755s)
step 113400/188000 | lr 3.26e-04 | loss 0.7898 | ce 0.7896 | pde 0.00000 | thermo 0.00205 | quant 0.01483 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [-0. -0. -0.  0. -0. -0. -0.  0.] | 59,047 tok/s | 31465.5s (eta 20700s)
step 113600/188000 | lr 3.25e-04 | loss 0.7743 | ce 0.7742 | pde 0.00000 | thermo 0.00181 | quant 0.01486 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [-0. -0.  0.  0. -0.  0.  0.  0.] | 59,047 tok/s | 31520.8s (eta 20644s)
step 113800/188000 | lr 3.23e-04 | loss 0.7362 | ce 0.7361 | pde 0.00000 | thermo 0.00204 | quant 0.01486 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [-0. -0.  0.  0. -0. -0. -0. -0.] | 59,048 tok/s | 31576.1s (eta 20588s)
step 114000/188000 | lr 3.22e-04 | loss 0.7954 | ce 0.7952 | pde 0.00000 | thermo 0.00215 | quant 0.01487 | osc 0.0001 | val_bpb 1.131* | zeta 0.995 w0 0.698 | coeffs [ 0.  0. -0. -0.  0.  0. -0. -0.] | 59,048 tok/s | 31631.4s (eta 20533s)
step 114200/188000 | lr 3.20e-04 | loss 0.8054 | ce 0.8053 | pde 0.00000 | thermo 0.00211 | quant 0.01484 | osc 0.0001 | val_bpb 1.133 | zeta 0.996 w0 0.698 | coeffs [ 0.  0.  0. -0. -0. -0.  0.  0.] | 59,048 tok/s | 31687.0s (eta 20477s)
step 114400/188000 | lr 3.19e-04 | loss 0.7631 | ce 0.7629 | pde 0.00000 | thermo 0.00214 | quant 0.01482 | osc 0.0001 | val_bpb 1.131 | zeta 0.995 w0 0.698 | coeffs [ 0.  0.  0. -0.  0. -0.  0. -0.] | 59,048 tok/s | 31742.3s (eta 20422s)
step 114600/188000 | lr 3.17e-04 | loss 0.8018 | ce 0.8017 | pde 0.00000 | thermo 0.00227 | quant 0.01488 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [-0. -0.  0.  0. -0. -0. -0.  0.] | 59,049 tok/s | 31797.5s (eta 20366s)
step 114800/188000 | lr 3.16e-04 | loss 0.7508 | ce 0.7506 | pde 0.00001 | thermo 0.00208 | quant 0.01485 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [ 0. -0.  0.  0. -0. -0. -0. -0.] | 59,049 tok/s | 31852.8s (eta 20310s)
step 115000/188000 | lr 3.15e-04 | loss 0.7690 | ce 0.7688 | pde 0.00000 | thermo 0.00209 | quant 0.01483 | osc 0.0001 | val_bpb 1.131 | zeta 0.995 w0 0.698 | coeffs [ 0.  0.  0.  0. -0. -0.  0.  0.] | 59,050 tok/s | 31908.1s (eta 20255s)
step 115200/188000 | lr 3.13e-04 | loss 0.7005 | ce 0.7004 | pde 0.00001 | thermo 0.00211 | quant 0.01487 | osc 0.0001 | val_bpb 1.133 | zeta 0.995 w0 0.698 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 59,050 tok/s | 31963.4s (eta 20199s)
step 115400/188000 | lr 3.12e-04 | loss 0.7713 | ce 0.7711 | pde 0.00000 | thermo 0.00213 | quant 0.01491 | osc 0.0001 | val_bpb 1.130* | zeta 0.995 w0 0.699 | coeffs [ 0. -0. -0.  0.  0. -0. -0. -0.] | 59,050 tok/s | 32018.7s (eta 20143s)
step 115600/188000 | lr 3.10e-04 | loss 0.7423 | ce 0.7422 | pde 0.00000 | thermo 0.00190 | quant 0.01480 | osc 0.0001 | val_bpb 1.130* | zeta 0.996 w0 0.698 | coeffs [ 0.  0. -0.  0. -0. -0.  0. -0.] | 59,050 tok/s | 32074.3s (eta 20088s)
step 115800/188000 | lr 3.09e-04 | loss 0.7900 | ce 0.7899 | pde 0.00000 | thermo 0.00208 | quant 0.01481 | osc 0.0001 | val_bpb 1.131 | zeta 0.995 w0 0.698 | coeffs [ 0. -0. -0. -0.  0.  0.  0. -0.] | 59,050 tok/s | 32129.9s (eta 20033s)
step 116000/188000 | lr 3.07e-04 | loss 0.7927 | ce 0.7925 | pde 0.00000 | thermo 0.00189 | quant 0.01483 | osc 0.0001 | val_bpb 1.130* | zeta 0.995 w0 0.699 | coeffs [ 0.  0.  0.  0.  0.  0.  0. -0.] | 59,050 tok/s | 32185.1s (eta 19977s)
step 116200/188000 | lr 3.06e-04 | loss 0.7467 | ce 0.7466 | pde 0.00003 | thermo 0.00210 | quant 0.01481 | osc 0.0001 | val_bpb 1.129* | zeta 0.996 w0 0.698 | coeffs [ 0. -0. -0. -0.  0. -0. -0. -0.] | 59,050 tok/s | 32240.7s (eta 19922s)
step 116400/188000 | lr 3.04e-04 | loss 0.7765 | ce 0.7763 | pde 0.00000 | thermo 0.00225 | quant 0.01483 | osc 0.0001 | val_bpb 1.129* | zeta 0.995 w0 0.699 | coeffs [-0.  0.  0. -0. -0.  0.  0. -0.] | 59,050 tok/s | 32296.3s (eta 19866s)
step 116600/188000 | lr 3.03e-04 | loss 0.7208 | ce 0.7207 | pde 0.00000 | thermo 0.00196 | quant 0.01486 | osc 0.0001 | val_bpb 1.129 | zeta 0.995 w0 0.699 | coeffs [-0. -0. -0. -0. -0.  0. -0.  0.] | 59,050 tok/s | 32351.9s (eta 19811s)
step 116800/188000 | lr 3.02e-04 | loss 0.7794 | ce 0.7793 | pde 0.00000 | thermo 0.00197 | quant 0.01483 | osc 0.0001 | val_bpb 1.129 | zeta 0.995 w0 0.699 | coeffs [ 0. -0.  0. -0. -0.  0.  0. -0.] | 59,050 tok/s | 32407.2s (eta 19755s)
step 117000/188000 | lr 3.00e-04 | loss 0.7585 | ce 0.7583 | pde 0.00000 | thermo 0.00217 | quant 0.01492 | osc 0.0001 | val_bpb 1.129 | zeta 0.995 w0 0.700 | coeffs [ 0.  0. -0.  0.  0.  0. -0. -0.] | 59,051 tok/s | 32462.5s (eta 19699s)
step 117200/188000 | lr 2.99e-04 | loss 0.8173 | ce 0.8172 | pde 0.00000 | thermo 0.00224 | quant 0.01487 | osc 0.0001 | val_bpb 1.128* | zeta 0.995 w0 0.699 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 59,051 tok/s | 32517.8s (eta 19644s)
step 117400/188000 | lr 2.97e-04 | loss 0.7526 | ce 0.7525 | pde 0.00000 | thermo 0.00261 | quant 0.01486 | osc 0.0002 | val_bpb 1.129 | zeta 0.995 w0 0.699 | coeffs [-0. -0. -0.  0. -0.  0. -0.  0.] | 59,051 tok/s | 32573.4s (eta 19588s)
step 117600/188000 | lr 2.96e-04 | loss 0.7805 | ce 0.7803 | pde 0.00000 | thermo 0.00225 | quant 0.01483 | osc 0.0002 | val_bpb 1.127* | zeta 0.996 w0 0.700 | coeffs [-0.  0. -0. -0. -0. -0. -0.  0.] | 59,051 tok/s | 32628.6s (eta 19533s)
step 117800/188000 | lr 2.94e-04 | loss 0.9091 | ce 0.9090 | pde 0.00000 | thermo 0.00206 | quant 0.01479 | osc 0.0002 | val_bpb 1.126* | zeta 0.996 w0 0.699 | coeffs [-0.  0. -0. -0.  0.  0.  0.  0.] | 59,051 tok/s | 32684.2s (eta 19477s)
step 118000/188000 | lr 2.93e-04 | loss 0.8308 | ce 0.8307 | pde 0.00000 | thermo 0.00222 | quant 0.01488 | osc 0.0002 | val_bpb 1.127 | zeta 0.996 w0 0.700 | coeffs [-0. -0. -0.  0. -0. -0. -0. -0.] | 59,051 tok/s | 32739.8s (eta 19422s)
step 118200/188000 | lr 2.91e-04 | loss 0.7345 | ce 0.7343 | pde 0.00000 | thermo 0.00204 | quant 0.01482 | osc 0.0002 | val_bpb 1.126 | zeta 0.996 w0 0.700 | coeffs [-0.  0.  0. -0. -0. -0. -0. -0.] | 59,051 tok/s | 32795.1s (eta 19366s)
step 118400/188000 | lr 2.90e-04 | loss 0.8054 | ce 0.8053 | pde 0.00000 | thermo 0.00189 | quant 0.01479 | osc 0.0002 | val_bpb 1.127 | zeta 0.996 w0 0.700 | coeffs [-0. -0. -0.  0. -0.  0.  0.  0.] | 59,052 tok/s | 32850.4s (eta 19311s)
step 118600/188000 | lr 2.89e-04 | loss 0.8443 | ce 0.8442 | pde 0.00000 | thermo 0.00192 | quant 0.01482 | osc 0.0002 | val_bpb 1.126 | zeta 0.996 w0 0.700 | coeffs [-0. -0.  0.  0. -0.  0. -0. -0.] | 59,052 tok/s | 32905.7s (eta 19255s)
step 118800/188000 | lr 2.87e-04 | loss 0.7016 | ce 0.7014 | pde 0.00000 | thermo 0.00225 | quant 0.01492 | osc 0.0001 | val_bpb 1.126 | zeta 0.996 w0 0.700 | coeffs [-0.  0.  0.  0. -0. -0. -0. -0.] | 59,052 tok/s | 32961.0s (eta 19199s)
step 119000/188000 | lr 2.86e-04 | loss 0.8611 | ce 0.8609 | pde 0.00001 | thermo 0.00230 | quant 0.01482 | osc 0.0001 | val_bpb 1.127 | zeta 0.996 w0 0.700 | coeffs [-0. -0.  0. -0.  0.  0. -0. -0.] | 59,053 tok/s | 33016.3s (eta 19144s)
step 119200/188000 | lr 2.84e-04 | loss 0.7326 | ce 0.7325 | pde 0.00000 | thermo 0.00188 | quant 0.01482 | osc 0.0001 | val_bpb 1.125* | zeta 0.996 w0 0.701 | coeffs [-0.  0. -0.  0. -0. -0. -0.  0.] | 59,053 tok/s | 33071.6s (eta 19088s)
step 119400/188000 | lr 2.83e-04 | loss 0.7314 | ce 0.7312 | pde 0.00000 | thermo 0.00199 | quant 0.01481 | osc 0.0001 | val_bpb 1.124* | zeta 0.994 w0 0.702 | coeffs [-0.  0. -0.  0. -0.  0. -0. -0.] | 59,053 tok/s | 33127.1s (eta 19033s)
step 119600/188000 | lr 2.81e-04 | loss 0.8715 | ce 0.8713 | pde 0.00000 | thermo 0.00228 | quant 0.01492 | osc 0.0001 | val_bpb 1.123* | zeta 0.994 w0 0.701 | coeffs [-0. -0.  0. -0. -0.  0. -0.  0.] | 59,053 tok/s | 33182.7s (eta 18977s)
step 119800/188000 | lr 2.80e-04 | loss 0.8195 | ce 0.8194 | pde 0.00000 | thermo 0.00225 | quant 0.01484 | osc 0.0001 | val_bpb 1.125 | zeta 0.995 w0 0.701 | coeffs [-0.  0. -0. -0. -0.  0. -0. -0.] | 59,052 tok/s | 33238.3s (eta 18922s)
step 120000/188000 | lr 2.79e-04 | loss 0.7589 | ce 0.7587 | pde 0.00001 | thermo 0.00227 | quant 0.01486 | osc 0.0001 | val_bpb 1.126 | zeta 0.995 w0 0.701 | coeffs [ 0.  0. -0.  0.  0.  0.  0. -0.] | 59,053 tok/s | 33293.6s (eta 18866s)
step 120200/188000 | lr 2.77e-04 | loss 0.7477 | ce 0.7475 | pde 0.00000 | thermo 0.00199 | quant 0.01487 | osc 0.0001 | val_bpb 1.124 | zeta 0.996 w0 0.701 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 59,053 tok/s | 33348.9s (eta 18811s)
step 120400/188000 | lr 2.76e-04 | loss 0.7744 | ce 0.7742 | pde 0.00000 | thermo 0.00205 | quant 0.01484 | osc 0.0001 | val_bpb 1.123* | zeta 0.995 w0 0.701 | coeffs [-0.  0. -0. -0. -0.  0. -0. -0.] | 59,053 tok/s | 33404.2s (eta 18755s)
step 120600/188000 | lr 2.74e-04 | loss 0.7094 | ce 0.7092 | pde 0.00000 | thermo 0.00220 | quant 0.01485 | osc 0.0001 | val_bpb 1.123* | zeta 0.995 w0 0.701 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 59,053 tok/s | 33459.8s (eta 18700s)
step 120800/188000 | lr 2.73e-04 | loss 0.7672 | ce 0.7671 | pde 0.00000 | thermo 0.00210 | quant 0.01483 | osc 0.0001 | val_bpb 1.123 | zeta 0.995 w0 0.701 | coeffs [-0. -0. -0. -0.  0. -0. -0. -0.] | 59,053 tok/s | 33515.4s (eta 18644s)
step 121000/188000 | lr 2.72e-04 | loss 0.6726 | ce 0.6725 | pde 0.00000 | thermo 0.00192 | quant 0.01490 | osc 0.0001 | val_bpb 1.125 | zeta 0.996 w0 0.701 | coeffs [ 0. -0.  0.  0.  0. -0.  0.  0.] | 59,053 tok/s | 33570.6s (eta 18589s)
step 121200/188000 | lr 2.70e-04 | loss 0.7751 | ce 0.7749 | pde 0.00000 | thermo 0.00224 | quant 0.01486 | osc 0.0001 | val_bpb 1.125 | zeta 0.995 w0 0.701 | coeffs [-0. -0. -0.  0.  0. -0.  0. -0.] | 59,054 tok/s | 33626.0s (eta 18533s)
step 121400/188000 | lr 2.69e-04 | loss 0.6916 | ce 0.6914 | pde 0.00001 | thermo 0.00223 | quant 0.01491 | osc 0.0001 | val_bpb 1.122* | zeta 0.996 w0 0.701 | coeffs [ 0. -0.  0.  0.  0. -0.  0. -0.] | 59,054 tok/s | 33681.3s (eta 18478s)
step 121600/188000 | lr 2.67e-04 | loss 0.8201 | ce 0.8199 | pde 0.00000 | thermo 0.00226 | quant 0.01485 | osc 0.0001 | val_bpb 1.123 | zeta 0.996 w0 0.701 | coeffs [-0. -0.  0. -0.  0. -0. -0. -0.] | 59,054 tok/s | 33736.8s (eta 18422s)
step 121800/188000 | lr 2.66e-04 | loss 0.7717 | ce 0.7715 | pde 0.00000 | thermo 0.00206 | quant 0.01483 | osc 0.0001 | val_bpb 1.121* | zeta 0.996 w0 0.701 | coeffs [-0. -0.  0. -0.  0. -0.  0. -0.] | 59,054 tok/s | 33792.1s (eta 18366s)
step 122000/188000 | lr 2.65e-04 | loss 0.7867 | ce 0.7865 | pde 0.00000 | thermo 0.00232 | quant 0.01484 | osc 0.0001 | val_bpb 1.120* | zeta 0.996 w0 0.701 | coeffs [-0. -0.  0. -0.  0.  0.  0.  0.] | 59,054 tok/s | 33847.7s (eta 18311s)
step 122200/188000 | lr 2.63e-04 | loss 0.7156 | ce 0.7155 | pde 0.00000 | thermo 0.00198 | quant 0.01480 | osc 0.0001 | val_bpb 1.120* | zeta 0.996 w0 0.701 | coeffs [-0. -0.  0. -0. -0. -0. -0.  0.] | 59,054 tok/s | 33903.3s (eta 18256s)
step 122400/188000 | lr 2.62e-04 | loss 0.7254 | ce 0.7253 | pde 0.00000 | thermo 0.00229 | quant 0.01490 | osc 0.0001 | val_bpb 1.121 | zeta 0.996 w0 0.701 | coeffs [ 0.  0. -0. -0. -0.  0. -0.  0.] | 59,054 tok/s | 33958.9s (eta 18200s)
step 122600/188000 | lr 2.60e-04 | loss 0.8186 | ce 0.8185 | pde 0.00000 | thermo 0.00196 | quant 0.01483 | osc 0.0001 | val_bpb 1.121 | zeta 0.995 w0 0.702 | coeffs [ 0.  0. -0.  0.  0.  0. -0. -0.] | 59,054 tok/s | 34014.2s (eta 18145s)
step 122800/188000 | lr 2.59e-04 | loss 0.7907 | ce 0.7905 | pde 0.00000 | thermo 0.00204 | quant 0.01482 | osc 0.0001 | val_bpb 1.120 | zeta 0.995 w0 0.702 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 59,054 tok/s | 34069.5s (eta 18089s)
step 123000/188000 | lr 2.58e-04 | loss 0.7238 | ce 0.7237 | pde 0.00000 | thermo 0.00192 | quant 0.01485 | osc 0.0001 | val_bpb 1.121 | zeta 0.996 w0 0.702 | coeffs [ 0. -0.  0. -0.  0.  0. -0. -0.] | 59,055 tok/s | 34124.8s (eta 18033s)
step 123200/188000 | lr 2.56e-04 | loss 0.9030 | ce 0.9029 | pde 0.00000 | thermo 0.00218 | quant 0.01484 | osc 0.0001 | val_bpb 1.120 | zeta 0.996 w0 0.702 | coeffs [-0. -0.  0. -0. -0.  0.  0.  0.] | 59,055 tok/s | 34180.1s (eta 17978s)
step 123400/188000 | lr 2.55e-04 | loss 0.7816 | ce 0.7814 | pde 0.00000 | thermo 0.00201 | quant 0.01485 | osc 0.0001 | val_bpb 1.120* | zeta 0.995 w0 0.702 | coeffs [ 0. -0.  0. -0. -0.  0. -0.  0.] | 59,055 tok/s | 34235.4s (eta 17922s)
step 123600/188000 | lr 2.53e-04 | loss 0.8159 | ce 0.8157 | pde 0.00000 | thermo 0.00239 | quant 0.01489 | osc 0.0001 | val_bpb 1.119* | zeta 0.995 w0 0.702 | coeffs [-0. -0. -0.  0.  0. -0.  0.  0.] | 59,055 tok/s | 34291.0s (eta 17867s)
step 123800/188000 | lr 2.52e-04 | loss 0.8151 | ce 0.8149 | pde 0.00001 | thermo 0.00201 | quant 0.01486 | osc 0.0001 | val_bpb 1.119* | zeta 0.995 w0 0.702 | coeffs [ 0.  0.  0.  0. -0.  0. -0. -0.] | 59,055 tok/s | 34346.6s (eta 17811s)
step 124000/188000 | lr 2.51e-04 | loss 0.7973 | ce 0.7971 | pde 0.00000 | thermo 0.00221 | quant 0.01485 | osc 0.0001 | val_bpb 1.118* | zeta 0.996 w0 0.702 | coeffs [-0. -0.  0.  0. -0.  0.  0. -0.] | 59,055 tok/s | 34402.2s (eta 17756s)
step 124200/188000 | lr 2.49e-04 | loss 0.7687 | ce 0.7685 | pde 0.00000 | thermo 0.00204 | quant 0.01482 | osc 0.0001 | val_bpb 1.119 | zeta 0.997 w0 0.702 | coeffs [-0.  0. -0. -0.  0.  0.  0.  0.] | 59,055 tok/s | 34457.8s (eta 17701s)
step 124400/188000 | lr 2.48e-04 | loss 0.7667 | ce 0.7666 | pde 0.00000 | thermo 0.00190 | quant 0.01482 | osc 0.0001 | val_bpb 1.120 | zeta 0.996 w0 0.702 | coeffs [-0.  0.  0. -0. -0.  0.  0.  0.] | 59,055 tok/s | 34513.0s (eta 17645s)
step 124600/188000 | lr 2.47e-04 | loss 0.7490 | ce 0.7488 | pde 0.00000 | thermo 0.00210 | quant 0.01485 | osc 0.0001 | val_bpb 1.117* | zeta 0.996 w0 0.702 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 59,055 tok/s | 34568.3s (eta 17589s)
step 124800/188000 | lr 2.45e-04 | loss 0.7700 | ce 0.7699 | pde 0.00000 | thermo 0.00186 | quant 0.01482 | osc 0.0001 | val_bpb 1.119 | zeta 0.996 w0 0.702 | coeffs [-0.  0. -0. -0.  0.  0. -0. -0.] | 59,055 tok/s | 34623.9s (eta 17534s)
step 125000/188000 | lr 2.44e-04 | loss 0.7328 | ce 0.7326 | pde 0.00000 | thermo 0.00210 | quant 0.01480 | osc 0.0001 | val_bpb 1.120 | zeta 0.995 w0 0.703 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 59,056 tok/s | 34679.2s (eta 17478s)
step 125200/188000 | lr 2.42e-04 | loss 0.7868 | ce 0.7867 | pde 0.00000 | thermo 0.00209 | quant 0.01485 | osc 0.0001 | val_bpb 1.118 | zeta 0.996 w0 0.703 | coeffs [ 0. -0. -0. -0. -0. -0.  0. -0.] | 59,056 tok/s | 34734.5s (eta 17423s)
step 125400/188000 | lr 2.41e-04 | loss 0.7482 | ce 0.7481 | pde 0.00001 | thermo 0.00215 | quant 0.01488 | osc 0.0001 | val_bpb 1.118 | zeta 0.996 w0 0.703 | coeffs [-0. -0. -0. -0.  0.  0.  0. -0.] | 59,056 tok/s | 34789.8s (eta 17367s)
step 125600/188000 | lr 2.40e-04 | loss 0.7772 | ce 0.7771 | pde 0.00000 | thermo 0.00190 | quant 0.01484 | osc 0.0001 | val_bpb 1.117* | zeta 0.995 w0 0.703 | coeffs [ 0. -0.  0. -0. -0. -0.  0.  0.] | 59,056 tok/s | 34845.1s (eta 17312s)
step 125800/188000 | lr 2.38e-04 | loss 0.7251 | ce 0.7250 | pde 0.00000 | thermo 0.00231 | quant 0.01481 | osc 0.0001 | val_bpb 1.120 | zeta 0.995 w0 0.703 | coeffs [ 0.  0.  0.  0. -0.  0.  0.  0.] | 59,056 tok/s | 34900.7s (eta 17256s)
step 126000/188000 | lr 2.37e-04 | loss 0.7575 | ce 0.7574 | pde 0.00000 | thermo 0.00199 | quant 0.01489 | osc 0.0001 | val_bpb 1.118 | zeta 0.995 w0 0.704 | coeffs [ 0. -0. -0.  0. -0. -0.  0.  0.] | 59,057 tok/s | 34956.0s (eta 17201s)
step 126200/188000 | lr 2.36e-04 | loss 0.8173 | ce 0.8172 | pde 0.00001 | thermo 0.00189 | quant 0.01481 | osc 0.0001 | val_bpb 1.117* | zeta 0.996 w0 0.703 | coeffs [ 0.  0. -0.  0. -0.  0. -0. -0.] | 59,057 tok/s | 35011.3s (eta 17145s)
step 126400/188000 | lr 2.34e-04 | loss 0.7151 | ce 0.7150 | pde 0.00000 | thermo 0.00209 | quant 0.01485 | osc 0.0001 | val_bpb 1.117 | zeta 0.996 w0 0.703 | coeffs [ 0.  0. -0.  0. -0.  0.  0.  0.] | 59,057 tok/s | 35066.9s (eta 17090s)
step 126600/188000 | lr 2.33e-04 | loss 0.8009 | ce 0.8008 | pde 0.00000 | thermo 0.00212 | quant 0.01483 | osc 0.0001 | val_bpb 1.116* | zeta 0.996 w0 0.703 | coeffs [-0. -0. -0.  0. -0. -0. -0. -0.] | 59,057 tok/s | 35122.2s (eta 17034s)
step 126800/188000 | lr 2.32e-04 | loss 0.8264 | ce 0.8262 | pde 0.00000 | thermo 0.00207 | quant 0.01483 | osc 0.0001 | val_bpb 1.115* | zeta 0.996 w0 0.703 | coeffs [ 0.  0.  0. -0.  0. -0. -0.  0.] | 59,057 tok/s | 35177.8s (eta 16979s)
step 127000/188000 | lr 2.30e-04 | loss 0.7548 | ce 0.7546 | pde 0.00003 | thermo 0.00220 | quant 0.01489 | osc 0.0001 | val_bpb 1.114* | zeta 0.996 w0 0.703 | coeffs [ 0. -0. -0.  0. -0.  0. -0. -0.] | 59,057 tok/s | 35233.4s (eta 16923s)
step 127200/188000 | lr 2.29e-04 | loss 0.7880 | ce 0.7879 | pde 0.00000 | thermo 0.00193 | quant 0.01483 | osc 0.0001 | val_bpb 1.117 | zeta 0.996 w0 0.704 | coeffs [ 0.  0.  0.  0.  0. -0.  0. -0.] | 59,057 tok/s | 35289.0s (eta 16868s)
step 127400/188000 | lr 2.28e-04 | loss 0.6717 | ce 0.6715 | pde 0.00000 | thermo 0.00197 | quant 0.01480 | osc 0.0001 | val_bpb 1.114* | zeta 0.996 w0 0.703 | coeffs [-0.  0.  0. -0.  0. -0.  0.  0.] | 59,057 tok/s | 35344.3s (eta 16812s)
step 127600/188000 | lr 2.26e-04 | loss 0.8104 | ce 0.8103 | pde 0.00000 | thermo 0.00195 | quant 0.01483 | osc 0.0001 | val_bpb 1.114* | zeta 0.996 w0 0.703 | coeffs [-0. -0. -0. -0.  0.  0.  0. -0.] | 59,057 tok/s | 35399.8s (eta 16757s)
step 127800/188000 | lr 2.25e-04 | loss 0.6885 | ce 0.6884 | pde 0.00000 | thermo 0.00210 | quant 0.01488 | osc 0.0001 | val_bpb 1.114 | zeta 0.996 w0 0.703 | coeffs [-0.  0. -0.  0. -0. -0.  0. -0.] | 59,057 tok/s | 35455.4s (eta 16701s)
step 128000/188000 | lr 2.24e-04 | loss 0.7239 | ce 0.7238 | pde 0.00000 | thermo 0.00192 | quant 0.01487 | osc 0.0001 | val_bpb 1.115 | zeta 0.996 w0 0.703 | coeffs [-0.  0. -0.  0.  0. -0.  0. -0.] | 59,057 tok/s | 35510.7s (eta 16646s)
step 128200/188000 | lr 2.22e-04 | loss 0.7442 | ce 0.7440 | pde 0.00000 | thermo 0.00208 | quant 0.01484 | osc 0.0001 | val_bpb 1.114 | zeta 0.996 w0 0.703 | coeffs [ 0.  0.  0. -0.  0.  0. -0.  0.] | 59,057 tok/s | 35566.0s (eta 16590s)
step 128400/188000 | lr 2.21e-04 | loss 0.7657 | ce 0.7655 | pde 0.00001 | thermo 0.00197 | quant 0.01483 | osc 0.0001 | val_bpb 1.113* | zeta 0.996 w0 0.703 | coeffs [ 0. -0.  0.  0.  0. -0. -0.  0.] | 59,058 tok/s | 35621.3s (eta 16534s)
step 128600/188000 | lr 2.20e-04 | loss 0.7694 | ce 0.7692 | pde 0.00000 | thermo 0.00239 | quant 0.01490 | osc 0.0001 | val_bpb 1.113 | zeta 0.996 w0 0.704 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 59,057 tok/s | 35676.9s (eta 16479s)
step 128800/188000 | lr 2.18e-04 | loss 0.7360 | ce 0.7359 | pde 0.00000 | thermo 0.00209 | quant 0.01485 | osc 0.0001 | val_bpb 1.112* | zeta 0.996 w0 0.704 | coeffs [-0.  0. -0.  0. -0.  0.  0.  0.] | 59,058 tok/s | 35732.2s (eta 16423s)
step 129000/188000 | lr 2.17e-04 | loss 0.7613 | ce 0.7612 | pde 0.00000 | thermo 0.00212 | quant 0.01489 | osc 0.0001 | val_bpb 1.113 | zeta 0.996 w0 0.704 | coeffs [-0.  0. -0.  0.  0. -0.  0. -0.] | 59,057 tok/s | 35787.8s (eta 16368s)
step 129200/188000 | lr 2.16e-04 | loss 0.7470 | ce 0.7469 | pde 0.00000 | thermo 0.00205 | quant 0.01483 | osc 0.0001 | val_bpb 1.112* | zeta 0.996 w0 0.704 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 59,058 tok/s | 35843.1s (eta 16312s)
step 129400/188000 | lr 2.14e-04 | loss 0.7858 | ce 0.7857 | pde 0.00000 | thermo 0.00167 | quant 0.01478 | osc 0.0001 | val_bpb 1.112 | zeta 0.996 w0 0.704 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 59,058 tok/s | 35898.7s (eta 16257s)
step 129600/188000 | lr 2.13e-04 | loss 0.7862 | ce 0.7860 | pde 0.00000 | thermo 0.00215 | quant 0.01489 | osc 0.0001 | val_bpb 1.113 | zeta 0.996 w0 0.704 | coeffs [-0. -0.  0. -0. -0. -0.  0.  0.] | 59,058 tok/s | 35953.9s (eta 16201s)
step 129800/188000 | lr 2.12e-04 | loss 0.7266 | ce 0.7264 | pde 0.00000 | thermo 0.00220 | quant 0.01488 | osc 0.0000 | val_bpb 1.113 | zeta 0.996 w0 0.703 | coeffs [ 0.  0. -0.  0.  0. -0.  0.  0.] | 59,058 tok/s | 36009.2s (eta 16146s)
step 130000/188000 | lr 2.10e-04 | loss 0.7897 | ce 0.7895 | pde 0.00000 | thermo 0.00207 | quant 0.01485 | osc 0.0001 | val_bpb 1.111* | zeta 0.996 w0 0.703 | coeffs [ 0. -0.  0.  0.  0. -0. -0.  0.] | 59,059 tok/s | 36064.5s (eta 16090s)
step 130200/188000 | lr 2.09e-04 | loss 0.7962 | ce 0.7961 | pde 0.00000 | thermo 0.00199 | quant 0.01486 | osc 0.0001 | val_bpb 1.112 | zeta 0.996 w0 0.703 | coeffs [-0.  0. -0. -0.  0.  0. -0.  0.] | 59,058 tok/s | 36120.1s (eta 16035s)
step 130400/188000 | lr 2.08e-04 | loss 0.7961 | ce 0.7959 | pde 0.00000 | thermo 0.00203 | quant 0.01485 | osc 0.0001 | val_bpb 1.111* | zeta 0.996 w0 0.704 | coeffs [ 0. -0.  0. -0. -0. -0.  0. -0.] | 59,059 tok/s | 36175.4s (eta 15979s)
step 130600/188000 | lr 2.06e-04 | loss 0.7713 | ce 0.7711 | pde 0.00000 | thermo 0.00225 | quant 0.01484 | osc 0.0001 | val_bpb 1.112 | zeta 0.996 w0 0.704 | coeffs [-0. -0. -0. -0.  0.  0.  0. -0.] | 59,059 tok/s | 36231.0s (eta 15924s)
step 130800/188000 | lr 2.05e-04 | loss 0.7568 | ce 0.7566 | pde 0.00000 | thermo 0.00229 | quant 0.01489 | osc 0.0001 | val_bpb 1.110* | zeta 0.996 w0 0.704 | coeffs [ 0. -0.  0.  0.  0.  0. -0.  0.] | 59,059 tok/s | 36286.3s (eta 15868s)
step 131000/188000 | lr 2.04e-04 | loss 0.7559 | ce 0.7557 | pde 0.00000 | thermo 0.00223 | quant 0.01488 | osc 0.0001 | val_bpb 1.111 | zeta 0.996 w0 0.704 | coeffs [-0. -0.  0.  0. -0. -0.  0.  0.] | 59,059 tok/s | 36341.9s (eta 15813s)
step 131200/188000 | lr 2.03e-04 | loss 0.8514 | ce 0.8512 | pde 0.00000 | thermo 0.00225 | quant 0.01489 | osc 0.0001 | val_bpb 1.111 | zeta 0.996 w0 0.704 | coeffs [-0.  0. -0.  0.  0.  0. -0. -0.] | 59,059 tok/s | 36397.1s (eta 15757s)
step 131400/188000 | lr 2.01e-04 | loss 0.7958 | ce 0.7956 | pde 0.00000 | thermo 0.00184 | quant 0.01482 | osc 0.0001 | val_bpb 1.112 | zeta 0.996 w0 0.704 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 59,059 tok/s | 36452.4s (eta 15702s)
step 131600/188000 | lr 2.00e-04 | loss 0.7630 | ce 0.7628 | pde 0.00000 | thermo 0.00212 | quant 0.01490 | osc 0.0001 | val_bpb 1.111 | zeta 0.996 w0 0.704 | coeffs [ 0.  0.  0.  0.  0. -0. -0. -0.] | 59,060 tok/s | 36507.7s (eta 15646s)
step 131800/188000 | lr 1.99e-04 | loss 0.7826 | ce 0.7825 | pde 0.00000 | thermo 0.00186 | quant 0.01486 | osc 0.0001 | val_bpb 1.110* | zeta 0.996 w0 0.704 | coeffs [-0. -0. -0.  0.  0.  0.  0. -0.] | 59,060 tok/s | 36563.1s (eta 15591s)
step 132000/188000 | lr 1.97e-04 | loss 0.8067 | ce 0.8066 | pde 0.00000 | thermo 0.00211 | quant 0.01485 | osc 0.0001 | val_bpb 1.110 | zeta 0.996 w0 0.704 | coeffs [ 0. -0.  0. -0. -0.  0.  0.  0.] | 59,060 tok/s | 36618.6s (eta 15535s)
step 132200/188000 | lr 1.96e-04 | loss 0.7574 | ce 0.7572 | pde 0.00000 | thermo 0.00208 | quant 0.01491 | osc 0.0001 | val_bpb 1.108* | zeta 0.996 w0 0.704 | coeffs [ 0.  0. -0. -0. -0.  0.  0.  0.] | 59,060 tok/s | 36673.9s (eta 15480s)
step 132400/188000 | lr 1.95e-04 | loss 0.7359 | ce 0.7358 | pde 0.00000 | thermo 0.00199 | quant 0.01485 | osc 0.0001 | val_bpb 1.109 | zeta 0.996 w0 0.704 | coeffs [ 0.  0.  0.  0.  0.  0.  0. -0.] | 59,060 tok/s | 36729.5s (eta 15424s)
step 132600/188000 | lr 1.94e-04 | loss 0.7080 | ce 0.7078 | pde 0.00000 | thermo 0.00173 | quant 0.01482 | osc 0.0001 | val_bpb 1.108* | zeta 0.996 w0 0.704 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 59,060 tok/s | 36784.8s (eta 15369s)
step 132800/188000 | lr 1.92e-04 | loss 0.7821 | ce 0.7819 | pde 0.00000 | thermo 0.00203 | quant 0.01482 | osc 0.0001 | val_bpb 1.108 | zeta 0.996 w0 0.704 | coeffs [ 0. -0. -0. -0. -0.  0.  0.  0.] | 59,060 tok/s | 36840.4s (eta 15313s)
step 133000/188000 | lr 1.91e-04 | loss 0.7916 | ce 0.7914 | pde 0.00000 | thermo 0.00182 | quant 0.01480 | osc 0.0001 | val_bpb 1.108* | zeta 0.997 w0 0.704 | coeffs [ 0. -0.  0. -0.  0.  0.  0.  0.] | 59,060 tok/s | 36895.7s (eta 15258s)
step 133200/188000 | lr 1.90e-04 | loss 0.7501 | ce 0.7499 | pde 0.00000 | thermo 0.00208 | quant 0.01485 | osc 0.0001 | val_bpb 1.108 | zeta 0.996 w0 0.704 | coeffs [ 0. -0.  0. -0. -0.  0.  0.  0.] | 59,060 tok/s | 36951.3s (eta 15202s)
step 133400/188000 | lr 1.89e-04 | loss 0.8056 | ce 0.8054 | pde 0.00000 | thermo 0.00223 | quant 0.01481 | osc 0.0001 | val_bpb 1.107* | zeta 0.996 w0 0.704 | coeffs [ 0. -0.  0. -0. -0.  0. -0.  0.] | 59,060 tok/s | 37006.6s (eta 15147s)
step 133600/188000 | lr 1.87e-04 | loss 0.7562 | ce 0.7560 | pde 0.00000 | thermo 0.00216 | quant 0.01483 | osc 0.0001 | val_bpb 1.108 | zeta 0.996 w0 0.705 | coeffs [ 0.  0.  0.  0. -0. -0.  0.  0.] | 59,060 tok/s | 37062.2s (eta 15091s)
step 133800/188000 | lr 1.86e-04 | loss 0.7303 | ce 0.7301 | pde 0.00000 | thermo 0.00223 | quant 0.01481 | osc 0.0001 | val_bpb 1.107 | zeta 0.996 w0 0.705 | coeffs [ 0. -0. -0. -0. -0.  0.  0. -0.] | 59,061 tok/s | 37117.5s (eta 15036s)
step 134000/188000 | lr 1.85e-04 | loss 0.7594 | ce 0.7593 | pde 0.00000 | thermo 0.00182 | quant 0.01480 | osc 0.0001 | val_bpb 1.106* | zeta 0.996 w0 0.704 | coeffs [-0.  0. -0.  0. -0. -0. -0. -0.] | 59,061 tok/s | 37172.8s (eta 14980s)
step 134200/188000 | lr 1.84e-04 | loss 0.6715 | ce 0.6714 | pde 0.00000 | thermo 0.00187 | quant 0.01481 | osc 0.0001 | val_bpb 1.106* | zeta 0.996 w0 0.705 | coeffs [ 0.  0. -0.  0. -0.  0. -0. -0.] | 59,061 tok/s | 37228.4s (eta 14925s)
step 134400/188000 | lr 1.82e-04 | loss 0.8000 | ce 0.7998 | pde 0.00000 | thermo 0.00227 | quant 0.01490 | osc 0.0001 | val_bpb 1.105* | zeta 0.996 w0 0.705 | coeffs [-0.  0.  0.  0.  0.  0.  0.  0.] | 59,061 tok/s | 37283.9s (eta 14869s)
step 134600/188000 | lr 1.81e-04 | loss 0.7685 | ce 0.7684 | pde 0.00000 | thermo 0.00200 | quant 0.01484 | osc 0.0001 | val_bpb 1.106 | zeta 0.996 w0 0.705 | coeffs [-0. -0. -0.  0. -0. -0. -0. -0.] | 59,060 tok/s | 37339.6s (eta 14814s)
step 134800/188000 | lr 1.80e-04 | loss 0.8040 | ce 0.8038 | pde 0.00000 | thermo 0.00194 | quant 0.01486 | osc 0.0001 | val_bpb 1.105 | zeta 0.996 w0 0.704 | coeffs [ 0.  0.  0. -0. -0.  0.  0.  0.] | 59,061 tok/s | 37394.8s (eta 14758s)
step 135000/188000 | lr 1.79e-04 | loss 0.6948 | ce 0.6947 | pde 0.00000 | thermo 0.00187 | quant 0.01483 | osc 0.0001 | val_bpb 1.107 | zeta 0.996 w0 0.705 | coeffs [-0. -0. -0. -0.  0.  0. -0.  0.] | 59,061 tok/s | 37450.1s (eta 14703s)
step 135200/188000 | lr 1.77e-04 | loss 0.7514 | ce 0.7513 | pde 0.00000 | thermo 0.00191 | quant 0.01484 | osc 0.0001 | val_bpb 1.104* | zeta 0.996 w0 0.705 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,061 tok/s | 37505.4s (eta 14647s)
step 135400/188000 | lr 1.76e-04 | loss 0.7616 | ce 0.7615 | pde 0.00000 | thermo 0.00203 | quant 0.01483 | osc 0.0001 | val_bpb 1.105 | zeta 0.996 w0 0.705 | coeffs [-0.  0. -0. -0. -0. -0. -0.  0.] | 59,061 tok/s | 37561.0s (eta 14592s)
step 135600/188000 | lr 1.75e-04 | loss 0.8167 | ce 0.8166 | pde 0.00000 | thermo 0.00195 | quant 0.01486 | osc 0.0001 | val_bpb 1.103* | zeta 0.996 w0 0.705 | coeffs [-0.  0.  0.  0. -0. -0.  0. -0.] | 59,061 tok/s | 37616.3s (eta 14536s)
step 135800/188000 | lr 1.74e-04 | loss 0.7434 | ce 0.7433 | pde 0.00000 | thermo 0.00225 | quant 0.01489 | osc 0.0001 | val_bpb 1.104 | zeta 0.996 w0 0.705 | coeffs [-0. -0. -0. -0.  0.  0.  0.  0.] | 59,061 tok/s | 37671.8s (eta 14481s)
step 136000/188000 | lr 1.72e-04 | loss 0.7280 | ce 0.7279 | pde 0.00000 | thermo 0.00189 | quant 0.01484 | osc 0.0001 | val_bpb 1.104 | zeta 0.996 w0 0.705 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 59,062 tok/s | 37727.1s (eta 14425s)
step 136200/188000 | lr 1.71e-04 | loss 0.7628 | ce 0.7626 | pde 0.00001 | thermo 0.00214 | quant 0.01488 | osc 0.0000 | val_bpb 1.105 | zeta 0.996 w0 0.705 | coeffs [ 0.  0.  0. -0.  0. -0.  0.  0.] | 59,062 tok/s | 37782.4s (eta 14370s)
step 136400/188000 | lr 1.70e-04 | loss 0.7456 | ce 0.7454 | pde 0.00000 | thermo 0.00204 | quant 0.01481 | osc 0.0000 | val_bpb 1.103 | zeta 0.996 w0 0.705 | coeffs [ 0.  0. -0. -0.  0.  0.  0. -0.] | 59,062 tok/s | 37837.7s (eta 14314s)
step 136600/188000 | lr 1.69e-04 | loss 0.6730 | ce 0.6728 | pde 0.00000 | thermo 0.00220 | quant 0.01492 | osc 0.0000 | val_bpb 1.102* | zeta 0.997 w0 0.705 | coeffs [ 0.  0. -0.  0.  0. -0.  0. -0.] | 59,063 tok/s | 37893.0s (eta 14258s)
step 136800/188000 | lr 1.68e-04 | loss 0.6833 | ce 0.6831 | pde 0.00000 | thermo 0.00190 | quant 0.01479 | osc 0.0001 | val_bpb 1.104 | zeta 0.996 w0 0.705 | coeffs [ 0.  0. -0. -0.  0.  0. -0.  0.] | 59,062 tok/s | 37948.6s (eta 14203s)
step 137000/188000 | lr 1.66e-04 | loss 0.6992 | ce 0.6991 | pde 0.00000 | thermo 0.00200 | quant 0.01480 | osc 0.0001 | val_bpb 1.103 | zeta 0.996 w0 0.705 | coeffs [-0.  0. -0.  0. -0. -0.  0.  0.] | 59,063 tok/s | 38003.8s (eta 14147s)
step 137200/188000 | lr 1.65e-04 | loss 0.7964 | ce 0.7962 | pde 0.00000 | thermo 0.00199 | quant 0.01485 | osc 0.0001 | val_bpb 1.102 | zeta 0.996 w0 0.705 | coeffs [ 0. -0.  0. -0. -0. -0.  0. -0.] | 59,063 tok/s | 38059.1s (eta 14092s)
step 137400/188000 | lr 1.64e-04 | loss 0.7882 | ce 0.7880 | pde 0.00000 | thermo 0.00207 | quant 0.01484 | osc 0.0000 | val_bpb 1.103 | zeta 0.996 w0 0.705 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 59,063 tok/s | 38114.4s (eta 14036s)
step 137600/188000 | lr 1.63e-04 | loss 0.6473 | ce 0.6471 | pde 0.00000 | thermo 0.00201 | quant 0.01490 | osc 0.0001 | val_bpb 1.102* | zeta 0.996 w0 0.705 | coeffs [ 0. -0.  0. -0. -0.  0. -0.  0.] | 59,064 tok/s | 38169.7s (eta 13981s)
step 137800/188000 | lr 1.62e-04 | loss 0.7931 | ce 0.7929 | pde 0.00000 | thermo 0.00197 | quant 0.01480 | osc 0.0000 | val_bpb 1.102 | zeta 0.996 w0 0.705 | coeffs [ 0.  0. -0.  0. -0. -0. -0. -0.] | 59,063 tok/s | 38225.3s (eta 13925s)
step 138000/188000 | lr 1.60e-04 | loss 0.6805 | ce 0.6803 | pde 0.00000 | thermo 0.00204 | quant 0.01483 | osc 0.0000 | val_bpb 1.102* | zeta 0.997 w0 0.705 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 59,064 tok/s | 38280.6s (eta 13870s)
step 138200/188000 | lr 1.59e-04 | loss 0.7452 | ce 0.7450 | pde 0.00000 | thermo 0.00200 | quant 0.01490 | osc 0.0000 | val_bpb 1.102 | zeta 0.997 w0 0.705 | coeffs [-0.  0. -0. -0. -0.  0. -0. -0.] | 59,063 tok/s | 38336.2s (eta 13814s)
step 138400/188000 | lr 1.58e-04 | loss 0.7092 | ce 0.7091 | pde 0.00000 | thermo 0.00201 | quant 0.01484 | osc 0.0000 | val_bpb 1.102 | zeta 0.997 w0 0.705 | coeffs [ 0.  0.  0.  0.  0. -0. -0. -0.] | 59,064 tok/s | 38391.5s (eta 13759s)
step 138600/188000 | lr 1.57e-04 | loss 0.7217 | ce 0.7216 | pde 0.00000 | thermo 0.00232 | quant 0.01481 | osc 0.0001 | val_bpb 1.101* | zeta 0.996 w0 0.705 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 59,064 tok/s | 38446.8s (eta 13703s)
step 138800/188000 | lr 1.56e-04 | loss 0.8062 | ce 0.8060 | pde 0.00000 | thermo 0.00218 | quant 0.01491 | osc 0.0000 | val_bpb 1.101 | zeta 0.997 w0 0.705 | coeffs [ 0.  0. -0. -0.  0.  0. -0.  0.] | 59,064 tok/s | 38502.4s (eta 13648s)
step 139000/188000 | lr 1.54e-04 | loss 0.7865 | ce 0.7863 | pde 0.00000 | thermo 0.00211 | quant 0.01486 | osc 0.0000 | val_bpb 1.101 | zeta 0.997 w0 0.705 | coeffs [ 0.  0.  0.  0.  0.  0. -0. -0.] | 59,064 tok/s | 38557.7s (eta 13592s)
step 139200/188000 | lr 1.53e-04 | loss 0.7322 | ce 0.7320 | pde 0.00000 | thermo 0.00209 | quant 0.01484 | osc 0.0000 | val_bpb 1.100* | zeta 0.996 w0 0.705 | coeffs [-0. -0. -0. -0. -0.  0. -0.  0.] | 59,064 tok/s | 38613.0s (eta 13537s)
step 139400/188000 | lr 1.52e-04 | loss 0.7900 | ce 0.7898 | pde 0.00000 | thermo 0.00181 | quant 0.01486 | osc 0.0000 | val_bpb 1.101 | zeta 0.997 w0 0.705 | coeffs [ 0.  0. -0.  0. -0.  0. -0. -0.] | 59,064 tok/s | 38668.6s (eta 13481s)
step 139600/188000 | lr 1.51e-04 | loss 0.6939 | ce 0.6938 | pde 0.00000 | thermo 0.00197 | quant 0.01485 | osc 0.0000 | val_bpb 1.100 | zeta 0.997 w0 0.705 | coeffs [ 0. -0.  0. -0. -0. -0.  0.  0.] | 59,064 tok/s | 38723.9s (eta 13426s)
step 139800/188000 | lr 1.50e-04 | loss 0.7548 | ce 0.7547 | pde 0.00000 | thermo 0.00198 | quant 0.01486 | osc 0.0000 | val_bpb 1.101 | zeta 0.996 w0 0.705 | coeffs [-0.  0.  0. -0. -0. -0.  0. -0.] | 59,065 tok/s | 38779.2s (eta 13370s)
step 140000/188000 | lr 1.49e-04 | loss 0.7729 | ce 0.7728 | pde 0.00000 | thermo 0.00214 | quant 0.01487 | osc 0.0000 | val_bpb 1.100* | zeta 0.997 w0 0.705 | coeffs [-0. -0. -0.  0.  0.  0. -0. -0.] | 59,065 tok/s | 38834.5s (eta 13315s)
step 140200/188000 | lr 1.47e-04 | loss 0.8160 | ce 0.8159 | pde 0.00000 | thermo 0.00189 | quant 0.01482 | osc 0.0000 | val_bpb 1.100 | zeta 0.997 w0 0.705 | coeffs [ 0.  0.  0.  0.  0. -0. -0.  0.] | 59,065 tok/s | 38890.1s (eta 13259s)
step 140400/188000 | lr 1.46e-04 | loss 0.7627 | ce 0.7626 | pde 0.00000 | thermo 0.00197 | quant 0.01481 | osc 0.0001 | val_bpb 1.099* | zeta 0.996 w0 0.705 | coeffs [-0.  0. -0.  0. -0. -0.  0.  0.] | 59,065 tok/s | 38945.3s (eta 13204s)
step 140600/188000 | lr 1.45e-04 | loss 0.7061 | ce 0.7060 | pde 0.00000 | thermo 0.00202 | quant 0.01490 | osc 0.0000 | val_bpb 1.099* | zeta 0.996 w0 0.706 | coeffs [-0. -0. -0. -0. -0. -0. -0.  0.] | 59,065 tok/s | 39000.9s (eta 13148s)
step 140800/188000 | lr 1.44e-04 | loss 0.8218 | ce 0.8217 | pde 0.00000 | thermo 0.00202 | quant 0.01483 | osc 0.0000 | val_bpb 1.097* | zeta 0.996 w0 0.706 | coeffs [-0. -0.  0.  0. -0.  0. -0. -0.] | 59,065 tok/s | 39056.5s (eta 13093s)
step 141000/188000 | lr 1.43e-04 | loss 0.7161 | ce 0.7159 | pde 0.00000 | thermo 0.00186 | quant 0.01484 | osc 0.0000 | val_bpb 1.098 | zeta 0.996 w0 0.706 | coeffs [ 0.  0.  0. -0. -0. -0. -0.  0.] | 59,065 tok/s | 39112.1s (eta 13037s)
step 141200/188000 | lr 1.42e-04 | loss 0.7835 | ce 0.7834 | pde 0.00000 | thermo 0.00187 | quant 0.01481 | osc 0.0000 | val_bpb 1.098 | zeta 0.996 w0 0.706 | coeffs [-0. -0. -0.  0.  0. -0. -0. -0.] | 59,065 tok/s | 39167.4s (eta 12982s)
step 141400/188000 | lr 1.41e-04 | loss 0.7005 | ce 0.7004 | pde 0.00000 | thermo 0.00195 | quant 0.01485 | osc 0.0000 | val_bpb 1.099 | zeta 0.996 w0 0.706 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 59,065 tok/s | 39222.7s (eta 12926s)
step 141600/188000 | lr 1.39e-04 | loss 0.7443 | ce 0.7442 | pde 0.00000 | thermo 0.00189 | quant 0.01482 | osc 0.0000 | val_bpb 1.098 | zeta 0.996 w0 0.706 | coeffs [-0.  0.  0.  0. -0.  0.  0.  0.] | 59,065 tok/s | 39278.0s (eta 12871s)
step 141800/188000 | lr 1.38e-04 | loss 0.7265 | ce 0.7263 | pde 0.00000 | thermo 0.00216 | quant 0.01486 | osc 0.0000 | val_bpb 1.097 | zeta 0.996 w0 0.706 | coeffs [-0. -0.  0.  0.  0.  0.  0.  0.] | 59,066 tok/s | 39333.3s (eta 12815s)
step 142000/188000 | lr 1.37e-04 | loss 0.8286 | ce 0.8285 | pde 0.00000 | thermo 0.00214 | quant 0.01483 | osc 0.0000 | val_bpb 1.098 | zeta 0.996 w0 0.706 | coeffs [-0. -0.  0. -0. -0.  0.  0. -0.] | 59,066 tok/s | 39388.6s (eta 12760s)
step 142200/188000 | lr 1.36e-04 | loss 0.7145 | ce 0.7143 | pde 0.00000 | thermo 0.00211 | quant 0.01487 | osc 0.0000 | val_bpb 1.098 | zeta 0.996 w0 0.706 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 59,066 tok/s | 39443.9s (eta 12704s)
step 142400/188000 | lr 1.35e-04 | loss 0.7570 | ce 0.7568 | pde 0.00000 | thermo 0.00213 | quant 0.01485 | osc 0.0000 | val_bpb 1.096* | zeta 0.996 w0 0.706 | coeffs [-0.  0. -0. -0.  0.  0.  0. -0.] | 59,067 tok/s | 39499.2s (eta 12649s)
step 142600/188000 | lr 1.34e-04 | loss 0.8134 | ce 0.8133 | pde 0.00000 | thermo 0.00193 | quant 0.01483 | osc 0.0000 | val_bpb 1.097 | zeta 0.996 w0 0.706 | coeffs [-0.  0. -0.  0.  0.  0.  0. -0.] | 59,066 tok/s | 39554.8s (eta 12593s)
step 142800/188000 | lr 1.33e-04 | loss 0.7342 | ce 0.7341 | pde 0.00000 | thermo 0.00201 | quant 0.01486 | osc 0.0000 | val_bpb 1.095* | zeta 0.996 w0 0.706 | coeffs [ 0. -0. -0.  0. -0. -0. -0.  0.] | 59,067 tok/s | 39610.1s (eta 12538s)
step 143000/188000 | lr 1.32e-04 | loss 0.8001 | ce 0.7999 | pde 0.00000 | thermo 0.00204 | quant 0.01488 | osc 0.0000 | val_bpb 1.096 | zeta 0.996 w0 0.706 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 59,066 tok/s | 39665.7s (eta 12482s)
step 143200/188000 | lr 1.31e-04 | loss 0.7900 | ce 0.7899 | pde 0.00000 | thermo 0.00179 | quant 0.01484 | osc 0.0000 | val_bpb 1.094* | zeta 0.996 w0 0.706 | coeffs [-0. -0.  0. -0. -0. -0.  0.  0.] | 59,067 tok/s | 39721.0s (eta 12427s)
step 143400/188000 | lr 1.29e-04 | loss 0.8032 | ce 0.8031 | pde 0.00000 | thermo 0.00187 | quant 0.01483 | osc 0.0000 | val_bpb 1.094* | zeta 0.996 w0 0.706 | coeffs [-0. -0. -0.  0. -0.  0. -0.  0.] | 59,067 tok/s | 39776.5s (eta 12371s)
step 143600/188000 | lr 1.28e-04 | loss 0.7246 | ce 0.7245 | pde 0.00000 | thermo 0.00187 | quant 0.01484 | osc 0.0000 | val_bpb 1.095 | zeta 0.996 w0 0.706 | coeffs [ 0.  0.  0.  0.  0. -0.  0.  0.] | 59,066 tok/s | 39832.1s (eta 12316s)
step 143800/188000 | lr 1.27e-04 | loss 0.8116 | ce 0.8114 | pde 0.00000 | thermo 0.00187 | quant 0.01483 | osc 0.0000 | val_bpb 1.094 | zeta 0.996 w0 0.706 | coeffs [ 0. -0.  0.  0. -0.  0. -0. -0.] | 59,067 tok/s | 39887.4s (eta 12260s)
step 144000/188000 | lr 1.26e-04 | loss 0.7964 | ce 0.7963 | pde 0.00000 | thermo 0.00182 | quant 0.01483 | osc 0.0000 | val_bpb 1.094 | zeta 0.996 w0 0.706 | coeffs [ 0.  0. -0.  0. -0. -0. -0. -0.] | 59,067 tok/s | 39942.7s (eta 12205s)
step 144200/188000 | lr 1.25e-04 | loss 0.7896 | ce 0.7895 | pde 0.00000 | thermo 0.00187 | quant 0.01482 | osc 0.0000 | val_bpb 1.094* | zeta 0.996 w0 0.706 | coeffs [ 0.  0. -0. -0. -0. -0.  0.  0.] | 59,067 tok/s | 39998.0s (eta 12149s)
step 144400/188000 | lr 1.24e-04 | loss 0.7713 | ce 0.7712 | pde 0.00000 | thermo 0.00199 | quant 0.01482 | osc 0.0000 | val_bpb 1.095 | zeta 0.997 w0 0.706 | coeffs [ 0.  0.  0. -0.  0.  0.  0. -0.] | 59,067 tok/s | 40053.5s (eta 12094s)
step 144600/188000 | lr 1.23e-04 | loss 0.6873 | ce 0.6871 | pde 0.00000 | thermo 0.00193 | quant 0.01483 | osc 0.0000 | val_bpb 1.095 | zeta 0.997 w0 0.706 | coeffs [ 0.  0. -0.  0. -0. -0. -0.  0.] | 59,067 tok/s | 40108.8s (eta 12038s)
step 144800/188000 | lr 1.22e-04 | loss 0.7282 | ce 0.7281 | pde 0.00000 | thermo 0.00210 | quant 0.01480 | osc 0.0000 | val_bpb 1.095 | zeta 0.997 w0 0.706 | coeffs [-0. -0. -0.  0. -0. -0. -0. -0.] | 59,068 tok/s | 40164.1s (eta 11983s)
step 145000/188000 | lr 1.21e-04 | loss 0.7110 | ce 0.7109 | pde 0.00000 | thermo 0.00201 | quant 0.01489 | osc 0.0000 | val_bpb 1.093* | zeta 0.997 w0 0.706 | coeffs [ 0. -0.  0. -0. -0.  0.  0.  0.] | 59,068 tok/s | 40219.4s (eta 11927s)
step 145200/188000 | lr 1.20e-04 | loss 0.7169 | ce 0.7168 | pde 0.00000 | thermo 0.00204 | quant 0.01484 | osc 0.0000 | val_bpb 1.093 | zeta 0.997 w0 0.706 | coeffs [ 0. -0.  0. -0.  0.  0.  0.  0.] | 59,068 tok/s | 40275.0s (eta 11872s)
step 145400/188000 | lr 1.19e-04 | loss 0.8409 | ce 0.8408 | pde 0.00000 | thermo 0.00200 | quant 0.01482 | osc 0.0000 | val_bpb 1.093 | zeta 0.996 w0 0.706 | coeffs [ 0. -0. -0.  0. -0. -0.  0. -0.] | 59,068 tok/s | 40330.3s (eta 11816s)
step 145600/188000 | lr 1.18e-04 | loss 0.7217 | ce 0.7215 | pde 0.00000 | thermo 0.00187 | quant 0.01482 | osc 0.0000 | val_bpb 1.092* | zeta 0.997 w0 0.706 | coeffs [-0. -0. -0.  0. -0.  0. -0. -0.] | 59,068 tok/s | 40385.6s (eta 11761s)
step 145800/188000 | lr 1.17e-04 | loss 0.7999 | ce 0.7998 | pde 0.00000 | thermo 0.00206 | quant 0.01481 | osc 0.0000 | val_bpb 1.092 | zeta 0.997 w0 0.706 | coeffs [ 0.  0.  0. -0. -0.  0.  0.  0.] | 59,068 tok/s | 40441.3s (eta 11705s)
step 146000/188000 | lr 1.16e-04 | loss 0.8288 | ce 0.8286 | pde 0.00000 | thermo 0.00212 | quant 0.01481 | osc 0.0000 | val_bpb 1.093 | zeta 0.997 w0 0.706 | coeffs [-0. -0.  0.  0. -0.  0.  0. -0.] | 59,068 tok/s | 40496.6s (eta 11650s)
step 146200/188000 | lr 1.15e-04 | loss 0.7360 | ce 0.7358 | pde 0.00000 | thermo 0.00196 | quant 0.01483 | osc 0.0000 | val_bpb 1.091* | zeta 0.997 w0 0.706 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 59,069 tok/s | 40551.8s (eta 11594s)
step 146400/188000 | lr 1.14e-04 | loss 0.7117 | ce 0.7115 | pde 0.00000 | thermo 0.00207 | quant 0.01483 | osc 0.0000 | val_bpb 1.091 | zeta 0.997 w0 0.706 | coeffs [-0. -0. -0.  0.  0.  0. -0.  0.] | 59,068 tok/s | 40607.4s (eta 11539s)
step 146600/188000 | lr 1.12e-04 | loss 0.6764 | ce 0.6763 | pde 0.00000 | thermo 0.00201 | quant 0.01485 | osc 0.0000 | val_bpb 1.091* | zeta 0.996 w0 0.707 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 59,069 tok/s | 40662.7s (eta 11483s)
step 146800/188000 | lr 1.11e-04 | loss 0.8352 | ce 0.8350 | pde 0.00000 | thermo 0.00195 | quant 0.01483 | osc 0.0000 | val_bpb 1.091 | zeta 0.996 w0 0.707 | coeffs [-0. -0. -0.  0.  0.  0.  0. -0.] | 59,069 tok/s | 40718.3s (eta 11428s)
step 147000/188000 | lr 1.10e-04 | loss 0.7375 | ce 0.7374 | pde 0.00000 | thermo 0.00218 | quant 0.01482 | osc 0.0000 | val_bpb 1.090* | zeta 0.997 w0 0.706 | coeffs [-0.  0.  0.  0.  0. -0.  0. -0.] | 59,069 tok/s | 40773.6s (eta 11372s)
step 147200/188000 | lr 1.09e-04 | loss 0.7381 | ce 0.7380 | pde 0.00000 | thermo 0.00189 | quant 0.01480 | osc 0.0000 | val_bpb 1.091 | zeta 0.997 w0 0.707 | coeffs [-0. -0.  0. -0. -0.  0.  0.  0.] | 59,069 tok/s | 40829.2s (eta 11317s)
step 147400/188000 | lr 1.08e-04 | loss 0.7761 | ce 0.7759 | pde 0.00000 | thermo 0.00213 | quant 0.01483 | osc 0.0000 | val_bpb 1.090* | zeta 0.997 w0 0.707 | coeffs [-0. -0. -0.  0. -0. -0. -0.  0.] | 59,069 tok/s | 40884.4s (eta 11261s)
step 147600/188000 | lr 1.07e-04 | loss 0.7126 | ce 0.7125 | pde 0.00000 | thermo 0.00195 | quant 0.01482 | osc 0.0000 | val_bpb 1.090* | zeta 0.997 w0 0.706 | coeffs [-0. -0. -0.  0.  0.  0. -0. -0.] | 59,069 tok/s | 40940.0s (eta 11206s)
step 147800/188000 | lr 1.06e-04 | loss 0.8059 | ce 0.8058 | pde 0.00000 | thermo 0.00171 | quant 0.01481 | osc 0.0000 | val_bpb 1.090 | zeta 0.997 w0 0.706 | coeffs [-0.  0. -0.  0. -0.  0. -0.  0.] | 59,069 tok/s | 40995.6s (eta 11150s)
step 148000/188000 | lr 1.05e-04 | loss 0.7481 | ce 0.7479 | pde 0.00000 | thermo 0.00183 | quant 0.01484 | osc 0.0000 | val_bpb 1.090* | zeta 0.997 w0 0.706 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 59,069 tok/s | 41050.9s (eta 11095s)
step 148200/188000 | lr 1.04e-04 | loss 0.7931 | ce 0.7929 | pde 0.00000 | thermo 0.00216 | quant 0.01481 | osc 0.0000 | val_bpb 1.091 | zeta 0.997 w0 0.706 | coeffs [ 0.  0.  0. -0. -0. -0.  0. -0.] | 59,069 tok/s | 41106.5s (eta 11039s)
step 148400/188000 | lr 1.03e-04 | loss 0.7324 | ce 0.7322 | pde 0.00000 | thermo 0.00199 | quant 0.01484 | osc 0.0000 | val_bpb 1.090 | zeta 0.997 w0 0.707 | coeffs [ 0.  0.  0.  0.  0. -0.  0. -0.] | 59,069 tok/s | 41161.8s (eta 10984s)
step 148600/188000 | lr 1.02e-04 | loss 0.6949 | ce 0.6947 | pde 0.00000 | thermo 0.00197 | quant 0.01488 | osc 0.0000 | val_bpb 1.090 | zeta 0.997 w0 0.707 | coeffs [ 0. -0. -0. -0.  0. -0. -0. -0.] | 59,069 tok/s | 41217.1s (eta 10928s)
step 148800/188000 | lr 1.01e-04 | loss 0.6702 | ce 0.6700 | pde 0.00000 | thermo 0.00174 | quant 0.01483 | osc 0.0000 | val_bpb 1.089* | zeta 0.997 w0 0.707 | coeffs [-0. -0.  0.  0.  0.  0.  0. -0.] | 59,069 tok/s | 41272.4s (eta 10873s)
step 149000/188000 | lr 1.00e-04 | loss 0.7745 | ce 0.7743 | pde 0.00000 | thermo 0.00186 | quant 0.01482 | osc 0.0000 | val_bpb 1.089* | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 59,069 tok/s | 41328.0s (eta 10817s)
step 149200/188000 | lr 9.94e-05 | loss 0.7460 | ce 0.7459 | pde 0.00000 | thermo 0.00205 | quant 0.01485 | osc 0.0000 | val_bpb 1.089* | zeta 0.997 w0 0.707 | coeffs [ 0. -0. -0. -0.  0. -0. -0. -0.] | 59,069 tok/s | 41383.6s (eta 10762s)
step 149400/188000 | lr 9.84e-05 | loss 0.7704 | ce 0.7702 | pde 0.00000 | thermo 0.00204 | quant 0.01486 | osc 0.0000 | val_bpb 1.089* | zeta 0.997 w0 0.707 | coeffs [-0. -0. -0. -0. -0. -0.  0. -0.] | 59,069 tok/s | 41439.1s (eta 10706s)
step 149600/188000 | lr 9.74e-05 | loss 0.7843 | ce 0.7842 | pde 0.00000 | thermo 0.00201 | quant 0.01484 | osc 0.0000 | val_bpb 1.088* | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0. -0.  0.  0.  0.  0.] | 59,069 tok/s | 41494.7s (eta 10651s)
step 149800/188000 | lr 9.65e-05 | loss 0.7881 | ce 0.7880 | pde 0.00000 | thermo 0.00193 | quant 0.01481 | osc 0.0000 | val_bpb 1.088* | zeta 0.997 w0 0.707 | coeffs [-0. -0. -0.  0.  0.  0. -0. -0.] | 59,069 tok/s | 41550.3s (eta 10596s)
step 150000/188000 | lr 9.55e-05 | loss 0.7158 | ce 0.7156 | pde 0.00000 | thermo 0.00206 | quant 0.01480 | osc 0.0000 | val_bpb 1.087* | zeta 0.997 w0 0.707 | coeffs [-0.  0. -0.  0. -0. -0.  0. -0.] | 59,069 tok/s | 41605.9s (eta 10540s)
step 150200/188000 | lr 9.45e-05 | loss 0.7092 | ce 0.7091 | pde 0.00000 | thermo 0.00199 | quant 0.01480 | osc 0.0000 | val_bpb 1.089 | zeta 0.997 w0 0.707 | coeffs [ 0.  0.  0. -0.  0. -0.  0. -0.] | 59,068 tok/s | 41661.5s (eta 10485s)
step 150400/188000 | lr 9.36e-05 | loss 0.7448 | ce 0.7447 | pde 0.00000 | thermo 0.00198 | quant 0.01488 | osc 0.0000 | val_bpb 1.087 | zeta 0.997 w0 0.707 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 59,069 tok/s | 41716.8s (eta 10429s)
step 150600/188000 | lr 9.26e-05 | loss 0.7353 | ce 0.7351 | pde 0.00000 | thermo 0.00183 | quant 0.01486 | osc 0.0000 | val_bpb 1.088 | zeta 0.997 w0 0.707 | coeffs [ 0.  0. -0.  0. -0. -0.  0.  0.] | 59,069 tok/s | 41772.1s (eta 10374s)
step 150800/188000 | lr 9.17e-05 | loss 0.8073 | ce 0.8072 | pde 0.00000 | thermo 0.00191 | quant 0.01481 | osc 0.0000 | val_bpb 1.087* | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0.  0.  0. -0.  0. -0.] | 59,069 tok/s | 41827.4s (eta 10318s)
step 151000/188000 | lr 9.07e-05 | loss 0.7211 | ce 0.7210 | pde 0.00000 | thermo 0.00208 | quant 0.01483 | osc 0.0000 | val_bpb 1.087* | zeta 0.997 w0 0.707 | coeffs [-0. -0.  0. -0. -0. -0. -0. -0.] | 59,069 tok/s | 41883.0s (eta 10263s)
step 151200/188000 | lr 8.98e-05 | loss 0.8087 | ce 0.8085 | pde 0.00000 | thermo 0.00196 | quant 0.01486 | osc 0.0000 | val_bpb 1.087 | zeta 0.997 w0 0.707 | coeffs [ 0. -0.  0. -0. -0.  0. -0. -0.] | 59,069 tok/s | 41938.6s (eta 10207s)
step 151400/188000 | lr 8.89e-05 | loss 0.7443 | ce 0.7442 | pde 0.00000 | thermo 0.00188 | quant 0.01485 | osc 0.0000 | val_bpb 1.086* | zeta 0.997 w0 0.707 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 59,069 tok/s | 41993.9s (eta 10152s)
step 151600/188000 | lr 8.79e-05 | loss 0.7932 | ce 0.7931 | pde 0.00000 | thermo 0.00188 | quant 0.01483 | osc 0.0000 | val_bpb 1.087 | zeta 0.997 w0 0.707 | coeffs [-0. -0.  0.  0. -0. -0. -0. -0.] | 59,069 tok/s | 42049.5s (eta 10096s)
step 151800/188000 | lr 8.70e-05 | loss 0.6390 | ce 0.6388 | pde 0.00000 | thermo 0.00185 | quant 0.01479 | osc 0.0000 | val_bpb 1.086* | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0.  0.  0. -0.  0.  0.] | 59,069 tok/s | 42104.8s (eta 10041s)
step 152000/188000 | lr 8.61e-05 | loss 0.7621 | ce 0.7620 | pde 0.00000 | thermo 0.00193 | quant 0.01481 | osc 0.0000 | val_bpb 1.085* | zeta 0.997 w0 0.707 | coeffs [ 0.  0. -0. -0. -0. -0. -0. -0.] | 59,069 tok/s | 42160.4s (eta 9985s)
step 152200/188000 | lr 8.52e-05 | loss 0.6773 | ce 0.6772 | pde 0.00000 | thermo 0.00187 | quant 0.01483 | osc 0.0000 | val_bpb 1.085* | zeta 0.997 w0 0.707 | coeffs [ 0.  0.  0. -0.  0. -0.  0.  0.] | 59,069 tok/s | 42216.0s (eta 9930s)
step 152400/188000 | lr 8.42e-05 | loss 0.7108 | ce 0.7107 | pde 0.00000 | thermo 0.00200 | quant 0.01484 | osc 0.0000 | val_bpb 1.085 | zeta 0.997 w0 0.707 | coeffs [-0. -0.  0.  0.  0.  0.  0.  0.] | 59,068 tok/s | 42271.6s (eta 9874s)
step 152600/188000 | lr 8.33e-05 | loss 0.7765 | ce 0.7763 | pde 0.00000 | thermo 0.00191 | quant 0.01483 | osc 0.0000 | val_bpb 1.086 | zeta 0.997 w0 0.707 | coeffs [ 0.  0. -0.  0.  0. -0. -0. -0.] | 59,069 tok/s | 42326.9s (eta 9819s)
step 152800/188000 | lr 8.24e-05 | loss 0.6782 | ce 0.6781 | pde 0.00000 | thermo 0.00191 | quant 0.01480 | osc 0.0000 | val_bpb 1.084* | zeta 0.997 w0 0.707 | coeffs [ 0. -0.  0.  0.  0. -0. -0.  0.] | 59,069 tok/s | 42382.2s (eta 9763s)
step 153000/188000 | lr 8.15e-05 | loss 0.7141 | ce 0.7139 | pde 0.00000 | thermo 0.00186 | quant 0.01488 | osc 0.0000 | val_bpb 1.086 | zeta 0.997 w0 0.707 | coeffs [ 0. -0.  0. -0.  0. -0.  0.  0.] | 59,069 tok/s | 42437.8s (eta 9708s)
step 153200/188000 | lr 8.06e-05 | loss 0.7186 | ce 0.7185 | pde 0.00000 | thermo 0.00189 | quant 0.01485 | osc 0.0000 | val_bpb 1.086 | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0. -0.  0. -0.  0. -0.] | 59,069 tok/s | 42493.1s (eta 9652s)
step 153400/188000 | lr 7.97e-05 | loss 0.7303 | ce 0.7301 | pde 0.00000 | thermo 0.00217 | quant 0.01485 | osc 0.0000 | val_bpb 1.085 | zeta 0.997 w0 0.707 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 59,069 tok/s | 42548.4s (eta 9597s)
step 153600/188000 | lr 7.89e-05 | loss 0.7028 | ce 0.7026 | pde 0.00000 | thermo 0.00216 | quant 0.01485 | osc 0.0000 | val_bpb 1.085 | zeta 0.997 w0 0.707 | coeffs [ 0. -0. -0.  0. -0.  0. -0. -0.] | 59,070 tok/s | 42603.7s (eta 9541s)
step 153800/188000 | lr 7.80e-05 | loss 0.7865 | ce 0.7864 | pde 0.00000 | thermo 0.00192 | quant 0.01483 | osc 0.0000 | val_bpb 1.085 | zeta 0.997 w0 0.707 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 59,070 tok/s | 42659.0s (eta 9486s)
step 154000/188000 | lr 7.71e-05 | loss 0.7937 | ce 0.7936 | pde 0.00000 | thermo 0.00198 | quant 0.01486 | osc 0.0000 | val_bpb 1.084* | zeta 0.997 w0 0.707 | coeffs [-0. -0.  0. -0.  0. -0.  0.  0.] | 59,070 tok/s | 42714.3s (eta 9430s)
step 154200/188000 | lr 7.62e-05 | loss 0.6820 | ce 0.6819 | pde 0.00000 | thermo 0.00192 | quant 0.01484 | osc 0.0000 | val_bpb 1.084* | zeta 0.997 w0 0.707 | coeffs [ 0.  0. -0. -0.  0.  0. -0. -0.] | 59,070 tok/s | 42769.9s (eta 9375s)
step 154400/188000 | lr 7.53e-05 | loss 0.6975 | ce 0.6973 | pde 0.00000 | thermo 0.00185 | quant 0.01480 | osc 0.0000 | val_bpb 1.084 | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 59,070 tok/s | 42825.4s (eta 9320s)
step 154600/188000 | lr 7.45e-05 | loss 0.8017 | ce 0.8016 | pde 0.00000 | thermo 0.00213 | quant 0.01486 | osc 0.0000 | val_bpb 1.084 | zeta 0.997 w0 0.707 | coeffs [ 0. -0. -0. -0.  0.  0. -0. -0.] | 59,070 tok/s | 42880.8s (eta 9264s)
step 154800/188000 | lr 7.36e-05 | loss 0.6982 | ce 0.6981 | pde 0.00000 | thermo 0.00193 | quant 0.01487 | osc 0.0000 | val_bpb 1.083* | zeta 0.997 w0 0.707 | coeffs [ 0. -0. -0.  0. -0. -0. -0.  0.] | 59,070 tok/s | 42936.0s (eta 9209s)
step 155000/188000 | lr 7.28e-05 | loss 0.7006 | ce 0.7004 | pde 0.00000 | thermo 0.00190 | quant 0.01485 | osc 0.0000 | val_bpb 1.083* | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0.  0.  0. -0. -0.  0.] | 59,070 tok/s | 42991.7s (eta 9153s)
step 155200/188000 | lr 7.19e-05 | loss 0.7279 | ce 0.7278 | pde 0.00000 | thermo 0.00195 | quant 0.01485 | osc 0.0000 | val_bpb 1.082* | zeta 0.997 w0 0.707 | coeffs [-0.  0.  0. -0. -0.  0. -0. -0.] | 59,070 tok/s | 43047.2s (eta 9098s)
step 155400/188000 | lr 7.11e-05 | loss 0.7078 | ce 0.7076 | pde 0.00000 | thermo 0.00192 | quant 0.01483 | osc 0.0000 | val_bpb 1.083 | zeta 0.997 w0 0.707 | coeffs [-0.  0. -0.  0. -0. -0.  0. -0.] | 59,070 tok/s | 43102.9s (eta 9042s)
step 155600/188000 | lr 7.02e-05 | loss 0.7846 | ce 0.7845 | pde 0.00000 | thermo 0.00199 | quant 0.01483 | osc 0.0000 | val_bpb 1.083 | zeta 0.997 w0 0.708 | coeffs [-0.  0.  0. -0. -0. -0. -0.  0.] | 59,070 tok/s | 43158.2s (eta 8987s)
step 155800/188000 | lr 6.94e-05 | loss 0.6724 | ce 0.6723 | pde 0.00000 | thermo 0.00203 | quant 0.01484 | osc 0.0000 | val_bpb 1.083 | zeta 0.997 w0 0.708 | coeffs [-0.  0.  0. -0.  0. -0. -0. -0.] | 59,070 tok/s | 43213.5s (eta 8931s)
step 156000/188000 | lr 6.86e-05 | loss 0.7041 | ce 0.7039 | pde 0.00000 | thermo 0.00196 | quant 0.01485 | osc 0.0000 | val_bpb 1.082* | zeta 0.997 w0 0.708 | coeffs [ 0. -0.  0.  0. -0. -0.  0. -0.] | 59,070 tok/s | 43268.8s (eta 8876s)
step 156200/188000 | lr 6.77e-05 | loss 0.6615 | ce 0.6613 | pde 0.00000 | thermo 0.00196 | quant 0.01488 | osc 0.0000 | val_bpb 1.081* | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0. -0.  0.  0.  0.  0.] | 59,070 tok/s | 43324.4s (eta 8820s)
step 156400/188000 | lr 6.69e-05 | loss 0.6876 | ce 0.6875 | pde 0.00000 | thermo 0.00173 | quant 0.01477 | osc 0.0000 | val_bpb 1.081* | zeta 0.997 w0 0.708 | coeffs [ 0.  0. -0.  0.  0. -0.  0. -0.] | 59,070 tok/s | 43380.0s (eta 8765s)
step 156600/188000 | lr 6.61e-05 | loss 0.7464 | ce 0.7462 | pde 0.00000 | thermo 0.00177 | quant 0.01483 | osc 0.0000 | val_bpb 1.082 | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0. -0. -0. -0.  0. -0.] | 59,070 tok/s | 43435.6s (eta 8709s)
step 156800/188000 | lr 6.53e-05 | loss 0.6754 | ce 0.6752 | pde 0.00000 | thermo 0.00207 | quant 0.01486 | osc 0.0000 | val_bpb 1.081 | zeta 0.997 w0 0.708 | coeffs [-0.  0.  0.  0. -0.  0. -0. -0.] | 59,070 tok/s | 43490.8s (eta 8654s)
step 157000/188000 | lr 6.45e-05 | loss 0.7268 | ce 0.7267 | pde 0.00000 | thermo 0.00206 | quant 0.01486 | osc 0.0000 | val_bpb 1.081* | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0. -0. -0. -0.  0. -0.] | 59,070 tok/s | 43546.1s (eta 8598s)
step 157200/188000 | lr 6.36e-05 | loss 0.7025 | ce 0.7024 | pde 0.00000 | thermo 0.00207 | quant 0.01487 | osc 0.0000 | val_bpb 1.081 | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0.  0.  0. -0.  0.  0.] | 59,070 tok/s | 43601.7s (eta 8543s)
step 157400/188000 | lr 6.28e-05 | loss 0.6540 | ce 0.6539 | pde 0.00000 | thermo 0.00196 | quant 0.01484 | osc 0.0000 | val_bpb 1.080* | zeta 0.997 w0 0.708 | coeffs [-0. -0.  0. -0. -0.  0. -0. -0.] | 59,071 tok/s | 43657.0s (eta 8487s)
step 157600/188000 | lr 6.20e-05 | loss 0.7512 | ce 0.7511 | pde 0.00000 | thermo 0.00192 | quant 0.01482 | osc 0.0000 | val_bpb 1.080* | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0. -0. -0.  0. -0. -0.] | 59,070 tok/s | 43712.6s (eta 8432s)
step 157800/188000 | lr 6.13e-05 | loss 0.7290 | ce 0.7288 | pde 0.00000 | thermo 0.00170 | quant 0.01481 | osc 0.0000 | val_bpb 1.081 | zeta 0.997 w0 0.708 | coeffs [ 0. -0.  0. -0. -0. -0.  0.  0.] | 59,070 tok/s | 43768.2s (eta 8376s)
step 158000/188000 | lr 6.05e-05 | loss 0.7102 | ce 0.7101 | pde 0.00000 | thermo 0.00208 | quant 0.01487 | osc 0.0000 | val_bpb 1.080* | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0.  0. -0. -0. -0. -0.] | 59,070 tok/s | 43823.5s (eta 8321s)
step 158200/188000 | lr 5.97e-05 | loss 0.7561 | ce 0.7560 | pde 0.00000 | thermo 0.00208 | quant 0.01482 | osc 0.0000 | val_bpb 1.081 | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 59,070 tok/s | 43879.1s (eta 8265s)
step 158400/188000 | lr 5.89e-05 | loss 0.7563 | ce 0.7562 | pde 0.00000 | thermo 0.00179 | quant 0.01486 | osc 0.0000 | val_bpb 1.080 | zeta 0.997 w0 0.708 | coeffs [-0. -0.  0. -0.  0.  0. -0. -0.] | 59,071 tok/s | 43934.4s (eta 8210s)
step 158600/188000 | lr 5.81e-05 | loss 0.7375 | ce 0.7374 | pde 0.00000 | thermo 0.00209 | quant 0.01481 | osc 0.0000 | val_bpb 1.080 | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0.  0.  0.  0. -0.  0.] | 59,071 tok/s | 43989.7s (eta 8154s)
step 158800/188000 | lr 5.74e-05 | loss 0.7846 | ce 0.7845 | pde 0.00000 | thermo 0.00192 | quant 0.01484 | osc 0.0000 | val_bpb 1.079* | zeta 0.997 w0 0.708 | coeffs [ 0.  0. -0. -0. -0. -0. -0.  0.] | 59,071 tok/s | 44045.0s (eta 8099s)
step 159000/188000 | lr 5.66e-05 | loss 0.7516 | ce 0.7515 | pde 0.00000 | thermo 0.00188 | quant 0.01481 | osc 0.0000 | val_bpb 1.080 | zeta 0.997 w0 0.708 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,071 tok/s | 44100.5s (eta 8043s)
step 159200/188000 | lr 5.58e-05 | loss 0.7771 | ce 0.7769 | pde 0.00000 | thermo 0.00207 | quant 0.01480 | osc 0.0000 | val_bpb 1.080 | zeta 0.997 w0 0.708 | coeffs [ 0.  0. -0. -0.  0.  0.  0. -0.] | 59,071 tok/s | 44155.9s (eta 7988s)
step 159400/188000 | lr 5.51e-05 | loss 0.6557 | ce 0.6555 | pde 0.00000 | thermo 0.00220 | quant 0.01498 | osc 0.0000 | val_bpb 1.080 | zeta 0.997 w0 0.708 | coeffs [ 0. -0.  0. -0. -0.  0.  0. -0.] | 59,071 tok/s | 44211.1s (eta 7932s)
step 159600/188000 | lr 5.43e-05 | loss 0.6804 | ce 0.6802 | pde 0.00000 | thermo 0.00212 | quant 0.01489 | osc 0.0000 | val_bpb 1.079* | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0. -0. -0.  0. -0. -0.] | 59,072 tok/s | 44266.4s (eta 7877s)
step 159800/188000 | lr 5.36e-05 | loss 0.7820 | ce 0.7819 | pde 0.00000 | thermo 0.00199 | quant 0.01487 | osc 0.0000 | val_bpb 1.079* | zeta 0.997 w0 0.708 | coeffs [ 0. -0.  0.  0. -0.  0.  0.  0.] | 59,071 tok/s | 44322.0s (eta 7822s)
step 160000/188000 | lr 5.28e-05 | loss 0.7004 | ce 0.7003 | pde 0.00000 | thermo 0.00188 | quant 0.01484 | osc 0.0000 | val_bpb 1.079 | zeta 0.997 w0 0.708 | coeffs [ 0. -0.  0. -0.  0.  0. -0.  0.] | 59,071 tok/s | 44377.6s (eta 7766s)
step 160200/188000 | lr 5.21e-05 | loss 0.7081 | ce 0.7080 | pde 0.00000 | thermo 0.00188 | quant 0.01487 | osc 0.0000 | val_bpb 1.078* | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0.  0.  0. -0.  0. -0.] | 59,071 tok/s | 44432.9s (eta 7711s)
step 160400/188000 | lr 5.14e-05 | loss 0.7179 | ce 0.7178 | pde 0.00000 | thermo 0.00197 | quant 0.01484 | osc 0.0000 | val_bpb 1.078* | zeta 0.997 w0 0.708 | coeffs [ 0. -0. -0. -0.  0. -0. -0.  0.] | 59,071 tok/s | 44488.5s (eta 7655s)
step 160600/188000 | lr 5.07e-05 | loss 0.6379 | ce 0.6378 | pde 0.00000 | thermo 0.00176 | quant 0.01482 | osc 0.0000 | val_bpb 1.078* | zeta 0.997 w0 0.708 | coeffs [0. 0. 0. 0. 0. 0. 0. 0.] | 59,071 tok/s | 44544.1s (eta 7600s)
step 160800/188000 | lr 4.99e-05 | loss 0.7653 | ce 0.7652 | pde 0.00000 | thermo 0.00215 | quant 0.01488 | osc 0.0000 | val_bpb 1.078 | zeta 0.997 w0 0.708 | coeffs [ 0. -0. -0.  0. -0. -0. -0. -0.] | 59,071 tok/s | 44599.6s (eta 7544s)
step 161000/188000 | lr 4.92e-05 | loss 0.6871 | ce 0.6869 | pde 0.00000 | thermo 0.00198 | quant 0.01480 | osc 0.0000 | val_bpb 1.078 | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0. -0.  0.  0.  0. -0.] | 59,071 tok/s | 44655.0s (eta 7489s)
step 161200/188000 | lr 4.85e-05 | loss 0.7294 | ce 0.7293 | pde 0.00000 | thermo 0.00211 | quant 0.01483 | osc 0.0000 | val_bpb 1.078* | zeta 0.997 w0 0.708 | coeffs [-0. -0.  0.  0. -0. -0.  0. -0.] | 59,072 tok/s | 44710.2s (eta 7433s)
step 161400/188000 | lr 4.78e-05 | loss 0.7638 | ce 0.7636 | pde 0.00000 | thermo 0.00183 | quant 0.01484 | osc 0.0000 | val_bpb 1.078 | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0.  0.  0. -0.  0.  0.] | 59,071 tok/s | 44765.8s (eta 7378s)
step 161600/188000 | lr 4.71e-05 | loss 0.7483 | ce 0.7481 | pde 0.00000 | thermo 0.00176 | quant 0.01487 | osc 0.0000 | val_bpb 1.077* | zeta 0.997 w0 0.708 | coeffs [ 0.  0. -0.  0. -0.  0.  0. -0.] | 59,072 tok/s | 44821.1s (eta 7322s)
step 161800/188000 | lr 4.64e-05 | loss 0.7485 | ce 0.7484 | pde 0.00000 | thermo 0.00198 | quant 0.01483 | osc 0.0000 | val_bpb 1.077* | zeta 0.997 w0 0.708 | coeffs [-0.  0. -0.  0. -0. -0.  0. -0.] | 59,071 tok/s | 44876.7s (eta 7267s)
step 162000/188000 | lr 4.57e-05 | loss 0.7448 | ce 0.7447 | pde 0.00000 | thermo 0.00211 | quant 0.01491 | osc 0.0000 | val_bpb 1.077* | zeta 0.997 w0 0.708 | coeffs [-0.  0. -0.  0. -0.  0.  0. -0.] | 59,071 tok/s | 44932.3s (eta 7211s)
step 162200/188000 | lr 4.50e-05 | loss 0.6829 | ce 0.6827 | pde 0.00000 | thermo 0.00201 | quant 0.01488 | osc 0.0000 | val_bpb 1.078 | zeta 0.997 w0 0.708 | coeffs [-0. -0.  0.  0. -0.  0.  0.  0.] | 59,071 tok/s | 44987.9s (eta 7156s)
step 162400/188000 | lr 4.43e-05 | loss 0.6545 | ce 0.6544 | pde 0.00000 | thermo 0.00204 | quant 0.01483 | osc 0.0000 | val_bpb 1.076* | zeta 0.997 w0 0.708 | coeffs [-0.  0.  0.  0.  0.  0. -0. -0.] | 59,071 tok/s | 45043.1s (eta 7100s)
step 162600/188000 | lr 4.37e-05 | loss 0.6695 | ce 0.6693 | pde 0.00000 | thermo 0.00193 | quant 0.01483 | osc 0.0000 | val_bpb 1.076* | zeta 0.997 w0 0.708 | coeffs [-0.  0.  0.  0.  0. -0.  0.  0.] | 59,071 tok/s | 45098.7s (eta 7045s)
step 162800/188000 | lr 4.30e-05 | loss 0.7282 | ce 0.7281 | pde 0.00000 | thermo 0.00188 | quant 0.01483 | osc 0.0000 | val_bpb 1.076 | zeta 0.997 w0 0.708 | coeffs [-0.  0.  0. -0. -0.  0. -0. -0.] | 59,071 tok/s | 45154.3s (eta 6989s)
step 163000/188000 | lr 4.23e-05 | loss 0.8014 | ce 0.8013 | pde 0.00000 | thermo 0.00192 | quant 0.01482 | osc 0.0000 | val_bpb 1.077 | zeta 0.997 w0 0.708 | coeffs [ 0. -0.  0.  0.  0. -0. -0. -0.] | 59,071 tok/s | 45209.6s (eta 6934s)
step 163200/188000 | lr 4.17e-05 | loss 0.8177 | ce 0.8175 | pde 0.00000 | thermo 0.00182 | quant 0.01482 | osc 0.0000 | val_bpb 1.075* | zeta 0.997 w0 0.708 | coeffs [ 0. -0. -0.  0. -0. -0.  0. -0.] | 59,072 tok/s | 45264.9s (eta 6878s)
step 163400/188000 | lr 4.10e-05 | loss 0.7544 | ce 0.7542 | pde 0.00000 | thermo 0.00200 | quant 0.01484 | osc 0.0000 | val_bpb 1.075* | zeta 0.997 w0 0.708 | coeffs [ 0.  0. -0.  0.  0.  0. -0. -0.] | 59,071 tok/s | 45320.5s (eta 6823s)
step 163600/188000 | lr 4.04e-05 | loss 0.7081 | ce 0.7080 | pde 0.00000 | thermo 0.00215 | quant 0.01490 | osc 0.0000 | val_bpb 1.076 | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 59,071 tok/s | 45376.1s (eta 6768s)
step 163800/188000 | lr 3.97e-05 | loss 0.7615 | ce 0.7613 | pde 0.00000 | thermo 0.00179 | quant 0.01485 | osc 0.0000 | val_bpb 1.076 | zeta 0.997 w0 0.708 | coeffs [ 0. -0. -0.  0. -0. -0. -0.  0.] | 59,071 tok/s | 45431.4s (eta 6712s)
step 164000/188000 | lr 3.91e-05 | loss 0.7605 | ce 0.7604 | pde 0.00000 | thermo 0.00183 | quant 0.01484 | osc 0.0000 | val_bpb 1.075 | zeta 0.997 w0 0.708 | coeffs [ 0.  0. -0.  0. -0. -0.  0. -0.] | 59,072 tok/s | 45486.7s (eta 6657s)
step 164200/188000 | lr 3.84e-05 | loss 0.7837 | ce 0.7835 | pde 0.00000 | thermo 0.00191 | quant 0.01484 | osc 0.0000 | val_bpb 1.075* | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0.  0. -0. -0.  0.  0.] | 59,072 tok/s | 45542.0s (eta 6601s)
step 164400/188000 | lr 3.78e-05 | loss 0.7712 | ce 0.7711 | pde 0.00000 | thermo 0.00173 | quant 0.01479 | osc 0.0000 | val_bpb 1.075* | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0. -0.  0. -0. -0. -0.] | 59,072 tok/s | 45597.6s (eta 6546s)
step 164600/188000 | lr 3.72e-05 | loss 0.7523 | ce 0.7522 | pde 0.00000 | thermo 0.00180 | quant 0.01485 | osc 0.0000 | val_bpb 1.075 | zeta 0.997 w0 0.708 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 59,072 tok/s | 45653.2s (eta 6490s)
step 164800/188000 | lr 3.65e-05 | loss 0.7741 | ce 0.7740 | pde 0.00000 | thermo 0.00212 | quant 0.01488 | osc 0.0000 | val_bpb 1.075* | zeta 0.997 w0 0.708 | coeffs [-0.  0. -0. -0.  0.  0.  0. -0.] | 59,072 tok/s | 45708.5s (eta 6435s)
step 165000/188000 | lr 3.59e-05 | loss 0.6994 | ce 0.6993 | pde 0.00000 | thermo 0.00177 | quant 0.01483 | osc 0.0000 | val_bpb 1.074* | zeta 0.997 w0 0.709 | coeffs [ 0. -0. -0.  0.  0. -0.  0. -0.] | 59,072 tok/s | 45764.1s (eta 6379s)
step 165200/188000 | lr 3.53e-05 | loss 0.7345 | ce 0.7343 | pde 0.00000 | thermo 0.00204 | quant 0.01489 | osc 0.0000 | val_bpb 1.074* | zeta 0.997 w0 0.709 | coeffs [-0. -0. -0. -0.  0. -0. -0. -0.] | 59,072 tok/s | 45819.7s (eta 6324s)
step 165400/188000 | lr 3.47e-05 | loss 0.8450 | ce 0.8449 | pde 0.00000 | thermo 0.00188 | quant 0.01481 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.709 | coeffs [ 0. -0. -0.  0. -0.  0.  0. -0.] | 59,071 tok/s | 45875.3s (eta 6268s)
step 165600/188000 | lr 3.41e-05 | loss 0.7232 | ce 0.7230 | pde 0.00000 | thermo 0.00197 | quant 0.01484 | osc 0.0000 | val_bpb 1.074* | zeta 0.997 w0 0.709 | coeffs [-0. -0. -0.  0. -0.  0.  0. -0.] | 59,072 tok/s | 45930.6s (eta 6213s)
step 165800/188000 | lr 3.35e-05 | loss 0.7572 | ce 0.7571 | pde 0.00000 | thermo 0.00205 | quant 0.01487 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.709 | coeffs [ 0. -0. -0. -0. -0.  0. -0.  0.] | 59,071 tok/s | 45986.1s (eta 6157s)
step 166000/188000 | lr 3.29e-05 | loss 0.7529 | ce 0.7527 | pde 0.00000 | thermo 0.00187 | quant 0.01488 | osc 0.0000 | val_bpb 1.074* | zeta 0.997 w0 0.709 | coeffs [ 0. -0. -0. -0.  0. -0. -0.  0.] | 59,072 tok/s | 46041.5s (eta 6102s)
step 166200/188000 | lr 3.23e-05 | loss 0.7987 | ce 0.7985 | pde 0.00000 | thermo 0.00181 | quant 0.01488 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.708 | coeffs [ 0.  0. -0.  0. -0.  0.  0.  0.] | 59,071 tok/s | 46097.1s (eta 6046s)
step 166400/188000 | lr 3.17e-05 | loss 0.6597 | ce 0.6595 | pde 0.00000 | thermo 0.00204 | quant 0.01484 | osc 0.0000 | val_bpb 1.074* | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0.  0. -0. -0. -0.  0.] | 59,072 tok/s | 46152.4s (eta 5991s)
step 166600/188000 | lr 3.12e-05 | loss 0.7588 | ce 0.7586 | pde 0.00000 | thermo 0.00200 | quant 0.01485 | osc 0.0000 | val_bpb 1.074* | zeta 0.997 w0 0.708 | coeffs [-0. -0.  0. -0. -0.  0. -0. -0.] | 59,072 tok/s | 46208.0s (eta 5935s)
step 166800/188000 | lr 3.06e-05 | loss 0.7329 | ce 0.7328 | pde 0.00000 | thermo 0.00187 | quant 0.01484 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.708 | coeffs [-0. -0.  0.  0.  0. -0. -0. -0.] | 59,071 tok/s | 46263.5s (eta 5880s)
step 167000/188000 | lr 3.00e-05 | loss 0.7300 | ce 0.7299 | pde 0.00000 | thermo 0.00174 | quant 0.01478 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0. -0.  0.  0.  0. -0.] | 59,072 tok/s | 46318.8s (eta 5825s)
step 167200/188000 | lr 2.95e-05 | loss 0.7019 | ce 0.7017 | pde 0.00000 | thermo 0.00190 | quant 0.01485 | osc 0.0000 | val_bpb 1.073* | zeta 0.997 w0 0.708 | coeffs [ 0. -0. -0.  0. -0. -0.  0. -0.] | 59,072 tok/s | 46374.1s (eta 5769s)
step 167400/188000 | lr 2.89e-05 | loss 0.7312 | ce 0.7310 | pde 0.00000 | thermo 0.00190 | quant 0.01483 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.708 | coeffs [ 0. -0. -0. -0.  0. -0.  0. -0.] | 59,072 tok/s | 46429.7s (eta 5714s)
step 167600/188000 | lr 2.84e-05 | loss 0.7534 | ce 0.7532 | pde 0.00000 | thermo 0.00179 | quant 0.01482 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.708 | coeffs [ 0.  0.  0.  0. -0. -0. -0.  0.] | 59,072 tok/s | 46485.0s (eta 5658s)
step 167800/188000 | lr 2.78e-05 | loss 0.7054 | ce 0.7052 | pde 0.00000 | thermo 0.00194 | quant 0.01486 | osc 0.0000 | val_bpb 1.073* | zeta 0.997 w0 0.708 | coeffs [-0. -0. -0.  0.  0.  0.  0.  0.] | 59,072 tok/s | 46540.3s (eta 5603s)
step 168000/188000 | lr 2.73e-05 | loss 0.6905 | ce 0.6903 | pde 0.00000 | thermo 0.00177 | quant 0.01480 | osc 0.0000 | val_bpb 1.074 | zeta 0.997 w0 0.709 | coeffs [ 0. -0. -0.  0.  0.  0.  0. -0.] | 59,072 tok/s | 46595.9s (eta 5547s)
step 168200/188000 | lr 2.67e-05 | loss 0.7323 | ce 0.7322 | pde 0.00000 | thermo 0.00172 | quant 0.01484 | osc 0.0000 | val_bpb 1.073 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0.  0.  0. -0. -0.] | 59,072 tok/s | 46651.2s (eta 5492s)
step 168400/188000 | lr 2.62e-05 | loss 0.7145 | ce 0.7144 | pde 0.00000 | thermo 0.00184 | quant 0.01480 | osc 0.0000 | val_bpb 1.073* | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0. -0. -0.  0. -0.  0.] | 59,072 tok/s | 46706.5s (eta 5436s)
step 168600/188000 | lr 2.57e-05 | loss 0.7007 | ce 0.7005 | pde 0.00000 | thermo 0.00198 | quant 0.01483 | osc 0.0000 | val_bpb 1.073* | zeta 0.997 w0 0.709 | coeffs [-0. -0.  0. -0.  0.  0.  0. -0.] | 59,072 tok/s | 46762.1s (eta 5381s)
step 168800/188000 | lr 2.51e-05 | loss 0.7529 | ce 0.7528 | pde 0.00000 | thermo 0.00178 | quant 0.01481 | osc 0.0000 | val_bpb 1.072* | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0.  0. -0.  0.  0. -0.] | 59,072 tok/s | 46817.7s (eta 5325s)
step 169000/188000 | lr 2.46e-05 | loss 0.6936 | ce 0.6935 | pde 0.00000 | thermo 0.00215 | quant 0.01488 | osc 0.0000 | val_bpb 1.072* | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 59,072 tok/s | 46873.3s (eta 5270s)
step 169200/188000 | lr 2.41e-05 | loss 0.7553 | ce 0.7551 | pde 0.00000 | thermo 0.00179 | quant 0.01481 | osc 0.0000 | val_bpb 1.073 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0. -0.  0. -0.  0.] | 59,072 tok/s | 46928.9s (eta 5214s)
step 169400/188000 | lr 2.36e-05 | loss 0.6889 | ce 0.6887 | pde 0.00000 | thermo 0.00194 | quant 0.01485 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0.  0.  0.  0. -0.] | 59,072 tok/s | 46984.2s (eta 5159s)
step 169600/188000 | lr 2.31e-05 | loss 0.7406 | ce 0.7405 | pde 0.00000 | thermo 0.00191 | quant 0.01482 | osc 0.0000 | val_bpb 1.072* | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0. -0. -0. -0.  0.] | 59,072 tok/s | 47039.5s (eta 5103s)
step 169800/188000 | lr 2.26e-05 | loss 0.7239 | ce 0.7238 | pde 0.00000 | thermo 0.00175 | quant 0.01482 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0.  0. -0.  0. -0. -0.] | 59,072 tok/s | 47095.1s (eta 5048s)
step 170000/188000 | lr 2.21e-05 | loss 0.7038 | ce 0.7036 | pde 0.00000 | thermo 0.00195 | quant 0.01487 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [-0. -0.  0.  0. -0. -0. -0.  0.] | 59,072 tok/s | 47150.4s (eta 4992s)
step 170200/188000 | lr 2.16e-05 | loss 0.6095 | ce 0.6094 | pde 0.00000 | thermo 0.00196 | quant 0.01489 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,073 tok/s | 47205.7s (eta 4937s)
step 170400/188000 | lr 2.12e-05 | loss 0.7240 | ce 0.7238 | pde 0.00000 | thermo 0.00197 | quant 0.01483 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [-0. -0.  0.  0.  0. -0.  0. -0.] | 59,073 tok/s | 47260.9s (eta 4881s)
step 170600/188000 | lr 2.07e-05 | loss 0.7069 | ce 0.7067 | pde 0.00000 | thermo 0.00193 | quant 0.01484 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0. -0.  0.  0.  0.] | 59,073 tok/s | 47316.3s (eta 4826s)
step 170800/188000 | lr 2.02e-05 | loss 0.6918 | ce 0.6917 | pde 0.00000 | thermo 0.00188 | quant 0.01482 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0. -0. -0.  0.  0.] | 59,073 tok/s | 47371.5s (eta 4770s)
step 171000/188000 | lr 1.98e-05 | loss 0.6385 | ce 0.6384 | pde 0.00000 | thermo 0.00185 | quant 0.01483 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0. -0.  0. -0.  0. -0.] | 59,073 tok/s | 47426.8s (eta 4715s)
step 171200/188000 | lr 1.93e-05 | loss 0.7911 | ce 0.7910 | pde 0.00000 | thermo 0.00184 | quant 0.01482 | osc 0.0000 | val_bpb 1.072* | zeta 0.997 w0 0.709 | coeffs [-0. -0.  0.  0. -0. -0.  0.  0.] | 59,074 tok/s | 47482.1s (eta 4659s)
step 171400/188000 | lr 1.88e-05 | loss 0.7038 | ce 0.7036 | pde 0.00000 | thermo 0.00190 | quant 0.01482 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [ 0. -0. -0.  0.  0.  0.  0.  0.] | 59,073 tok/s | 47537.8s (eta 4604s)
step 171600/188000 | lr 1.84e-05 | loss 0.7144 | ce 0.7143 | pde 0.00000 | thermo 0.00223 | quant 0.01486 | osc 0.0000 | val_bpb 1.071* | zeta 0.997 w0 0.709 | coeffs [-0. -0. -0.  0. -0.  0. -0. -0.] | 59,074 tok/s | 47593.0s (eta 4549s)
step 171800/188000 | lr 1.80e-05 | loss 0.6840 | ce 0.6839 | pde 0.00000 | thermo 0.00204 | quant 0.01483 | osc 0.0000 | val_bpb 1.071* | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0.  0. -0. -0.  0.] | 59,073 tok/s | 47648.6s (eta 4493s)
step 172000/188000 | lr 1.75e-05 | loss 0.7922 | ce 0.7921 | pde 0.00000 | thermo 0.00186 | quant 0.01482 | osc 0.0000 | val_bpb 1.072 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0. -0.  0. -0. -0.] | 59,073 tok/s | 47704.2s (eta 4438s)
step 172200/188000 | lr 1.71e-05 | loss 0.7539 | ce 0.7538 | pde 0.00000 | thermo 0.00192 | quant 0.01480 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0.  0.  0. -0. -0.] | 59,074 tok/s | 47759.5s (eta 4382s)
step 172400/188000 | lr 1.67e-05 | loss 0.7482 | ce 0.7480 | pde 0.00000 | thermo 0.00186 | quant 0.01483 | osc 0.0000 | val_bpb 1.071* | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0. -0.  0. -0. -0.] | 59,074 tok/s | 47814.8s (eta 4327s)
step 172600/188000 | lr 1.62e-05 | loss 0.7041 | ce 0.7040 | pde 0.00000 | thermo 0.00190 | quant 0.01486 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0. -0.  0.  0.  0. -0.] | 59,074 tok/s | 47870.4s (eta 4271s)
step 172800/188000 | lr 1.58e-05 | loss 0.6333 | ce 0.6332 | pde 0.00000 | thermo 0.00199 | quant 0.01483 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0. -0.  0.  0.  0. -0.] | 59,074 tok/s | 47925.7s (eta 4216s)
step 173000/188000 | lr 1.54e-05 | loss 0.8354 | ce 0.8353 | pde 0.00000 | thermo 0.00193 | quant 0.01484 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0.  0. -0. -0.  0.] | 59,074 tok/s | 47981.0s (eta 4160s)
step 173200/188000 | lr 1.50e-05 | loss 0.6786 | ce 0.6784 | pde 0.00000 | thermo 0.00215 | quant 0.01483 | osc 0.0000 | val_bpb 1.071* | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0. -0.  0. -0. -0.] | 59,074 tok/s | 48036.3s (eta 4105s)
step 173400/188000 | lr 1.46e-05 | loss 0.6833 | ce 0.6832 | pde 0.00000 | thermo 0.00214 | quant 0.01483 | osc 0.0000 | val_bpb 1.071* | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0.  0. -0. -0. -0.] | 59,074 tok/s | 48091.8s (eta 4049s)
step 173600/188000 | lr 1.42e-05 | loss 0.7276 | ce 0.7275 | pde 0.00000 | thermo 0.00201 | quant 0.01487 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0. -0. -0. -0. -0.] | 59,074 tok/s | 48147.4s (eta 3994s)
step 173800/188000 | lr 1.38e-05 | loss 0.6825 | ce 0.6824 | pde 0.00000 | thermo 0.00185 | quant 0.01483 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0.  0. -0.  0.  0.] | 59,074 tok/s | 48202.7s (eta 3938s)
step 174000/188000 | lr 1.34e-05 | loss 0.7649 | ce 0.7648 | pde 0.00000 | thermo 0.00198 | quant 0.01485 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [-0. -0. -0.  0. -0. -0.  0.  0.] | 59,074 tok/s | 48258.0s (eta 3883s)
step 174200/188000 | lr 1.31e-05 | loss 0.7418 | ce 0.7417 | pde 0.00000 | thermo 0.00201 | quant 0.01485 | osc 0.0000 | val_bpb 1.070* | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 59,075 tok/s | 48313.3s (eta 3827s)
step 174400/188000 | lr 1.27e-05 | loss 0.7241 | ce 0.7240 | pde 0.00000 | thermo 0.00184 | quant 0.01483 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0. -0.  0.  0. -0.  0.] | 59,075 tok/s | 48368.9s (eta 3772s)
step 174600/188000 | lr 1.23e-05 | loss 0.7328 | ce 0.7326 | pde 0.00000 | thermo 0.00182 | quant 0.01482 | osc 0.0000 | val_bpb 1.070* | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0. -0.  0. -0.  0.] | 59,075 tok/s | 48424.2s (eta 3716s)
step 174800/188000 | lr 1.20e-05 | loss 0.7391 | ce 0.7389 | pde 0.00000 | thermo 0.00221 | quant 0.01486 | osc 0.0000 | val_bpb 1.071 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0. -0.  0. -0.  0.] | 59,075 tok/s | 48479.7s (eta 3661s)
step 175000/188000 | lr 1.16e-05 | loss 0.7838 | ce 0.7837 | pde 0.00000 | thermo 0.00168 | quant 0.01479 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0. -0. -0. -0. -0. -0.] | 59,075 tok/s | 48535.1s (eta 3605s)
step 175200/188000 | lr 1.12e-05 | loss 0.7161 | ce 0.7159 | pde 0.00000 | thermo 0.00189 | quant 0.01484 | osc 0.0000 | val_bpb 1.070* | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0. -0. -0. -0. -0. -0.] | 59,075 tok/s | 48590.3s (eta 3550s)
step 175400/188000 | lr 1.09e-05 | loss 0.7343 | ce 0.7341 | pde 0.00000 | thermo 0.00215 | quant 0.01489 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0. -0. -0.  0.  0.] | 59,075 tok/s | 48645.9s (eta 3495s)
step 175600/188000 | lr 1.06e-05 | loss 0.7100 | ce 0.7098 | pde 0.00000 | thermo 0.00188 | quant 0.01487 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0. -0. -0. -0.  0.] | 59,075 tok/s | 48701.2s (eta 3439s)
step 175800/188000 | lr 1.02e-05 | loss 0.7695 | ce 0.7694 | pde 0.00000 | thermo 0.00205 | quant 0.01487 | osc 0.0000 | val_bpb 1.070* | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0.  0. -0. -0.  0.] | 59,075 tok/s | 48756.5s (eta 3384s)
step 176000/188000 | lr 9.89e-06 | loss 0.7360 | ce 0.7358 | pde 0.00000 | thermo 0.00194 | quant 0.01484 | osc 0.0000 | val_bpb 1.069* | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0.  0. -0.  0.  0.] | 59,075 tok/s | 48812.1s (eta 3328s)
step 176200/188000 | lr 9.56e-06 | loss 0.7261 | ce 0.7259 | pde 0.00000 | thermo 0.00189 | quant 0.01485 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0. -0.  0.  0.  0. -0.] | 59,075 tok/s | 48867.7s (eta 3273s)
step 176400/188000 | lr 9.24e-06 | loss 0.8181 | ce 0.8179 | pde 0.00000 | thermo 0.00189 | quant 0.01483 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0.  0. -0.  0. -0.  0.] | 59,075 tok/s | 48923.0s (eta 3217s)
step 176600/188000 | lr 8.93e-06 | loss 0.8108 | ce 0.8107 | pde 0.00000 | thermo 0.00187 | quant 0.01483 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0.  0.  0.  0.  0.] | 59,075 tok/s | 48978.3s (eta 3162s)
step 176800/188000 | lr 8.62e-06 | loss 0.7216 | ce 0.7214 | pde 0.00000 | thermo 0.00195 | quant 0.01485 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0.  0. -0. -0.  0. -0.] | 59,076 tok/s | 49033.6s (eta 3106s)
step 177000/188000 | lr 8.31e-06 | loss 0.6987 | ce 0.6985 | pde 0.00000 | thermo 0.00189 | quant 0.01480 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0. -0.  0. -0. -0.  0.] | 59,076 tok/s | 49088.9s (eta 3051s)
step 177200/188000 | lr 8.02e-06 | loss 0.7524 | ce 0.7522 | pde 0.00000 | thermo 0.00187 | quant 0.01485 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0. -0.  0.  0. -0.] | 59,076 tok/s | 49144.2s (eta 2995s)
step 177400/188000 | lr 7.72e-06 | loss 0.6963 | ce 0.6962 | pde 0.00000 | thermo 0.00197 | quant 0.01484 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0. -0.  0. -0.  0. -0.] | 59,076 tok/s | 49199.4s (eta 2940s)
step 177600/188000 | lr 7.43e-06 | loss 0.6583 | ce 0.6582 | pde 0.00000 | thermo 0.00202 | quant 0.01484 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0. -0.  0.  0. -0.  0. -0.  0.] | 59,077 tok/s | 49254.7s (eta 2884s)
step 177800/188000 | lr 7.15e-06 | loss 0.7184 | ce 0.7183 | pde 0.00000 | thermo 0.00176 | quant 0.01480 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0.  0. -0.  0.  0.  0.] | 59,077 tok/s | 49310.0s (eta 2829s)
step 178000/188000 | lr 6.88e-06 | loss 0.7377 | ce 0.7376 | pde 0.00000 | thermo 0.00191 | quant 0.01485 | osc 0.0000 | val_bpb 1.069* | zeta 0.997 w0 0.709 | coeffs [ 0. -0. -0. -0. -0.  0.  0. -0.] | 59,077 tok/s | 49365.3s (eta 2773s)
step 178200/188000 | lr 6.60e-06 | loss 0.8171 | ce 0.8170 | pde 0.00000 | thermo 0.00174 | quant 0.01482 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0. -0.  0.  0. -0.] | 59,077 tok/s | 49420.9s (eta 2718s)
step 178400/188000 | lr 6.34e-06 | loss 0.6721 | ce 0.6719 | pde 0.00000 | thermo 0.00187 | quant 0.01488 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0. -0. -0.  0.  0. -0.] | 59,077 tok/s | 49476.2s (eta 2662s)
step 178600/188000 | lr 6.08e-06 | loss 0.6783 | ce 0.6781 | pde 0.00000 | thermo 0.00197 | quant 0.01490 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0. -0.  0.  0.  0.  0.] | 59,077 tok/s | 49531.5s (eta 2607s)
step 178800/188000 | lr 5.82e-06 | loss 0.7020 | ce 0.7018 | pde 0.00000 | thermo 0.00186 | quant 0.01488 | osc 0.0000 | val_bpb 1.070 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 59,077 tok/s | 49586.8s (eta 2551s)
step 179000/188000 | lr 5.57e-06 | loss 0.7020 | ce 0.7018 | pde 0.00000 | thermo 0.00190 | quant 0.01481 | osc 0.0000 | val_bpb 1.069* | zeta 0.997 w0 0.709 | coeffs [-0.  0.  0.  0. -0.  0. -0.  0.] | 59,078 tok/s | 49642.1s (eta 2496s)
step 179200/188000 | lr 5.33e-06 | loss 0.6635 | ce 0.6633 | pde 0.00000 | thermo 0.00190 | quant 0.01482 | osc 0.0000 | val_bpb 1.069* | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0. -0. -0.  0. -0. -0.] | 59,077 tok/s | 49697.7s (eta 2441s)
step 179400/188000 | lr 5.09e-06 | loss 0.7204 | ce 0.7203 | pde 0.00000 | thermo 0.00183 | quant 0.01486 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0.  0. -0. -0.  0.] | 59,077 tok/s | 49753.3s (eta 2385s)
step 179600/188000 | lr 4.86e-06 | loss 0.7739 | ce 0.7737 | pde 0.00000 | thermo 0.00167 | quant 0.01479 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0.  0.  0.  0. -0. -0.] | 59,078 tok/s | 49808.5s (eta 2330s)
step 179800/188000 | lr 4.63e-06 | loss 0.7897 | ce 0.7896 | pde 0.00000 | thermo 0.00178 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [ 0.  0.  0.  0. -0.  0. -0. -0.] | 59,078 tok/s | 49863.8s (eta 2274s)
step 180000/188000 | lr 4.40e-06 | loss 0.6868 | ce 0.6866 | pde 0.00000 | thermo 0.00192 | quant 0.01486 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0.  0.  0.  0.  0.] | 59,078 tok/s | 49919.2s (eta 2219s)
step 180200/188000 | lr 4.19e-06 | loss 0.7580 | ce 0.7578 | pde 0.00000 | thermo 0.00188 | quant 0.01482 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [-0.  0. -0. -0.  0. -0. -0.  0.] | 59,078 tok/s | 49974.4s (eta 2163s)
step 180400/188000 | lr 3.98e-06 | loss 0.7668 | ce 0.7667 | pde 0.00000 | thermo 0.00184 | quant 0.01483 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0. -0.  0.  0. -0.] | 59,078 tok/s | 50029.7s (eta 2108s)
step 180600/188000 | lr 3.77e-06 | loss 0.7163 | ce 0.7161 | pde 0.00000 | thermo 0.00194 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0.  0. -0.  0. -0.] | 59,079 tok/s | 50085.0s (eta 2052s)
step 180800/188000 | lr 3.57e-06 | loss 0.6888 | ce 0.6886 | pde 0.00000 | thermo 0.00188 | quant 0.01486 | osc 0.0000 | val_bpb 1.069 | zeta 0.997 w0 0.709 | coeffs [ 0.  0. -0.  0. -0. -0. -0.  0.] | 59,079 tok/s | 50140.3s (eta 1997s)
step 181000/188000 | lr 3.37e-06 | loss 0.7957 | ce 0.7956 | pde 0.00000 | thermo 0.00205 | quant 0.01486 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0.  0. -0.  0.  0. -0. -0.  0.] | 59,079 tok/s | 50195.6s (eta 1941s)
step 181200/188000 | lr 3.18e-06 | loss 0.6642 | ce 0.6640 | pde 0.00000 | thermo 0.00191 | quant 0.01486 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0. -0. -0. -0.  0. -0. -0.] | 59,079 tok/s | 50250.9s (eta 1886s)
step 181400/188000 | lr 3.00e-06 | loss 0.6272 | ce 0.6271 | pde 0.00000 | thermo 0.00181 | quant 0.01487 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0. -0.  0.  0. -0.  0.  0.] | 59,079 tok/s | 50306.2s (eta 1830s)
step 181600/188000 | lr 2.82e-06 | loss 0.7906 | ce 0.7905 | pde 0.00000 | thermo 0.00178 | quant 0.01484 | osc 0.0000 | val_bpb 1.069* | zeta 0.996 w0 0.709 | coeffs [-0. -0. -0.  0. -0. -0.  0. -0.] | 59,079 tok/s | 50361.5s (eta 1775s)
step 181800/188000 | lr 2.65e-06 | loss 0.7531 | ce 0.7529 | pde 0.00000 | thermo 0.00188 | quant 0.01483 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0.  0. -0.  0. -0.  0.  0.] | 59,079 tok/s | 50417.1s (eta 1719s)
step 182000/188000 | lr 2.48e-06 | loss 0.7717 | ce 0.7716 | pde 0.00000 | thermo 0.00192 | quant 0.01484 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0. -0. -0.  0. -0.  0.] | 59,080 tok/s | 50472.4s (eta 1664s)
step 182200/188000 | lr 2.32e-06 | loss 0.7539 | ce 0.7538 | pde 0.00000 | thermo 0.00195 | quant 0.01481 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0.  0. -0.  0. -0. -0.  0.] | 59,080 tok/s | 50527.7s (eta 1608s)
step 182400/188000 | lr 2.16e-06 | loss 0.7862 | ce 0.7860 | pde 0.00000 | thermo 0.00186 | quant 0.01483 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0.  0.  0.  0. -0. -0.  0.] | 59,080 tok/s | 50583.0s (eta 1553s)
step 182600/188000 | lr 2.01e-06 | loss 0.7065 | ce 0.7063 | pde 0.00000 | thermo 0.00187 | quant 0.01484 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0.  0. -0.  0. -0.  0.  0.  0.] | 59,080 tok/s | 50638.3s (eta 1498s)
step 182800/188000 | lr 1.86e-06 | loss 0.7158 | ce 0.7157 | pde 0.00000 | thermo 0.00198 | quant 0.01488 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0. -0.  0. -0. -0. -0.  0.] | 59,080 tok/s | 50693.6s (eta 1442s)
step 183000/188000 | lr 1.72e-06 | loss 0.6832 | ce 0.6831 | pde 0.00000 | thermo 0.00183 | quant 0.01481 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0.  0.  0. -0. -0.  0. -0.  0.] | 59,081 tok/s | 50748.9s (eta 1387s)
step 183200/188000 | lr 1.59e-06 | loss 0.7670 | ce 0.7668 | pde 0.00000 | thermo 0.00180 | quant 0.01481 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0.  0.  0.  0. -0.] | 59,081 tok/s | 50804.2s (eta 1331s)
step 183400/188000 | lr 1.46e-06 | loss 0.7533 | ce 0.7532 | pde 0.00000 | thermo 0.00189 | quant 0.01482 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0. -0. -0. -0. -0.] | 59,081 tok/s | 50859.5s (eta 1276s)
step 183600/188000 | lr 1.33e-06 | loss 0.6698 | ce 0.6696 | pde 0.00000 | thermo 0.00194 | quant 0.01482 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0.  0.  0.  0.  0.] | 59,081 tok/s | 50914.8s (eta 1220s)
step 183800/188000 | lr 1.22e-06 | loss 0.7573 | ce 0.7572 | pde 0.00000 | thermo 0.00198 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0.  0. -0. -0.  0.] | 59,081 tok/s | 50970.1s (eta 1165s)
step 184000/188000 | lr 1.10e-06 | loss 0.7723 | ce 0.7721 | pde 0.00000 | thermo 0.00198 | quant 0.01486 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0. -0. -0.  0. -0. -0. -0.] | 59,082 tok/s | 51025.4s (eta 1109s)
step 184200/188000 | lr 9.95e-07 | loss 0.7067 | ce 0.7066 | pde 0.00000 | thermo 0.00192 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0. -0. -0. -0.  0.  0. -0.] | 59,082 tok/s | 51080.7s (eta 1054s)
step 184400/188000 | lr 8.93e-07 | loss 0.6889 | ce 0.6888 | pde 0.00000 | thermo 0.00206 | quant 0.01488 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0.  0.  0. -0.  0.] | 59,082 tok/s | 51136.0s (eta 998s)
step 184600/188000 | lr 7.97e-07 | loss 0.7692 | ce 0.7691 | pde 0.00000 | thermo 0.00189 | quant 0.01482 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0.  0.  0.  0.  0. -0.  0.] | 59,082 tok/s | 51191.3s (eta 943s)
step 184800/188000 | lr 7.06e-07 | loss 0.7222 | ce 0.7220 | pde 0.00000 | thermo 0.00185 | quant 0.01482 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 59,082 tok/s | 51246.6s (eta 887s)
step 185000/188000 | lr 6.20e-07 | loss 0.8115 | ce 0.8114 | pde 0.00000 | thermo 0.00189 | quant 0.01480 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0.  0. -0.  0. -0. -0. -0.] | 59,082 tok/s | 51301.9s (eta 832s)
step 185200/188000 | lr 5.40e-07 | loss 0.6596 | ce 0.6595 | pde 0.00000 | thermo 0.00183 | quant 0.01490 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0. -0.  0. -0.  0.] | 59,083 tok/s | 51357.2s (eta 776s)
step 185400/188000 | lr 4.66e-07 | loss 0.7364 | ce 0.7363 | pde 0.00000 | thermo 0.00184 | quant 0.01483 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0. -0.  0.  0.  0.  0.  0.] | 59,083 tok/s | 51412.4s (eta 721s)
step 185600/188000 | lr 3.97e-07 | loss 0.6511 | ce 0.6509 | pde 0.00000 | thermo 0.00193 | quant 0.01488 | osc 0.0000 | val_bpb 1.069* | zeta 0.996 w0 0.709 | coeffs [ 0. -0.  0. -0.  0.  0. -0.  0.] | 59,083 tok/s | 51467.7s (eta 666s)
step 185800/188000 | lr 3.34e-07 | loss 0.6824 | ce 0.6822 | pde 0.00000 | thermo 0.00182 | quant 0.01484 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0.  0.  0. -0.  0. -0. -0.] | 59,083 tok/s | 51523.3s (eta 610s)
step 186000/188000 | lr 2.76e-07 | loss 0.7124 | ce 0.7123 | pde 0.00000 | thermo 0.00196 | quant 0.01487 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0.  0.  0.  0.  0. -0. -0.  0.] | 59,083 tok/s | 51578.6s (eta 555s)
step 186200/188000 | lr 2.23e-07 | loss 0.6968 | ce 0.6966 | pde 0.00000 | thermo 0.00200 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0.  0. -0. -0.  0. -0. -0.] | 59,083 tok/s | 51633.9s (eta 499s)
step 186400/188000 | lr 1.76e-07 | loss 0.7502 | ce 0.7501 | pde 0.00000 | thermo 0.00178 | quant 0.01482 | osc 0.0000 | val_bpb 1.069* | zeta 0.996 w0 0.709 | coeffs [-0. -0. -0. -0. -0.  0.  0.  0.] | 59,083 tok/s | 51689.2s (eta 444s)
step 186600/188000 | lr 1.35e-07 | loss 0.7254 | ce 0.7253 | pde 0.00000 | thermo 0.00199 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0.  0. -0.  0. -0.] | 59,083 tok/s | 51744.8s (eta 388s)
step 186800/188000 | lr 9.93e-08 | loss 0.7188 | ce 0.7187 | pde 0.00000 | thermo 0.00190 | quant 0.01483 | osc 0.0000 | val_bpb 1.069* | zeta 0.996 w0 0.709 | coeffs [ 0. -0. -0. -0.  0.  0.  0. -0.] | 59,084 tok/s | 51800.1s (eta 333s)
step 187000/188000 | lr 6.89e-08 | loss 0.7346 | ce 0.7345 | pde 0.00000 | thermo 0.00202 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0. -0.  0.  0.  0.  0. -0. -0.] | 59,083 tok/s | 51855.7s (eta 277s)
step 187200/188000 | lr 4.41e-08 | loss 0.6741 | ce 0.6740 | pde 0.00000 | thermo 0.00173 | quant 0.01484 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0. -0.  0.  0.  0. -0.  0.] | 59,084 tok/s | 51911.0s (eta 222s)
step 187400/188000 | lr 2.48e-08 | loss 0.7076 | ce 0.7074 | pde 0.00000 | thermo 0.00186 | quant 0.01485 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0.  0.  0.  0.  0. -0.  0.  0.] | 59,084 tok/s | 51966.3s (eta 166s)
step 187600/188000 | lr 1.10e-08 | loss 0.6983 | ce 0.6982 | pde 0.00000 | thermo 0.00175 | quant 0.01484 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0. -0. -0. -0.  0.  0.  0.  0.] | 59,084 tok/s | 52021.5s (eta 111s)
step 187800/188000 | lr 2.76e-09 | loss 0.6734 | ce 0.6733 | pde 0.00000 | thermo 0.00186 | quant 0.01488 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 59,084 tok/s | 52076.8s (eta 55s)
step 188000/188000 | lr 0.00e+00 | loss 0.6894 | ce 0.6892 | pde 0.00000 | thermo 0.00166 | quant 0.01481 | osc 0.0000 | val_bpb 1.069 | zeta 0.996 w0 0.709 | coeffs [ 0.  0.  0.  0.  0.  0. -0. -0.] | 59,084 tok/s | 52132.1s (eta 0s)

=== Training & Physics Summary ===
Best val_bpb: 1.069 (step 186800) | Total time: 52133.0s | Avg throughput: 59,083 tok/s
Generation: 320 bytes in 4072.2 ms (79 bytes/s)
Dynamics modes (8): zeta [0.9965..0.9965] | omega0 [0.7092..0.7092]
Governing ODE: d^2u/dt^2 + 2*(0.9965)*(0.7092)*du/dt + (0.7092)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=-0.0000, u*du/dt=-0.0000, |u|*du/dt=-0.0000, (du/dt)^3=+0.0000, sin(u)-u=+0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 6 resonant blocks (6 adaptive, log_gamma_scale=3.0) + 3 causal attention blocks | feedback=True | pinn_modes=8
Scale 0 spectrum: gamma [0.0324..4.8335] | half-life [0.1..21.4] bytes | |omega| [0.000..2.979] rad/byte
Scale 1 spectrum: gamma [0.0028..4.0338] | half-life [0.2..248.5] bytes | |omega| [0.000..2.874] rad/byte
Scale 2 spectrum: gamma [0.0017..2.5031] | half-life [0.3..414.8] bytes | |omega| [0.000..2.180] rad/byte
Scale 3 spectrum: gamma [0.0009..2.2643] | half-life [0.3..733.0] bytes | |omega| [0.000..3.054] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=295): p_under=[0.614, 0.490, 0.332, 0.172] | delta_log_gamma=[+0.546, +0.430, +0.740, +1.257]
  whitespace   (n= 54): p_under=[0.389, 0.385, 0.214, 0.125] | delta_log_gamma=[+2.440, +2.339, +2.441, +2.481]
  punctuation  (n=  7): p_under=[0.345, 0.408, 0.183, 0.187] | delta_log_gamma=[+2.583, +2.167, +2.376, +2.516]

--- Generated Output (decoded UTF-8, errors replaced) ---
Abstract: In this paper, we propose a novel framework that enhances the model's capacity to perform both fully and consistently in the manipulation of fully and context-dependent data. Our model unifies fully and consistency-aware models with the provided data, providing a robust solution to the context inequality while allowing the model to discern the 
------------------------------------------------------------------------------------------------------------------------------------------


Byte_level_PINN_LM10
--skip-tests --d-model 256 --layers 6 --n-scales 4 --dropout 0.1 --lr 8e-4 --steps 10000
needs more testing

step    1/10000 | lr 8.00e-07 | loss 5.8145 | ce 5.7620 | pde 0.36308 | thermo 0.27479 | quant 0.03824 | osc 0.0649 | val_bpb 8.301* | zeta 0.263 w0 0.974 | coeffs [-0. -0. -0. -0. -0.  0. -0. -0.] | 20,907 tok/s | 0.8s (eta 7836s)
step   50/10000 | lr 4.00e-05 | loss 3.8813 | ce 3.8667 | pde 0.06274 | thermo 0.11704 | quant 0.03557 | osc 0.0629 | val_bpb 5.459* | zeta 0.264 w0 0.974 | coeffs [-0. -0.  0.  0. -0.  0. -0.  0.] | 55,893 tok/s | 14.7s (eta 2917s)
step  100/10000 | lr 8.00e-05 | loss 2.7891 | ce 2.7822 | pde 0.02034 | thermo 0.06868 | quant 0.04064 | osc 0.0561 | val_bpb 4.070* | zeta 0.265 w0 0.976 | coeffs [-0.  0.  0.  0. -0. -0. -0.  0.] | 56,765 tok/s | 28.9s (eta 2857s)
step  150/10000 | lr 1.20e-04 | loss 2.4527 | ce 2.4475 | pde 0.01884 | thermo 0.10705 | quant 0.00825 | osc 0.0455 | val_bpb 3.514* | zeta 0.266 w0 0.979 | coeffs [-0.001  0.     0.    -0.    -0.     0.    -0.001  0.   ] | 57,026 tok/s | 43.1s (eta 2830s)
step  200/10000 | lr 1.60e-04 | loss 2.1890 | ce 2.1847 | pde 0.01601 | thermo 0.11249 | quant 0.00228 | osc 0.0334 | val_bpb 3.167* | zeta 0.268 w0 0.984 | coeffs [-0.002  0.     0.    -0.     0.    -0.    -0.002  0.   ] | 57,248 tok/s | 57.2s (eta 2805s)
step  250/10000 | lr 2.00e-04 | loss 2.0850 | ce 2.0814 | pde 0.01298 | thermo 0.11506 | quant 0.00126 | osc 0.0239 | val_bpb 2.944* | zeta 0.270 w0 0.991 | coeffs [-0.001  0.    -0.     0.     0.    -0.    -0.001 -0.   ] | 57,405 tok/s | 71.4s (eta 2783s)
step  300/10000 | lr 2.40e-04 | loss 2.0178 | ce 2.0147 | pde 0.00942 | thermo 0.11425 | quant 0.00104 | osc 0.0169 | val_bpb 2.806* | zeta 0.273 w0 0.998 | coeffs [ 0.001 -0.    -0.    -0.    -0.    -0.    -0.001 -0.   ] | 57,481 tok/s | 85.5s (eta 2765s)
step  350/10000 | lr 2.80e-04 | loss 1.8735 | ce 1.8708 | pde 0.00609 | thermo 0.10983 | quant 0.00051 | osc 0.0142 | val_bpb 2.671* | zeta 0.276 w0 1.006 | coeffs [ 0.003  0.     0.    -0.     0.    -0.001  0.001  0.   ] | 57,568 tok/s | 99.6s (eta 2746s)
step  400/10000 | lr 3.20e-04 | loss 1.9379 | ce 1.9353 | pde 0.00385 | thermo 0.11106 | quant 0.00057 | osc 0.0121 | val_bpb 2.581* | zeta 0.280 w0 1.014 | coeffs [ 0.006  0.     0.    -0.    -0.    -0.002  0.002  0.   ] | 57,625 tok/s | 113.7s (eta 2729s)
step  450/10000 | lr 3.60e-04 | loss 1.7572 | ce 1.7548 | pde 0.00196 | thermo 0.10889 | quant 0.00048 | osc 0.0101 | val_bpb 2.504* | zeta 0.283 w0 1.022 | coeffs [ 0.009 -0.     0.     0.    -0.    -0.003  0.003  0.   ] | 57,674 tok/s | 127.8s (eta 2713s)
step  500/10000 | lr 4.00e-04 | loss 1.6551 | ce 1.6528 | pde 0.00142 | thermo 0.10807 | quant 0.00050 | osc 0.0086 | val_bpb 2.436* | zeta 0.287 w0 1.032 | coeffs [ 0.012  0.     0.    -0.    -0.    -0.004  0.005 -0.   ] | 57,713 tok/s | 141.9s (eta 2697s)
step  550/10000 | lr 4.40e-04 | loss 1.6073 | ce 1.6051 | pde 0.00124 | thermo 0.10722 | quant 0.00042 | osc 0.0073 | val_bpb 2.363* | zeta 0.291 w0 1.041 | coeffs [ 0.016  0.     0.     0.     0.    -0.004  0.007  0.   ] | 57,746 tok/s | 156.0s (eta 2681s)
step  600/10000 | lr 4.80e-04 | loss 1.5950 | ce 1.5929 | pde 0.00122 | thermo 0.10579 | quant 0.00030 | osc 0.0055 | val_bpb 2.324* | zeta 0.296 w0 1.051 | coeffs [ 0.019  0.     0.    -0.     0.    -0.005  0.008  0.   ] | 57,773 tok/s | 170.2s (eta 2666s)
step  650/10000 | lr 5.20e-04 | loss 1.5920 | ce 1.5900 | pde 0.00105 | thermo 0.10743 | quant 0.00050 | osc 0.0042 | val_bpb 2.288* | zeta 0.300 w0 1.060 | coeffs [ 0.021 -0.     0.    -0.    -0.    -0.004  0.009 -0.   ] | 57,798 tok/s | 184.3s (eta 2650s)
step  700/10000 | lr 5.60e-04 | loss 1.5850 | ce 1.5830 | pde 0.00100 | thermo 0.10680 | quant 0.00040 | osc 0.0031 | val_bpb 2.261* | zeta 0.304 w0 1.068 | coeffs [ 0.024  0.    -0.     0.     0.    -0.004  0.01  -0.   ] | 57,732 tok/s | 198.7s (eta 2639s)
step  750/10000 | lr 6.00e-04 | loss 1.5041 | ce 1.5022 | pde 0.00096 | thermo 0.10719 | quant 0.00049 | osc 0.0024 | val_bpb 2.222* | zeta 0.308 w0 1.076 | coeffs [ 0.026 -0.     0.     0.     0.    -0.003  0.011 -0.   ] | 57,710 tok/s | 212.9s (eta 2626s)
step  800/10000 | lr 6.40e-04 | loss 1.5233 | ce 1.5214 | pde 0.00089 | thermo 0.10666 | quant 0.00038 | osc 0.0032 | val_bpb 2.195* | zeta 0.312 w0 1.083 | coeffs [ 0.028  0.    -0.    -0.    -0.    -0.003  0.012  0.   ] | 57,719 tok/s | 227.1s (eta 2611s)
step  850/10000 | lr 6.80e-04 | loss 1.4629 | ce 1.4610 | pde 0.00111 | thermo 0.10638 | quant 0.00036 | osc 0.0025 | val_bpb 2.178* | zeta 0.316 w0 1.090 | coeffs [ 0.03   0.     0.    -0.     0.    -0.001  0.012 -0.   ] | 57,716 tok/s | 241.3s (eta 2597s)
step  900/10000 | lr 7.20e-04 | loss 1.4621 | ce 1.4603 | pde 0.00083 | thermo 0.10675 | quant 0.00046 | osc 0.0015 | val_bpb 2.150* | zeta 0.320 w0 1.096 | coeffs [ 0.031  0.     0.    -0.     0.    -0.     0.013 -0.   ] | 57,634 tok/s | 255.8s (eta 2587s)
step  950/10000 | lr 7.60e-04 | loss 1.4331 | ce 1.4313 | pde 0.00082 | thermo 0.10723 | quant 0.00040 | osc 0.0010 | val_bpb 2.138* | zeta 0.323 w0 1.101 | coeffs [ 0.033  0.    -0.     0.     0.     0.     0.013 -0.   ] | 57,580 tok/s | 270.3s (eta 2575s)
step 1000/10000 | lr 8.00e-04 | loss 1.5181 | ce 1.5163 | pde 0.00103 | thermo 0.10594 | quant 0.00033 | osc 0.0008 | val_bpb 2.115* | zeta 0.325 w0 1.104 | coeffs [ 0.034 -0.     0.    -0.    -0.    -0.     0.014  0.   ] | 57,525 tok/s | 284.8s (eta 2563s)
step 1050/10000 | lr 8.00e-04 | loss 1.3216 | ce 1.3198 | pde 0.00076 | thermo 0.10657 | quant 0.00033 | osc 0.0019 | val_bpb 2.087* | zeta 0.327 w0 1.107 | coeffs [ 0.035  0.     0.    -0.    -0.    -0.     0.014  0.   ] | 57,481 tok/s | 299.3s (eta 2551s)
step 1100/10000 | lr 8.00e-04 | loss 1.3912 | ce 1.3894 | pde 0.00068 | thermo 0.10792 | quant 0.00048 | osc 0.0014 | val_bpb 2.079* | zeta 0.329 w0 1.110 | coeffs [ 0.037 -0.    -0.     0.    -0.    -0.     0.014 -0.   ] | 57,442 tok/s | 313.7s (eta 2538s)
step 1150/10000 | lr 7.99e-04 | loss 1.3288 | ce 1.3270 | pde 0.00062 | thermo 0.10592 | quant 0.00038 | osc 0.0014 | val_bpb 2.052* | zeta 0.331 w0 1.112 | coeffs [ 0.038  0.    -0.     0.    -0.    -0.     0.014 -0.   ] | 57,407 tok/s | 328.2s (eta 2526s)
step 1200/10000 | lr 7.99e-04 | loss 1.3771 | ce 1.3753 | pde 0.00061 | thermo 0.10562 | quant 0.00035 | osc 0.0009 | val_bpb 2.040* | zeta 0.332 w0 1.114 | coeffs [ 0.039  0.    -0.     0.    -0.    -0.     0.014 -0.   ] | 57,376 tok/s | 342.7s (eta 2513s)
step 1250/10000 | lr 7.98e-04 | loss 1.4067 | ce 1.4049 | pde 0.00075 | thermo 0.10637 | quant 0.00047 | osc 0.0008 | val_bpb 2.025* | zeta 0.333 w0 1.115 | coeffs [ 0.04   0.    -0.     0.     0.    -0.     0.015 -0.   ] | 57,348 tok/s | 357.1s (eta 2500s)
step 1300/10000 | lr 7.98e-04 | loss 1.3388 | ce 1.3371 | pde 0.00057 | thermo 0.10676 | quant 0.00045 | osc 0.0008 | val_bpb 2.016* | zeta 0.334 w0 1.116 | coeffs [ 0.041  0.     0.    -0.     0.     0.     0.015  0.   ] | 57,312 tok/s | 371.6s (eta 2487s)
step 1350/10000 | lr 7.97e-04 | loss 1.3501 | ce 1.3483 | pde 0.00050 | thermo 0.10792 | quant 0.00051 | osc 0.0011 | val_bpb 2.012* | zeta 0.334 w0 1.117 | coeffs [ 0.042  0.     0.     0.    -0.     0.     0.015 -0.   ] | 57,281 tok/s | 386.1s (eta 2474s)
step 1400/10000 | lr 7.96e-04 | loss 1.3690 | ce 1.3672 | pde 0.00051 | thermo 0.10649 | quant 0.00047 | osc 0.0013 | val_bpb 1.998* | zeta 0.335 w0 1.118 | coeffs [ 0.043 -0.    -0.     0.     0.     0.     0.015 -0.   ] | 57,252 tok/s | 400.6s (eta 2461s)
step 1450/10000 | lr 7.95e-04 | loss 1.3500 | ce 1.3482 | pde 0.00052 | thermo 0.10633 | quant 0.00049 | osc 0.0007 | val_bpb 1.989* | zeta 0.336 w0 1.119 | coeffs [ 0.043  0.     0.    -0.     0.    -0.     0.015  0.   ] | 57,221 tok/s | 415.2s (eta 2448s)
step 1500/10000 | lr 7.94e-04 | loss 1.2977 | ce 1.2960 | pde 0.00053 | thermo 0.10610 | quant 0.00039 | osc 0.0006 | val_bpb 1.973* | zeta 0.336 w0 1.120 | coeffs [ 0.044  0.     0.     0.    -0.    -0.     0.015  0.   ] | 57,197 tok/s | 429.7s (eta 2435s)
step 1550/10000 | lr 7.93e-04 | loss 1.3243 | ce 1.3226 | pde 0.00051 | thermo 0.10589 | quant 0.00041 | osc 0.0008 | val_bpb 1.967* | zeta 0.336 w0 1.119 | coeffs [ 0.045 -0.    -0.    -0.     0.    -0.     0.014  0.   ] | 57,171 tok/s | 444.2s (eta 2422s)
step 1600/10000 | lr 7.91e-04 | loss 1.4224 | ce 1.4206 | pde 0.00067 | thermo 0.10867 | quant 0.00076 | osc 0.0015 | val_bpb 1.962* | zeta 0.337 w0 1.120 | coeffs [ 0.045 -0.     0.    -0.     0.     0.     0.014  0.   ] | 57,148 tok/s | 458.7s (eta 2408s)
step 1650/10000 | lr 7.90e-04 | loss 1.3189 | ce 1.3172 | pde 0.00046 | thermo 0.10647 | quant 0.00049 | osc 0.0010 | val_bpb 1.947* | zeta 0.338 w0 1.121 | coeffs [ 0.046  0.     0.     0.     0.    -0.     0.014  0.   ] | 57,123 tok/s | 473.2s (eta 2395s)
step 1700/10000 | lr 7.88e-04 | loss 1.2722 | ce 1.2705 | pde 0.00056 | thermo 0.10496 | quant 0.00038 | osc 0.0007 | val_bpb 1.947* | zeta 0.339 w0 1.122 | coeffs [ 0.046 -0.     0.    -0.    -0.     0.     0.014  0.   ] | 57,109 tok/s | 487.7s (eta 2381s)
step 1750/10000 | lr 7.86e-04 | loss 1.2480 | ce 1.2463 | pde 0.00041 | thermo 0.10488 | quant 0.00035 | osc 0.0012 | val_bpb 1.938* | zeta 0.340 w0 1.122 | coeffs [ 0.047 -0.     0.    -0.    -0.    -0.     0.014 -0.   ] | 57,097 tok/s | 502.2s (eta 2367s)
step 1800/10000 | lr 7.85e-04 | loss 1.2676 | ce 1.2659 | pde 0.00064 | thermo 0.10608 | quant 0.00043 | osc 0.0008 | val_bpb 1.932* | zeta 0.341 w0 1.122 | coeffs [ 0.047  0.    -0.    -0.    -0.     0.     0.013  0.   ] | 57,084 tok/s | 516.6s (eta 2354s)
step 1850/10000 | lr 7.83e-04 | loss 1.2381 | ce 1.2364 | pde 0.00043 | thermo 0.10603 | quant 0.00045 | osc 0.0005 | val_bpb 1.925* | zeta 0.341 w0 1.121 | coeffs [ 0.047 -0.     0.    -0.    -0.    -0.     0.013 -0.   ] | 57,073 tok/s | 531.1s (eta 2340s)
step 1900/10000 | lr 7.80e-04 | loss 1.3089 | ce 1.3072 | pde 0.00042 | thermo 0.10702 | quant 0.00053 | osc 0.0004 | val_bpb 1.910* | zeta 0.342 w0 1.121 | coeffs [ 0.048 -0.     0.     0.    -0.    -0.     0.013  0.   ] | 57,053 tok/s | 545.6s (eta 2326s)
step 1950/10000 | lr 7.78e-04 | loss 1.2727 | ce 1.2710 | pde 0.00039 | thermo 0.10560 | quant 0.00042 | osc 0.0003 | val_bpb 1.906* | zeta 0.342 w0 1.121 | coeffs [ 0.048  0.     0.    -0.     0.    -0.     0.012  0.   ] | 57,035 tok/s | 560.2s (eta 2312s)
step 2000/10000 | lr 7.76e-04 | loss 1.2203 | ce 1.2187 | pde 0.00038 | thermo 0.10630 | quant 0.00047 | osc 0.0002 | val_bpb 1.905* | zeta 0.342 w0 1.120 | coeffs [ 0.049  0.     0.    -0.     0.    -0.     0.012  0.   ] | 57,012 tok/s | 574.8s (eta 2299s)
step 2050/10000 | lr 7.73e-04 | loss 1.3183 | ce 1.3167 | pde 0.00039 | thermo 0.10654 | quant 0.00061 | osc 0.0002 | val_bpb 1.897* | zeta 0.342 w0 1.120 | coeffs [ 0.049  0.    -0.    -0.    -0.    -0.     0.012  0.   ] | 56,996 tok/s | 589.3s (eta 2285s)
step 2100/10000 | lr 7.71e-04 | loss 1.2680 | ce 1.2663 | pde 0.00037 | thermo 0.10721 | quant 0.00061 | osc 0.0001 | val_bpb 1.885* | zeta 0.342 w0 1.118 | coeffs [ 0.049 -0.    -0.    -0.     0.     0.     0.011  0.   ] | 56,987 tok/s | 603.8s (eta 2271s)
step 2150/10000 | lr 7.68e-04 | loss 1.2304 | ce 1.2287 | pde 0.00035 | thermo 0.10794 | quant 0.00069 | osc 0.0001 | val_bpb 1.890 | zeta 0.342 w0 1.118 | coeffs [ 0.05  -0.     0.    -0.     0.     0.     0.011  0.   ] | 56,979 tok/s | 618.2s (eta 2257s)
step 2200/10000 | lr 7.65e-04 | loss 1.2072 | ce 1.2055 | pde 0.00038 | thermo 0.10663 | quant 0.00048 | osc 0.0001 | val_bpb 1.880* | zeta 0.342 w0 1.117 | coeffs [ 0.05   0.     0.     0.    -0.    -0.     0.011  0.   ] | 56,975 tok/s | 632.6s (eta 2243s)
step 2250/10000 | lr 7.63e-04 | loss 1.1793 | ce 1.1777 | pde 0.00032 | thermo 0.10604 | quant 0.00046 | osc 0.0001 | val_bpb 1.876* | zeta 0.342 w0 1.116 | coeffs [0.05 0.   0.   0.   0.   0.   0.01 0.  ] | 56,968 tok/s | 647.1s (eta 2229s)
step 2300/10000 | lr 7.60e-04 | loss 1.1868 | ce 1.1852 | pde 0.00031 | thermo 0.10703 | quant 0.00063 | osc 0.0001 | val_bpb 1.871* | zeta 0.342 w0 1.116 | coeffs [ 0.05  0.   -0.   -0.    0.   -0.    0.01 -0.  ] | 56,974 tok/s | 661.4s (eta 2214s)
step 2350/10000 | lr 7.56e-04 | loss 1.2615 | ce 1.2598 | pde 0.00034 | thermo 0.10790 | quant 0.00063 | osc 0.0001 | val_bpb 1.871 | zeta 0.342 w0 1.115 | coeffs [ 0.051 -0.    -0.    -0.     0.     0.     0.01  -0.   ] | 56,982 tok/s | 675.7s (eta 2200s)
step 2400/10000 | lr 7.53e-04 | loss 1.2048 | ce 1.2032 | pde 0.00030 | thermo 0.10677 | quant 0.00054 | osc 0.0001 | val_bpb 1.866* | zeta 0.342 w0 1.114 | coeffs [ 0.051  0.     0.    -0.    -0.    -0.     0.009  0.   ] | 56,976 tok/s | 690.1s (eta 2185s)
step 2450/10000 | lr 7.50e-04 | loss 1.1680 | ce 1.1663 | pde 0.00039 | thermo 0.10599 | quant 0.00039 | osc 0.0001 | val_bpb 1.856* | zeta 0.342 w0 1.113 | coeffs [ 0.051  0.    -0.    -0.    -0.    -0.     0.009 -0.   ] | 56,970 tok/s | 704.6s (eta 2171s)
step 2500/10000 | lr 7.46e-04 | loss 1.2548 | ce 1.2532 | pde 0.00036 | thermo 0.10806 | quant 0.00063 | osc 0.0001 | val_bpb 1.847* | zeta 0.342 w0 1.112 | coeffs [ 0.051  0.     0.     0.    -0.    -0.     0.008  0.   ] | 56,964 tok/s | 719.1s (eta 2157s)
step 2550/10000 | lr 7.43e-04 | loss 1.2013 | ce 1.1997 | pde 0.00036 | thermo 0.10680 | quant 0.00055 | osc 0.0001 | val_bpb 1.842* | zeta 0.342 w0 1.111 | coeffs [ 0.051  0.    -0.     0.    -0.     0.     0.008  0.   ] | 56,958 tok/s | 733.5s (eta 2143s)
step 2600/10000 | lr 7.39e-04 | loss 1.1808 | ce 1.1792 | pde 0.00028 | thermo 0.10744 | quant 0.00063 | osc 0.0001 | val_bpb 1.838* | zeta 0.342 w0 1.110 | coeffs [ 0.052 -0.    -0.    -0.    -0.    -0.     0.007 -0.   ] | 56,952 tok/s | 748.0s (eta 2129s)
step 2650/10000 | lr 7.35e-04 | loss 1.2368 | ce 1.2352 | pde 0.00029 | thermo 0.10706 | quant 0.00059 | osc 0.0002 | val_bpb 1.839 | zeta 0.342 w0 1.109 | coeffs [ 0.052 -0.    -0.    -0.     0.     0.     0.007  0.   ] | 56,947 tok/s | 762.4s (eta 2115s)
step 2700/10000 | lr 7.32e-04 | loss 1.2263 | ce 1.2247 | pde 0.00029 | thermo 0.10699 | quant 0.00061 | osc 0.0004 | val_bpb 1.828* | zeta 0.342 w0 1.108 | coeffs [ 0.052  0.     0.    -0.     0.    -0.     0.006 -0.   ] | 56,942 tok/s | 776.9s (eta 2100s)
step 2750/10000 | lr 7.28e-04 | loss 1.1939 | ce 1.1922 | pde 0.00029 | thermo 0.10803 | quant 0.00071 | osc 0.0010 | val_bpb 1.832 | zeta 0.343 w0 1.108 | coeffs [ 0.052  0.    -0.    -0.    -0.    -0.     0.006  0.   ] | 56,937 tok/s | 791.3s (eta 2086s)
step 2800/10000 | lr 7.24e-04 | loss 1.1822 | ce 1.1805 | pde 0.00028 | thermo 0.10877 | quant 0.00101 | osc 0.0010 | val_bpb 1.828* | zeta 0.344 w0 1.108 | coeffs [ 0.052 -0.     0.    -0.     0.    -0.     0.006 -0.   ] | 56,934 tok/s | 805.8s (eta 2072s)
step 2850/10000 | lr 7.19e-04 | loss 1.1601 | ce 1.1584 | pde 0.00044 | thermo 0.10850 | quant 0.00070 | osc 0.0014 | val_bpb 1.821* | zeta 0.344 w0 1.108 | coeffs [ 0.052  0.    -0.    -0.     0.     0.     0.005  0.   ] | 56,929 tok/s | 820.2s (eta 2058s)
step 2900/10000 | lr 7.15e-04 | loss 1.1726 | ce 1.1710 | pde 0.00024 | thermo 0.10731 | quant 0.00066 | osc 0.0014 | val_bpb 1.820* | zeta 0.346 w0 1.109 | coeffs [ 0.052 -0.    -0.    -0.    -0.    -0.     0.004 -0.   ] | 56,924 tok/s | 834.7s (eta 2044s)
step 2950/10000 | lr 7.11e-04 | loss 1.1895 | ce 1.1879 | pde 0.00026 | thermo 0.10750 | quant 0.00059 | osc 0.0011 | val_bpb 1.809* | zeta 0.348 w0 1.109 | coeffs [ 0.052 -0.    -0.    -0.     0.    -0.     0.004 -0.   ] | 56,920 tok/s | 849.1s (eta 2029s)
step 3000/10000 | lr 7.06e-04 | loss 1.1988 | ce 1.1972 | pde 0.00025 | thermo 0.10762 | quant 0.00072 | osc 0.0009 | val_bpb 1.810 | zeta 0.349 w0 1.109 | coeffs [ 0.052  0.     0.    -0.     0.     0.     0.003 -0.   ] | 56,913 tok/s | 863.6s (eta 2015s)
step 3050/10000 | lr 7.02e-04 | loss 1.2379 | ce 1.2363 | pde 0.00031 | thermo 0.10758 | quant 0.00060 | osc 0.0007 | val_bpb 1.798* | zeta 0.349 w0 1.109 | coeffs [ 0.052 -0.    -0.    -0.     0.    -0.     0.003 -0.   ] | 56,912 tok/s | 878.0s (eta 2001s)
step 3100/10000 | lr 6.97e-04 | loss 1.1559 | ce 1.1543 | pde 0.00024 | thermo 0.10677 | quant 0.00057 | osc 0.0006 | val_bpb 1.799 | zeta 0.350 w0 1.108 | coeffs [ 0.052 -0.    -0.    -0.    -0.     0.     0.002  0.   ] | 56,907 tok/s | 892.5s (eta 1987s)
step 3150/10000 | lr 6.93e-04 | loss 1.1537 | ce 1.1521 | pde 0.00024 | thermo 0.10846 | quant 0.00074 | osc 0.0005 | val_bpb 1.794* | zeta 0.350 w0 1.108 | coeffs [ 0.052  0.     0.     0.    -0.    -0.     0.002  0.   ] | 56,905 tok/s | 906.9s (eta 1972s)
step 3200/10000 | lr 6.88e-04 | loss 1.1779 | ce 1.1764 | pde 0.00028 | thermo 0.10787 | quant 0.00071 | osc 0.0004 | val_bpb 1.799 | zeta 0.351 w0 1.107 | coeffs [ 0.052  0.    -0.     0.    -0.    -0.     0.001 -0.   ] | 56,902 tok/s | 921.4s (eta 1958s)
step 3250/10000 | lr 6.83e-04 | loss 1.1868 | ce 1.1852 | pde 0.00022 | thermo 0.10886 | quant 0.00088 | osc 0.0003 | val_bpb 1.791* | zeta 0.351 w0 1.107 | coeffs [ 0.052 -0.    -0.    -0.    -0.     0.     0.001  0.   ] | 56,892 tok/s | 935.9s (eta 1944s)
step 3300/10000 | lr 6.78e-04 | loss 1.1247 | ce 1.1231 | pde 0.00026 | thermo 0.10810 | quant 0.00085 | osc 0.0003 | val_bpb 1.791 | zeta 0.352 w0 1.106 | coeffs [ 0.052  0.     0.     0.    -0.    -0.     0.     0.   ] | 56,899 tok/s | 950.2s (eta 1929s)
step 3350/10000 | lr 6.73e-04 | loss 1.1625 | ce 1.1610 | pde 0.00023 | thermo 0.10885 | quant 0.00077 | osc 0.0003 | val_bpb 1.787* | zeta 0.352 w0 1.105 | coeffs [ 0.052 -0.    -0.    -0.     0.     0.     0.     0.   ] | 56,918 tok/s | 964.3s (eta 1914s)
step 3400/10000 | lr 6.68e-04 | loss 1.2031 | ce 1.2016 | pde 0.00023 | thermo 0.10947 | quant 0.00086 | osc 0.0002 | val_bpb 1.782* | zeta 0.352 w0 1.105 | coeffs [ 0.052 -0.     0.     0.     0.    -0.    -0.    -0.   ] | 56,930 tok/s | 978.5s (eta 1899s)
step 3450/10000 | lr 6.62e-04 | loss 1.1387 | ce 1.1372 | pde 0.00022 | thermo 0.10810 | quant 0.00088 | osc 0.0002 | val_bpb 1.781* | zeta 0.353 w0 1.104 | coeffs [ 0.052  0.     0.     0.    -0.    -0.     0.    -0.   ] | 56,937 tok/s | 992.8s (eta 1885s)
step 3500/10000 | lr 6.57e-04 | loss 1.1398 | ce 1.1382 | pde 0.00034 | thermo 0.10869 | quant 0.00086 | osc 0.0002 | val_bpb 1.773* | zeta 0.353 w0 1.103 | coeffs [ 0.052  0.    -0.     0.     0.    -0.     0.    -0.   ] | 56,948 tok/s | 1006.9s (eta 1870s)
step 3550/10000 | lr 6.52e-04 | loss 1.1844 | ce 1.1829 | pde 0.00025 | thermo 0.10810 | quant 0.00071 | osc 0.0002 | val_bpb 1.772* | zeta 0.353 w0 1.102 | coeffs [ 0.052  0.    -0.    -0.     0.     0.    -0.    -0.   ] | 56,960 tok/s | 1021.1s (eta 1855s)
step 3600/10000 | lr 6.46e-04 | loss 1.1812 | ce 1.1796 | pde 0.00020 | thermo 0.10858 | quant 0.00094 | osc 0.0002 | val_bpb 1.768* | zeta 0.353 w0 1.102 | coeffs [ 0.052 -0.     0.     0.    -0.     0.     0.     0.   ] | 56,974 tok/s | 1035.2s (eta 1840s)
step 3650/10000 | lr 6.41e-04 | loss 1.1554 | ce 1.1539 | pde 0.00017 | thermo 0.10909 | quant 0.00104 | osc 0.0001 | val_bpb 1.768* | zeta 0.353 w0 1.101 | coeffs [ 0.052 -0.    -0.     0.     0.    -0.    -0.     0.   ] | 56,989 tok/s | 1049.4s (eta 1826s)
step 3700/10000 | lr 6.35e-04 | loss 1.1308 | ce 1.1293 | pde 0.00023 | thermo 0.10853 | quant 0.00098 | osc 0.0001 | val_bpb 1.764* | zeta 0.354 w0 1.100 | coeffs [ 0.052 -0.     0.    -0.     0.    -0.     0.    -0.   ] | 57,000 tok/s | 1063.5s (eta 1811s)
step 3750/10000 | lr 6.29e-04 | loss 1.1573 | ce 1.1558 | pde 0.00017 | thermo 0.10914 | quant 0.00097 | osc 0.0001 | val_bpb 1.760* | zeta 0.354 w0 1.099 | coeffs [ 0.052 -0.     0.     0.     0.     0.     0.    -0.   ] | 57,010 tok/s | 1077.7s (eta 1796s)
step 3800/10000 | lr 6.24e-04 | loss 1.1242 | ce 1.1226 | pde 0.00017 | thermo 0.11042 | quant 0.00117 | osc 0.0001 | val_bpb 1.768 | zeta 0.354 w0 1.099 | coeffs [ 0.052 -0.    -0.    -0.    -0.     0.    -0.     0.   ] | 57,021 tok/s | 1091.9s (eta 1781s)
step 3850/10000 | lr 6.18e-04 | loss 1.1855 | ce 1.1840 | pde 0.00019 | thermo 0.10912 | quant 0.00105 | osc 0.0001 | val_bpb 1.766 | zeta 0.354 w0 1.098 | coeffs [ 0.052 -0.     0.    -0.    -0.     0.    -0.    -0.   ] | 57,029 tok/s | 1106.1s (eta 1767s)
step 3900/10000 | lr 6.12e-04 | loss 1.1091 | ce 1.1075 | pde 0.00017 | thermo 0.10877 | quant 0.00121 | osc 0.0001 | val_bpb 1.760 | zeta 0.354 w0 1.097 | coeffs [ 0.052 -0.     0.     0.    -0.     0.     0.     0.   ] | 57,043 tok/s | 1120.2s (eta 1752s)
step 3950/10000 | lr 6.06e-04 | loss 1.1788 | ce 1.1773 | pde 0.00028 | thermo 0.10826 | quant 0.00111 | osc 0.0001 | val_bpb 1.755* | zeta 0.354 w0 1.096 | coeffs [ 0.052 -0.    -0.    -0.    -0.     0.    -0.     0.   ] | 57,058 tok/s | 1134.2s (eta 1737s)
step 4000/10000 | lr 6.00e-04 | loss 1.1550 | ce 1.1535 | pde 0.00016 | thermo 0.10820 | quant 0.00108 | osc 0.0001 | val_bpb 1.754* | zeta 0.354 w0 1.096 | coeffs [ 0.051 -0.     0.    -0.    -0.    -0.     0.    -0.   ] | 57,069 tok/s | 1148.4s (eta 1723s)
step 4050/10000 | lr 5.94e-04 | loss 1.1316 | ce 1.1301 | pde 0.00013 | thermo 0.10727 | quant 0.00130 | osc 0.0001 | val_bpb 1.752* | zeta 0.354 w0 1.095 | coeffs [ 0.051 -0.     0.     0.     0.    -0.     0.     0.   ] | 57,079 tok/s | 1162.5s (eta 1708s)
step 4100/10000 | lr 5.88e-04 | loss 1.1516 | ce 1.1500 | pde 0.00017 | thermo 0.10659 | quant 0.00142 | osc 0.0001 | val_bpb 1.748* | zeta 0.354 w0 1.095 | coeffs [ 0.051 -0.    -0.     0.     0.    -0.    -0.     0.   ] | 57,088 tok/s | 1176.7s (eta 1693s)
step 4150/10000 | lr 5.82e-04 | loss 1.2103 | ce 1.2088 | pde 0.00012 | thermo 0.10487 | quant 0.00209 | osc 0.0001 | val_bpb 1.750 | zeta 0.354 w0 1.094 | coeffs [ 0.051 -0.    -0.     0.    -0.    -0.     0.    -0.   ] | 57,097 tok/s | 1190.8s (eta 1679s)
step 4200/10000 | lr 5.75e-04 | loss 1.1393 | ce 1.1378 | pde 0.00010 | thermo 0.10085 | quant 0.00300 | osc 0.0001 | val_bpb 1.744* | zeta 0.354 w0 1.094 | coeffs [ 0.051  0.    -0.     0.     0.    -0.     0.     0.   ] | 57,109 tok/s | 1204.9s (eta 1664s)
step 4250/10000 | lr 5.69e-04 | loss 1.1384 | ce 1.1370 | pde 0.00008 | thermo 0.09239 | quant 0.00551 | osc 0.0001 | val_bpb 1.741* | zeta 0.354 w0 1.095 | coeffs [ 0.05  0.   -0.   -0.    0.    0.    0.    0.  ] | 57,118 tok/s | 1219.1s (eta 1649s)
step 4300/10000 | lr 5.63e-04 | loss 1.0780 | ce 1.0768 | pde 0.00008 | thermo 0.06907 | quant 0.01445 | osc 0.0001 | val_bpb 1.742 | zeta 0.354 w0 1.096 | coeffs [ 0.05  0.   -0.    0.   -0.   -0.    0.   -0.  ] | 57,129 tok/s | 1233.2s (eta 1635s)
step 4350/10000 | lr 5.56e-04 | loss 1.1414 | ce 1.1404 | pde 0.00014 | thermo 0.04178 | quant 0.02913 | osc 0.0001 | val_bpb 1.739* | zeta 0.353 w0 1.098 | coeffs [ 0.05  0.   -0.    0.    0.   -0.    0.    0.  ] | 57,140 tok/s | 1247.3s (eta 1620s)
step 4400/10000 | lr 5.50e-04 | loss 1.1436 | ce 1.1426 | pde 0.00007 | thermo 0.03149 | quant 0.04006 | osc 0.0001 | val_bpb 1.737* | zeta 0.353 w0 1.099 | coeffs [ 0.049  0.     0.     0.     0.    -0.    -0.     0.   ] | 57,150 tok/s | 1261.4s (eta 1605s)
step 4450/10000 | lr 5.43e-04 | loss 1.1233 | ce 1.1223 | pde 0.00014 | thermo 0.02864 | quant 0.04306 | osc 0.0001 | val_bpb 1.734* | zeta 0.353 w0 1.099 | coeffs [ 0.049 -0.     0.    -0.     0.     0.     0.    -0.   ] | 57,149 tok/s | 1275.8s (eta 1591s)
step 4500/10000 | lr 5.37e-04 | loss 1.1181 | ce 1.1172 | pde 0.00016 | thermo 0.02627 | quant 0.04856 | osc 0.0001 | val_bpb 1.733* | zeta 0.352 w0 1.099 | coeffs [ 0.048 -0.    -0.     0.    -0.     0.     0.     0.   ] | 57,156 tok/s | 1289.9s (eta 1577s)
step 4550/10000 | lr 5.30e-04 | loss 1.1053 | ce 1.1044 | pde 0.00004 | thermo 0.02657 | quant 0.04751 | osc 0.0001 | val_bpb 1.732* | zeta 0.352 w0 1.099 | coeffs [ 0.047 -0.     0.     0.    -0.     0.    -0.     0.   ] | 57,163 tok/s | 1304.1s (eta 1562s)
step 4600/10000 | lr 5.24e-04 | loss 1.0404 | ce 1.0395 | pde 0.00004 | thermo 0.02465 | quant 0.05016 | osc 0.0001 | val_bpb 1.732* | zeta 0.352 w0 1.100 | coeffs [ 0.046 -0.    -0.    -0.    -0.    -0.     0.    -0.   ] | 57,172 tok/s | 1318.2s (eta 1547s)
step 4650/10000 | lr 5.17e-04 | loss 1.1281 | ce 1.1272 | pde 0.00010 | thermo 0.02255 | quant 0.05423 | osc 0.0001 | val_bpb 1.733 | zeta 0.351 w0 1.099 | coeffs [ 0.045  0.     0.     0.    -0.     0.    -0.     0.   ] | 57,181 tok/s | 1332.3s (eta 1533s)
step 4700/10000 | lr 5.10e-04 | loss 1.0819 | ce 1.0810 | pde 0.00006 | thermo 0.02804 | quant 0.04535 | osc 0.0001 | val_bpb 1.733 | zeta 0.351 w0 1.099 | coeffs [ 0.045  0.    -0.     0.    -0.     0.    -0.     0.   ] | 57,192 tok/s | 1346.4s (eta 1518s)
step 4750/10000 | lr 5.04e-04 | loss 1.1507 | ce 1.1498 | pde 0.00006 | thermo 0.02285 | quant 0.05255 | osc 0.0001 | val_bpb 1.728* | zeta 0.351 w0 1.099 | coeffs [ 0.044 -0.    -0.     0.     0.    -0.    -0.    -0.   ] | 57,202 tok/s | 1360.5s (eta 1504s)
step 4800/10000 | lr 4.97e-04 | loss 1.0904 | ce 1.0895 | pde 0.00008 | thermo 0.02434 | quant 0.04966 | osc 0.0001 | val_bpb 1.724* | zeta 0.351 w0 1.099 | coeffs [ 0.043  0.     0.    -0.     0.    -0.     0.    -0.   ] | 57,211 tok/s | 1374.6s (eta 1489s)
step 4850/10000 | lr 4.90e-04 | loss 1.1361 | ce 1.1352 | pde 0.00009 | thermo 0.02375 | quant 0.04952 | osc 0.0002 | val_bpb 1.720* | zeta 0.351 w0 1.099 | coeffs [ 0.042 -0.    -0.    -0.    -0.    -0.    -0.    -0.   ] | 57,220 tok/s | 1388.7s (eta 1475s)
step 4900/10000 | lr 4.83e-04 | loss 1.1087 | ce 1.1078 | pde 0.00005 | thermo 0.02127 | quant 0.05623 | osc 0.0004 | val_bpb 1.723 | zeta 0.350 w0 1.099 | coeffs [ 0.041  0.    -0.     0.     0.    -0.     0.     0.   ] | 57,229 tok/s | 1402.8s (eta 1460s)
step 4950/10000 | lr 4.76e-04 | loss 1.1380 | ce 1.1370 | pde 0.00008 | thermo 0.02298 | quant 0.05082 | osc 0.0013 | val_bpb 1.723 | zeta 0.351 w0 1.100 | coeffs [ 0.041 -0.    -0.    -0.     0.     0.    -0.     0.   ] | 57,238 tok/s | 1416.9s (eta 1446s)
step 5000/10000 | lr 4.69e-04 | loss 1.0622 | ce 1.0612 | pde 0.00009 | thermo 0.02361 | quant 0.05254 | osc 0.0019 | val_bpb 1.723 | zeta 0.353 w0 1.102 | coeffs [ 0.04  0.    0.   -0.   -0.   -0.    0.    0.  ] | 57,247 tok/s | 1431.0s (eta 1431s)
step 5050/10000 | lr 4.63e-04 | loss 1.0556 | ce 1.0546 | pde 0.00006 | thermo 0.02416 | quant 0.05063 | osc 0.0017 | val_bpb 1.722 | zeta 0.355 w0 1.104 | coeffs [ 0.039 -0.     0.    -0.     0.     0.    -0.     0.   ] | 57,256 tok/s | 1445.1s (eta 1416s)
step 5100/10000 | lr 4.56e-04 | loss 1.0582 | ce 1.0573 | pde 0.00004 | thermo 0.02243 | quant 0.05236 | osc 0.0016 | val_bpb 1.720 | zeta 0.357 w0 1.105 | coeffs [ 0.038  0.    -0.    -0.     0.     0.    -0.     0.   ] | 57,266 tok/s | 1459.1s (eta 1402s)
step 5150/10000 | lr 4.49e-04 | loss 1.1272 | ce 1.1262 | pde 0.00004 | thermo 0.02282 | quant 0.05209 | osc 0.0015 | val_bpb 1.713* | zeta 0.359 w0 1.107 | coeffs [ 0.037 -0.    -0.     0.     0.     0.    -0.     0.   ] | 57,274 tok/s | 1473.2s (eta 1387s)
step 5200/10000 | lr 4.42e-04 | loss 1.0708 | ce 1.0698 | pde 0.00003 | thermo 0.02197 | quant 0.05350 | osc 0.0018 | val_bpb 1.714 | zeta 0.360 w0 1.108 | coeffs [ 0.036  0.     0.    -0.    -0.    -0.    -0.    -0.   ] | 57,281 tok/s | 1487.4s (eta 1373s)
step 5250/10000 | lr 4.35e-04 | loss 1.1628 | ce 1.1618 | pde 0.00004 | thermo 0.02139 | quant 0.05408 | osc 0.0017 | val_bpb 1.714 | zeta 0.362 w0 1.110 | coeffs [ 0.035 -0.     0.     0.    -0.     0.    -0.     0.   ] | 57,290 tok/s | 1501.4s (eta 1358s)
step 5300/10000 | lr 4.28e-04 | loss 1.0938 | ce 1.0928 | pde 0.00004 | thermo 0.02042 | quant 0.05720 | osc 0.0016 | val_bpb 1.715 | zeta 0.364 w0 1.112 | coeffs [ 0.034  0.    -0.     0.    -0.    -0.     0.    -0.   ] | 57,298 tok/s | 1515.5s (eta 1344s)
step 5350/10000 | lr 4.21e-04 | loss 1.1613 | ce 1.1604 | pde 0.00003 | thermo 0.02172 | quant 0.05412 | osc 0.0015 | val_bpb 1.711* | zeta 0.366 w0 1.113 | coeffs [ 0.033 -0.    -0.    -0.    -0.    -0.    -0.     0.   ] | 57,306 tok/s | 1529.6s (eta 1329s)
step 5400/10000 | lr 4.14e-04 | loss 1.1558 | ce 1.1549 | pde 0.00003 | thermo 0.02303 | quant 0.05207 | osc 0.0013 | val_bpb 1.710* | zeta 0.367 w0 1.114 | coeffs [ 0.032  0.     0.     0.    -0.    -0.     0.    -0.   ] | 57,313 tok/s | 1543.7s (eta 1315s)
step 5450/10000 | lr 4.07e-04 | loss 1.0895 | ce 1.0886 | pde 0.00004 | thermo 0.02227 | quant 0.05233 | osc 0.0012 | val_bpb 1.710* | zeta 0.369 w0 1.115 | coeffs [ 0.031 -0.     0.     0.     0.    -0.    -0.     0.   ] | 57,314 tok/s | 1557.9s (eta 1301s)
step 5500/10000 | lr 4.00e-04 | loss 1.1059 | ce 1.1050 | pde 0.00003 | thermo 0.02067 | quant 0.05569 | osc 0.0011 | val_bpb 1.715 | zeta 0.370 w0 1.116 | coeffs [ 0.031  0.    -0.     0.    -0.     0.    -0.    -0.   ] | 57,318 tok/s | 1572.1s (eta 1286s)
step 5550/10000 | lr 3.93e-04 | loss 1.1337 | ce 1.1328 | pde 0.00006 | thermo 0.02040 | quant 0.05609 | osc 0.0010 | val_bpb 1.707* | zeta 0.371 w0 1.117 | coeffs [ 0.03 -0.   -0.    0.    0.   -0.   -0.    0.  ] | 57,321 tok/s | 1586.3s (eta 1272s)
step 5600/10000 | lr 3.86e-04 | loss 1.0304 | ce 1.0295 | pde 0.00003 | thermo 0.01957 | quant 0.05891 | osc 0.0009 | val_bpb 1.708 | zeta 0.372 w0 1.118 | coeffs [ 0.029  0.     0.    -0.    -0.    -0.    -0.    -0.   ] | 57,328 tok/s | 1600.5s (eta 1258s)
step 5650/10000 | lr 3.79e-04 | loss 1.1247 | ce 1.1238 | pde 0.00005 | thermo 0.02068 | quant 0.05555 | osc 0.0008 | val_bpb 1.705* | zeta 0.373 w0 1.119 | coeffs [ 0.028 -0.     0.     0.     0.     0.    -0.     0.   ] | 57,335 tok/s | 1614.5s (eta 1243s)
step 5700/10000 | lr 3.72e-04 | loss 1.0832 | ce 1.0823 | pde 0.00003 | thermo 0.02141 | quant 0.05519 | osc 0.0007 | val_bpb 1.700* | zeta 0.374 w0 1.119 | coeffs [ 0.027  0.    -0.    -0.    -0.     0.     0.     0.   ] | 57,341 tok/s | 1628.7s (eta 1229s)
step 5750/10000 | lr 3.65e-04 | loss 1.1318 | ce 1.1309 | pde 0.00004 | thermo 0.02126 | quant 0.05446 | osc 0.0006 | val_bpb 1.704 | zeta 0.375 w0 1.120 | coeffs [ 0.026 -0.    -0.    -0.    -0.    -0.    -0.    -0.   ] | 57,347 tok/s | 1642.8s (eta 1214s)
step 5800/10000 | lr 3.58e-04 | loss 1.0876 | ce 1.0867 | pde 0.00010 | thermo 0.01960 | quant 0.05803 | osc 0.0006 | val_bpb 1.704 | zeta 0.375 w0 1.120 | coeffs [ 0.025  0.     0.    -0.     0.    -0.    -0.    -0.   ] | 57,352 tok/s | 1656.9s (eta 1200s)
step 5850/10000 | lr 3.51e-04 | loss 1.0248 | ce 1.0239 | pde 0.00002 | thermo 0.02082 | quant 0.05593 | osc 0.0005 | val_bpb 1.707 | zeta 0.376 w0 1.121 | coeffs [ 0.024  0.     0.    -0.     0.     0.     0.     0.   ] | 57,358 tok/s | 1671.0s (eta 1185s)
step 5900/10000 | lr 3.44e-04 | loss 1.0623 | ce 1.0614 | pde 0.00002 | thermo 0.02029 | quant 0.05659 | osc 0.0005 | val_bpb 1.696* | zeta 0.376 w0 1.121 | coeffs [ 0.023 -0.    -0.    -0.     0.    -0.     0.    -0.   ] | 57,364 tok/s | 1685.1s (eta 1171s)
step 5950/10000 | lr 3.37e-04 | loss 1.0756 | ce 1.0747 | pde 0.00002 | thermo 0.02051 | quant 0.05673 | osc 0.0004 | val_bpb 1.697 | zeta 0.377 w0 1.122 | coeffs [ 0.022  0.    -0.     0.     0.     0.    -0.    -0.   ] | 57,370 tok/s | 1699.2s (eta 1157s)
step 6000/10000 | lr 3.31e-04 | loss 1.1376 | ce 1.1367 | pde 0.00002 | thermo 0.01852 | quant 0.06012 | osc 0.0004 | val_bpb 1.696* | zeta 0.377 w0 1.122 | coeffs [ 0.021 -0.     0.    -0.    -0.    -0.     0.    -0.   ] | 57,376 tok/s | 1713.3s (eta 1142s)
step 6050/10000 | lr 3.24e-04 | loss 1.1068 | ce 1.1059 | pde 0.00003 | thermo 0.02068 | quant 0.05633 | osc 0.0004 | val_bpb 1.695* | zeta 0.378 w0 1.122 | coeffs [ 0.02  0.    0.    0.   -0.    0.    0.    0.  ] | 57,382 tok/s | 1727.4s (eta 1128s)
step 6100/10000 | lr 3.17e-04 | loss 1.1312 | ce 1.1304 | pde 0.00006 | thermo 0.02234 | quant 0.05333 | osc 0.0003 | val_bpb 1.695 | zeta 0.378 w0 1.122 | coeffs [ 0.019  0.    -0.    -0.    -0.    -0.    -0.    -0.   ] | 57,385 tok/s | 1741.6s (eta 1113s)
step 6150/10000 | lr 3.10e-04 | loss 1.1042 | ce 1.1033 | pde 0.00003 | thermo 0.02110 | quant 0.05529 | osc 0.0003 | val_bpb 1.694* | zeta 0.378 w0 1.123 | coeffs [ 0.018 -0.    -0.    -0.     0.     0.    -0.     0.   ] | 57,382 tok/s | 1756.0s (eta 1099s)
step 6200/10000 | lr 3.03e-04 | loss 1.1449 | ce 1.1441 | pde 0.00003 | thermo 0.02001 | quant 0.05570 | osc 0.0003 | val_bpb 1.689* | zeta 0.379 w0 1.123 | coeffs [ 0.017  0.     0.     0.     0.     0.    -0.    -0.   ] | 57,378 tok/s | 1770.4s (eta 1085s)
step 6250/10000 | lr 2.96e-04 | loss 1.0825 | ce 1.0816 | pde 0.00003 | thermo 0.02165 | quant 0.05514 | osc 0.0003 | val_bpb 1.695 | zeta 0.379 w0 1.123 | coeffs [ 0.016 -0.     0.     0.    -0.     0.    -0.     0.   ] | 57,375 tok/s | 1784.7s (eta 1071s)
step 6300/10000 | lr 2.90e-04 | loss 1.0706 | ce 1.0697 | pde 0.00002 | thermo 0.01971 | quant 0.05772 | osc 0.0002 | val_bpb 1.689* | zeta 0.379 w0 1.123 | coeffs [ 0.015 -0.    -0.     0.    -0.     0.    -0.    -0.   ] | 57,380 tok/s | 1798.9s (eta 1056s)
step 6350/10000 | lr 2.83e-04 | loss 1.0914 | ce 1.0906 | pde 0.00002 | thermo 0.01956 | quant 0.05773 | osc 0.0002 | val_bpb 1.688* | zeta 0.379 w0 1.124 | coeffs [ 0.013  0.    -0.    -0.     0.     0.     0.     0.   ] | 57,385 tok/s | 1813.0s (eta 1042s)
step 6400/10000 | lr 2.76e-04 | loss 1.0955 | ce 1.0946 | pde 0.00003 | thermo 0.02018 | quant 0.05673 | osc 0.0002 | val_bpb 1.687* | zeta 0.380 w0 1.124 | coeffs [ 0.012 -0.     0.     0.     0.    -0.     0.    -0.   ] | 57,390 tok/s | 1827.1s (eta 1028s)
step 6450/10000 | lr 2.70e-04 | loss 1.0853 | ce 1.0845 | pde 0.00002 | thermo 0.01971 | quant 0.05762 | osc 0.0002 | val_bpb 1.689 | zeta 0.380 w0 1.124 | coeffs [ 0.011  0.     0.    -0.    -0.     0.    -0.     0.   ] | 57,396 tok/s | 1841.2s (eta 1013s)
step 6500/10000 | lr 2.63e-04 | loss 1.0749 | ce 1.0741 | pde 0.00002 | thermo 0.01957 | quant 0.05790 | osc 0.0002 | val_bpb 1.688 | zeta 0.380 w0 1.124 | coeffs [ 0.01  0.   -0.    0.    0.    0.    0.    0.  ] | 57,401 tok/s | 1855.3s (eta 999s)
step 6550/10000 | lr 2.57e-04 | loss 1.0824 | ce 1.0816 | pde 0.00002 | thermo 0.01957 | quant 0.05944 | osc 0.0002 | val_bpb 1.685* | zeta 0.380 w0 1.124 | coeffs [ 0.009  0.    -0.    -0.    -0.     0.    -0.    -0.   ] | 57,407 tok/s | 1869.4s (eta 985s)
step 6600/10000 | lr 2.50e-04 | loss 1.1096 | ce 1.1088 | pde 0.00002 | thermo 0.02063 | quant 0.05596 | osc 0.0002 | val_bpb 1.680* | zeta 0.380 w0 1.124 | coeffs [ 0.008 -0.     0.    -0.    -0.    -0.     0.    -0.   ] | 57,412 tok/s | 1883.5s (eta 970s)
step 6650/10000 | lr 2.44e-04 | loss 1.0487 | ce 1.0478 | pde 0.00002 | thermo 0.01872 | quant 0.05922 | osc 0.0001 | val_bpb 1.683 | zeta 0.380 w0 1.124 | coeffs [ 0.007 -0.     0.    -0.     0.     0.     0.     0.   ] | 57,417 tok/s | 1897.6s (eta 956s)
step 6700/10000 | lr 2.37e-04 | loss 1.1264 | ce 1.1256 | pde 0.00003 | thermo 0.01868 | quant 0.05921 | osc 0.0001 | val_bpb 1.686 | zeta 0.380 w0 1.124 | coeffs [ 0.006 -0.    -0.    -0.     0.    -0.     0.    -0.   ] | 57,422 tok/s | 1911.7s (eta 942s)
step 6750/10000 | lr 2.31e-04 | loss 1.0692 | ce 1.0684 | pde 0.00004 | thermo 0.02048 | quant 0.05579 | osc 0.0001 | val_bpb 1.679* | zeta 0.380 w0 1.124 | coeffs [ 0.005 -0.    -0.    -0.     0.    -0.     0.     0.   ] | 57,428 tok/s | 1925.8s (eta 927s)
step 6800/10000 | lr 2.25e-04 | loss 1.0498 | ce 1.0490 | pde 0.00003 | thermo 0.01952 | quant 0.05794 | osc 0.0001 | val_bpb 1.680 | zeta 0.380 w0 1.124 | coeffs [ 0.004 -0.     0.    -0.     0.    -0.    -0.     0.   ] | 57,432 tok/s | 1939.9s (eta 913s)
step 6850/10000 | lr 2.18e-04 | loss 1.1059 | ce 1.1051 | pde 0.00003 | thermo 0.01951 | quant 0.05820 | osc 0.0001 | val_bpb 1.678* | zeta 0.380 w0 1.125 | coeffs [ 0.003  0.     0.    -0.    -0.     0.     0.    -0.   ] | 57,437 tok/s | 1954.0s (eta 899s)
step 6900/10000 | lr 2.12e-04 | loss 1.0477 | ce 1.0468 | pde 0.00002 | thermo 0.01950 | quant 0.05752 | osc 0.0001 | val_bpb 1.679 | zeta 0.380 w0 1.125 | coeffs [ 0.002  0.    -0.    -0.    -0.    -0.    -0.    -0.   ] | 57,442 tok/s | 1968.1s (eta 884s)
step 6950/10000 | lr 2.06e-04 | loss 1.1053 | ce 1.1045 | pde 0.00002 | thermo 0.01942 | quant 0.05853 | osc 0.0001 | val_bpb 1.679 | zeta 0.380 w0 1.124 | coeffs [ 0.001  0.    -0.    -0.    -0.     0.     0.     0.   ] | 57,446 tok/s | 1982.2s (eta 870s)
step 7000/10000 | lr 2.00e-04 | loss 1.0801 | ce 1.0793 | pde 0.00001 | thermo 0.01969 | quant 0.05737 | osc 0.0001 | val_bpb 1.676* | zeta 0.380 w0 1.124 | coeffs [ 0. -0.  0. -0.  0.  0.  0. -0.] | 57,451 tok/s | 1996.3s (eta 856s)
step 7050/10000 | lr 1.94e-04 | loss 1.0714 | ce 1.0705 | pde 0.00002 | thermo 0.01944 | quant 0.05835 | osc 0.0001 | val_bpb 1.674* | zeta 0.380 w0 1.124 | coeffs [-0.  0.  0. -0.  0.  0. -0.  0.] | 57,455 tok/s | 2010.4s (eta 841s)
step 7100/10000 | lr 1.88e-04 | loss 1.1014 | ce 1.1006 | pde 0.00002 | thermo 0.01982 | quant 0.05733 | osc 0.0001 | val_bpb 1.675 | zeta 0.380 w0 1.124 | coeffs [ 0.  0.  0. -0. -0.  0. -0. -0.] | 57,460 tok/s | 2024.5s (eta 827s)
step 7150/10000 | lr 1.82e-04 | loss 1.1082 | ce 1.1074 | pde 0.00002 | thermo 0.01968 | quant 0.05788 | osc 0.0001 | val_bpb 1.673* | zeta 0.380 w0 1.124 | coeffs [-0. -0. -0. -0. -0.  0.  0.  0.] | 57,465 tok/s | 2038.6s (eta 813s)
step 7200/10000 | lr 1.76e-04 | loss 1.0688 | ce 1.0680 | pde 0.00001 | thermo 0.01866 | quant 0.05934 | osc 0.0001 | val_bpb 1.673* | zeta 0.380 w0 1.124 | coeffs [ 0. -0. -0. -0.  0. -0. -0.  0.] | 57,469 tok/s | 2052.7s (eta 798s)
step 7250/10000 | lr 1.71e-04 | loss 1.1183 | ce 1.1175 | pde 0.00002 | thermo 0.01868 | quant 0.05983 | osc 0.0001 | val_bpb 1.671* | zeta 0.380 w0 1.123 | coeffs [ 0. -0.  0.  0.  0.  0. -0.  0.] | 57,473 tok/s | 2066.8s (eta 784s)
step 7300/10000 | lr 1.65e-04 | loss 1.0622 | ce 1.0613 | pde 0.00002 | thermo 0.01924 | quant 0.05782 | osc 0.0001 | val_bpb 1.671* | zeta 0.380 w0 1.123 | coeffs [ 0.  0. -0.  0. -0.  0. -0.  0.] | 57,477 tok/s | 2080.9s (eta 770s)
step 7350/10000 | lr 1.59e-04 | loss 1.1286 | ce 1.1277 | pde 0.00002 | thermo 0.01972 | quant 0.05772 | osc 0.0001 | val_bpb 1.670* | zeta 0.380 w0 1.124 | coeffs [ 0. -0. -0.  0.  0. -0.  0. -0.] | 57,481 tok/s | 2095.0s (eta 755s)
step 7400/10000 | lr 1.54e-04 | loss 1.0731 | ce 1.0723 | pde 0.00001 | thermo 0.01943 | quant 0.05833 | osc 0.0001 | val_bpb 1.672 | zeta 0.380 w0 1.124 | coeffs [-0.  0. -0. -0. -0.  0.  0.  0.] | 57,485 tok/s | 2109.1s (eta 741s)
step 7450/10000 | lr 1.48e-04 | loss 1.0388 | ce 1.0380 | pde 0.00001 | thermo 0.01902 | quant 0.05927 | osc 0.0001 | val_bpb 1.666* | zeta 0.380 w0 1.124 | coeffs [-0.  0. -0.  0.  0. -0.  0.  0.] | 57,489 tok/s | 2123.2s (eta 727s)
step 7500/10000 | lr 1.43e-04 | loss 1.0737 | ce 1.0729 | pde 0.00001 | thermo 0.01922 | quant 0.05836 | osc 0.0001 | val_bpb 1.672 | zeta 0.380 w0 1.124 | coeffs [ 0.  0. -0.  0.  0.  0. -0.  0.] | 57,492 tok/s | 2137.3s (eta 712s)
step 7550/10000 | lr 1.38e-04 | loss 1.0304 | ce 1.0296 | pde 0.00001 | thermo 0.01930 | quant 0.05819 | osc 0.0001 | val_bpb 1.671 | zeta 0.380 w0 1.123 | coeffs [ 0. -0. -0.  0. -0. -0.  0.  0.] | 57,496 tok/s | 2151.4s (eta 698s)
step 7600/10000 | lr 1.32e-04 | loss 1.0989 | ce 1.0981 | pde 0.00002 | thermo 0.01942 | quant 0.05740 | osc 0.0001 | val_bpb 1.668 | zeta 0.380 w0 1.123 | coeffs [-0. -0. -0. -0.  0. -0. -0.  0.] | 57,500 tok/s | 2165.5s (eta 684s)
step 7650/10000 | lr 1.27e-04 | loss 1.0588 | ce 1.0580 | pde 0.00001 | thermo 0.01985 | quant 0.05734 | osc 0.0001 | val_bpb 1.667 | zeta 0.379 w0 1.123 | coeffs [ 0. -0. -0.  0. -0.  0.  0.  0.] | 57,505 tok/s | 2179.6s (eta 670s)
step 7700/10000 | lr 1.22e-04 | loss 1.0573 | ce 1.0565 | pde 0.00001 | thermo 0.01981 | quant 0.05734 | osc 0.0001 | val_bpb 1.669 | zeta 0.380 w0 1.123 | coeffs [-0. -0. -0. -0. -0. -0.  0.  0.] | 57,509 tok/s | 2193.7s (eta 655s)
step 7750/10000 | lr 1.17e-04 | loss 1.0936 | ce 1.0927 | pde 0.00001 | thermo 0.01879 | quant 0.05892 | osc 0.0001 | val_bpb 1.668 | zeta 0.380 w0 1.123 | coeffs [ 0. -0. -0. -0. -0. -0. -0.  0.] | 57,513 tok/s | 2207.8s (eta 641s)
step 7800/10000 | lr 1.12e-04 | loss 1.1227 | ce 1.1218 | pde 0.00001 | thermo 0.01920 | quant 0.05850 | osc 0.0001 | val_bpb 1.665* | zeta 0.379 w0 1.123 | coeffs [-0.  0. -0.  0. -0.  0.  0. -0.] | 57,517 tok/s | 2221.9s (eta 627s)
step 7850/10000 | lr 1.07e-04 | loss 1.0440 | ce 1.0432 | pde 0.00001 | thermo 0.01972 | quant 0.05720 | osc 0.0001 | val_bpb 1.664* | zeta 0.379 w0 1.123 | coeffs [ 0. -0. -0. -0.  0. -0.  0.  0.] | 57,520 tok/s | 2236.0s (eta 612s)
step 7900/10000 | lr 1.03e-04 | loss 1.0800 | ce 1.0791 | pde 0.00001 | thermo 0.01891 | quant 0.05827 | osc 0.0001 | val_bpb 1.665 | zeta 0.380 w0 1.123 | coeffs [ 0. -0.  0.  0.  0. -0.  0.  0.] | 57,523 tok/s | 2250.1s (eta 598s)
step 7950/10000 | lr 9.81e-05 | loss 1.0927 | ce 1.0919 | pde 0.00002 | thermo 0.01922 | quant 0.05853 | osc 0.0001 | val_bpb 1.664* | zeta 0.379 w0 1.123 | coeffs [-0.  0.  0.  0. -0. -0. -0.  0.] | 57,527 tok/s | 2264.2s (eta 584s)
step 8000/10000 | lr 9.36e-05 | loss 0.9506 | ce 0.9498 | pde 0.00001 | thermo 0.01860 | quant 0.05957 | osc 0.0001 | val_bpb 1.666 | zeta 0.379 w0 1.123 | coeffs [-0.  0.  0.  0. -0. -0.  0.  0.] | 57,530 tok/s | 2278.3s (eta 570s)
step 8050/10000 | lr 8.91e-05 | loss 1.0719 | ce 1.0710 | pde 0.00001 | thermo 0.01854 | quant 0.05926 | osc 0.0001 | val_bpb 1.666 | zeta 0.379 w0 1.122 | coeffs [-0. -0. -0. -0. -0.  0. -0. -0.] | 57,534 tok/s | 2292.4s (eta 555s)
step 8100/10000 | lr 8.48e-05 | loss 1.0512 | ce 1.0503 | pde 0.00001 | thermo 0.01968 | quant 0.05700 | osc 0.0001 | val_bpb 1.664* | zeta 0.379 w0 1.123 | coeffs [ 0. -0. -0.  0.  0.  0. -0.  0.] | 57,538 tok/s | 2306.5s (eta 541s)
step 8150/10000 | lr 8.05e-05 | loss 1.0952 | ce 1.0944 | pde 0.00001 | thermo 0.01951 | quant 0.05737 | osc 0.0001 | val_bpb 1.665 | zeta 0.379 w0 1.123 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 57,540 tok/s | 2320.6s (eta 527s)
step 8200/10000 | lr 7.64e-05 | loss 1.0890 | ce 1.0882 | pde 0.00001 | thermo 0.01897 | quant 0.05953 | osc 0.0001 | val_bpb 1.662* | zeta 0.379 w0 1.122 | coeffs [ 0.  0. -0. -0. -0.  0.  0. -0.] | 57,544 tok/s | 2334.7s (eta 512s)
step 8250/10000 | lr 7.23e-05 | loss 1.0473 | ce 1.0465 | pde 0.00001 | thermo 0.01920 | quant 0.05821 | osc 0.0001 | val_bpb 1.662 | zeta 0.379 w0 1.122 | coeffs [ 0. -0. -0.  0.  0. -0. -0.  0.] | 57,547 tok/s | 2348.8s (eta 498s)
step 8300/10000 | lr 6.84e-05 | loss 1.0662 | ce 1.0654 | pde 0.00001 | thermo 0.01896 | quant 0.05833 | osc 0.0001 | val_bpb 1.661* | zeta 0.379 w0 1.122 | coeffs [-0.  0.  0. -0.  0.  0. -0. -0.] | 57,550 tok/s | 2362.9s (eta 484s)
step 8350/10000 | lr 6.45e-05 | loss 1.0455 | ce 1.0447 | pde 0.00001 | thermo 0.01915 | quant 0.05851 | osc 0.0001 | val_bpb 1.660* | zeta 0.379 w0 1.122 | coeffs [-0. -0. -0.  0.  0. -0.  0.  0.] | 57,553 tok/s | 2377.0s (eta 470s)
step 8400/10000 | lr 6.08e-05 | loss 1.1164 | ce 1.1156 | pde 0.00001 | thermo 0.01952 | quant 0.05746 | osc 0.0001 | val_bpb 1.660 | zeta 0.379 w0 1.122 | coeffs [ 0. -0. -0. -0.  0. -0.  0. -0.] | 57,556 tok/s | 2391.2s (eta 455s)
step 8450/10000 | lr 5.71e-05 | loss 1.1030 | ce 1.1022 | pde 0.00001 | thermo 0.01921 | quant 0.05904 | osc 0.0001 | val_bpb 1.660* | zeta 0.379 w0 1.122 | coeffs [ 0.  0.  0.  0. -0.  0. -0. -0.] | 57,558 tok/s | 2405.3s (eta 441s)
step 8500/10000 | lr 5.36e-05 | loss 1.1277 | ce 1.1269 | pde 0.00001 | thermo 0.01936 | quant 0.05846 | osc 0.0001 | val_bpb 1.660 | zeta 0.379 w0 1.122 | coeffs [-0. -0.  0.  0.  0.  0. -0.  0.] | 57,560 tok/s | 2419.5s (eta 427s)
step 8550/10000 | lr 5.02e-05 | loss 1.0165 | ce 1.0157 | pde 0.00001 | thermo 0.01912 | quant 0.05782 | osc 0.0001 | val_bpb 1.659* | zeta 0.379 w0 1.122 | coeffs [ 0.  0. -0. -0. -0. -0.  0. -0.] | 57,564 tok/s | 2433.5s (eta 413s)
step 8600/10000 | lr 4.68e-05 | loss 1.0402 | ce 1.0394 | pde 0.00001 | thermo 0.01887 | quant 0.05908 | osc 0.0001 | val_bpb 1.659* | zeta 0.379 w0 1.122 | coeffs [-0. -0. -0.  0.  0.  0.  0. -0.] | 57,567 tok/s | 2447.6s (eta 398s)
step 8650/10000 | lr 4.36e-05 | loss 1.0201 | ce 1.0193 | pde 0.00001 | thermo 0.01943 | quant 0.05786 | osc 0.0001 | val_bpb 1.658* | zeta 0.379 w0 1.122 | coeffs [ 0. -0.  0. -0.  0.  0.  0.  0.] | 57,570 tok/s | 2461.7s (eta 384s)
step 8700/10000 | lr 4.05e-05 | loss 1.0896 | ce 1.0888 | pde 0.00001 | thermo 0.01904 | quant 0.05858 | osc 0.0001 | val_bpb 1.660 | zeta 0.379 w0 1.122 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 57,573 tok/s | 2475.8s (eta 370s)
step 8750/10000 | lr 3.75e-05 | loss 1.0772 | ce 1.0764 | pde 0.00001 | thermo 0.01870 | quant 0.05920 | osc 0.0001 | val_bpb 1.658 | zeta 0.379 w0 1.122 | coeffs [ 0. -0.  0.  0.  0.  0. -0.  0.] | 57,576 tok/s | 2489.9s (eta 356s)
step 8800/10000 | lr 3.46e-05 | loss 1.0586 | ce 1.0578 | pde 0.00001 | thermo 0.01910 | quant 0.05906 | osc 0.0001 | val_bpb 1.658 | zeta 0.379 w0 1.122 | coeffs [ 0.  0. -0. -0.  0. -0.  0. -0.] | 57,579 tok/s | 2504.0s (eta 341s)
step 8850/10000 | lr 3.18e-05 | loss 1.0424 | ce 1.0416 | pde 0.00001 | thermo 0.01900 | quant 0.05829 | osc 0.0001 | val_bpb 1.657* | zeta 0.379 w0 1.121 | coeffs [-0. -0.  0. -0. -0.  0. -0.  0.] | 57,583 tok/s | 2518.1s (eta 327s)
step 8900/10000 | lr 2.91e-05 | loss 1.0621 | ce 1.0613 | pde 0.00001 | thermo 0.01868 | quant 0.05843 | osc 0.0001 | val_bpb 1.657 | zeta 0.379 w0 1.121 | coeffs [ 0.  0. -0.  0.  0.  0. -0. -0.] | 57,585 tok/s | 2532.2s (eta 313s)
step 8950/10000 | lr 2.66e-05 | loss 1.0359 | ce 1.0351 | pde 0.00001 | thermo 0.01889 | quant 0.05874 | osc 0.0000 | val_bpb 1.657 | zeta 0.379 w0 1.121 | coeffs [-0. -0. -0.  0. -0. -0. -0. -0.] | 57,589 tok/s | 2546.3s (eta 299s)
step 9000/10000 | lr 2.41e-05 | loss 1.0619 | ce 1.0610 | pde 0.00001 | thermo 0.01915 | quant 0.05791 | osc 0.0000 | val_bpb 1.656* | zeta 0.379 w0 1.121 | coeffs [ 0.  0.  0. -0.  0. -0.  0.  0.] | 57,592 tok/s | 2560.4s (eta 284s)
step 9050/10000 | lr 2.18e-05 | loss 1.0384 | ce 1.0376 | pde 0.00001 | thermo 0.01922 | quant 0.05753 | osc 0.0000 | val_bpb 1.657 | zeta 0.379 w0 1.121 | coeffs [ 0. -0. -0. -0. -0.  0. -0. -0.] | 57,591 tok/s | 2574.6s (eta 270s)
step 9100/10000 | lr 1.96e-05 | loss 1.0669 | ce 1.0661 | pde 0.00001 | thermo 0.01877 | quant 0.05898 | osc 0.0000 | val_bpb 1.657 | zeta 0.379 w0 1.122 | coeffs [-0.  0.  0.  0.  0.  0. -0.  0.] | 57,589 tok/s | 2589.0s (eta 256s)
step 9150/10000 | lr 1.75e-05 | loss 1.0347 | ce 1.0339 | pde 0.00001 | thermo 0.01890 | quant 0.05874 | osc 0.0000 | val_bpb 1.657 | zeta 0.379 w0 1.122 | coeffs [-0. -0.  0.  0. -0. -0. -0.  0.] | 57,590 tok/s | 2603.1s (eta 242s)
step 9200/10000 | lr 1.55e-05 | loss 1.0625 | ce 1.0616 | pde 0.00001 | thermo 0.01897 | quant 0.05888 | osc 0.0000 | val_bpb 1.656* | zeta 0.379 w0 1.122 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 57,592 tok/s | 2617.2s (eta 228s)
step 9250/10000 | lr 1.36e-05 | loss 1.0848 | ce 1.0840 | pde 0.00001 | thermo 0.01881 | quant 0.05887 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.122 | coeffs [-0. -0. -0.  0. -0.  0.  0. -0.] | 57,592 tok/s | 2631.5s (eta 213s)
step 9300/10000 | lr 1.19e-05 | loss 1.0527 | ce 1.0518 | pde 0.00001 | thermo 0.01908 | quant 0.05856 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.122 | coeffs [-0.  0.  0. -0.  0.  0.  0.  0.] | 57,594 tok/s | 2645.6s (eta 199s)
step 9350/10000 | lr 1.03e-05 | loss 1.0681 | ce 1.0673 | pde 0.00001 | thermo 0.01945 | quant 0.05750 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [-0. -0.  0.  0. -0. -0. -0.  0.] | 57,595 tok/s | 2659.8s (eta 185s)
step 9400/10000 | lr 8.74e-06 | loss 1.0671 | ce 1.0663 | pde 0.00001 | thermo 0.01891 | quant 0.05905 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [-0.  0. -0. -0.  0. -0. -0.  0.] | 57,591 tok/s | 2674.2s (eta 171s)
step 9450/10000 | lr 7.35e-06 | loss 1.1218 | ce 1.1210 | pde 0.00001 | thermo 0.01899 | quant 0.05904 | osc 0.0000 | val_bpb 1.656* | zeta 0.379 w0 1.121 | coeffs [ 0. -0.  0. -0. -0.  0.  0.  0.] | 57,590 tok/s | 2688.5s (eta 156s)
step 9500/10000 | lr 6.08e-06 | loss 1.0268 | ce 1.0259 | pde 0.00001 | thermo 0.01903 | quant 0.05839 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [-0.  0. -0. -0.  0.  0.  0. -0.] | 57,589 tok/s | 2702.8s (eta 142s)
step 9550/10000 | lr 4.92e-06 | loss 1.0314 | ce 1.0305 | pde 0.00001 | thermo 0.01905 | quant 0.05809 | osc 0.0000 | val_bpb 1.656* | zeta 0.379 w0 1.121 | coeffs [ 0. -0.  0.  0. -0. -0. -0. -0.] | 57,589 tok/s | 2716.9s (eta 128s)
step 9600/10000 | lr 3.89e-06 | loss 1.0077 | ce 1.0069 | pde 0.00001 | thermo 0.01900 | quant 0.05809 | osc 0.0000 | val_bpb 1.656* | zeta 0.379 w0 1.121 | coeffs [ 0.  0. -0.  0.  0. -0.  0. -0.] | 57,587 tok/s | 2731.3s (eta 114s)
step 9650/10000 | lr 2.98e-06 | loss 1.0609 | ce 1.0601 | pde 0.00001 | thermo 0.01882 | quant 0.05901 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [-0. -0.  0. -0. -0.  0.  0.  0.] | 57,587 tok/s | 2745.5s (eta 100s)
step 9700/10000 | lr 2.19e-06 | loss 1.1017 | ce 1.1008 | pde 0.00001 | thermo 0.01917 | quant 0.05777 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [-0.  0.  0.  0.  0.  0.  0. -0.] | 57,588 tok/s | 2759.7s (eta 85s)
step 9750/10000 | lr 1.52e-06 | loss 1.1002 | ce 1.0994 | pde 0.00001 | thermo 0.01917 | quant 0.05812 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [ 0. -0.  0.  0. -0. -0. -0.  0.] | 57,589 tok/s | 2773.9s (eta 71s)
step 9800/10000 | lr 9.74e-07 | loss 1.0634 | ce 1.0625 | pde 0.00001 | thermo 0.01892 | quant 0.05870 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [ 0. -0.  0. -0.  0.  0. -0.  0.] | 57,590 tok/s | 2788.0s (eta 57s)
step 9850/10000 | lr 5.48e-07 | loss 1.0179 | ce 1.0171 | pde 0.00001 | thermo 0.01904 | quant 0.05850 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [ 0.  0.  0.  0. -0. -0. -0.  0.] | 57,591 tok/s | 2802.2s (eta 43s)
step 9900/10000 | lr 2.44e-07 | loss 1.0510 | ce 1.0502 | pde 0.00001 | thermo 0.01908 | quant 0.05874 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [ 0. -0. -0. -0. -0.  0. -0. -0.] | 57,589 tok/s | 2816.5s (eta 28s)
step 9950/10000 | lr 6.09e-08 | loss 1.0672 | ce 1.0664 | pde 0.00001 | thermo 0.01872 | quant 0.05923 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [ 0.  0.  0. -0.  0.  0. -0. -0.] | 57,587 tok/s | 2830.9s (eta 14s)
step 10000/10000 | lr 0.00e+00 | loss 1.0868 | ce 1.0859 | pde 0.00001 | thermo 0.01902 | quant 0.05849 | osc 0.0000 | val_bpb 1.656 | zeta 0.379 w0 1.121 | coeffs [-0. -0.  0.  0.  0.  0.  0.  0.] | 57,589 tok/s | 2845.0s (eta 0s)

=== Training & Physics Summary ===
Best val_bpb: 1.656 (step 9600) | Total time: 2845.8s | Avg throughput: 57,573 tok/s
Generation: 320 bytes in 2902.4 ms (110 bytes/s)
Governing ODE: d^2u/dt^2 + 2*(0.3786)*(1.1215)*du/dt + (1.1215)^2*u (all pruned < 1e-3) + 0.15*tanh(neural_res) = forcing
Operator coeffs: u^3=+0.0000, u^2*du/dt=+0.0000, u*du/dt=-0.0000, |u|*du/dt=+0.0000, (du/dt)^3=+0.0000, sin(u)-u=-0.0000, u^2=+0.0000, |du/dt|*u=-0.0000
Architecture mix: 4 resonant blocks + 2 causal attention blocks
Scale 0 spectrum: gamma [0.0187..0.8191] | half-life [0.8..37.1] bytes | |omega| [0.050..1.303] rad/byte
Scale 1 spectrum: gamma [0.0073..0.5666] | half-life [1.2..94.6] bytes | |omega| [0.025..1.931] rad/byte
Scale 2 spectrum: gamma [0.0027..0.4303] | half-life [1.6..253.1] bytes | |omega| [0.012..2.607] rad/byte
Scale 3 spectrum: gamma [0.0014..0.3250] | half-life [2.1..502.1] bytes | |omega| [0.031..3.294] rad/byte
Adaptive physics regime by token type (mean across layers):
  alphanumeric (n=259): p_under=[0.430, 0.474, 0.422, 0.486] | delta_gamma=[-0.087, +0.203, +0.114, +0.229]
  whitespace   (n= 67): p_under=[0.121, 0.386, 0.530, 0.247] | delta_gamma=[+0.304, +0.385, +0.517, +0.472]
  punctuation  (n=  9): p_under=[0.310, 0.179, 0.255, 0.161] | delta_gamma=[+0.451, +0.466, +0.481, +0.561]

--- Generated Output (decoded UTF-8, errors replaced) ---
First Citizen:
My lord, I must hear that he has accomplished it,
Who sent his territory to see him with his duty.
Sir, who will be taken in order to see
Or he will and no sentence of one strip his
brother's former hearts, his bloody wretched
As far as he is a certain rule, and begged
To have wearied from his folly to his work.
