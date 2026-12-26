# Run summary (final results, corrected SCIsegV2 reference)

- RUN_MODE: full
- Device: cuda
- Seeds: [42, 43, 44]

## Cord segmentation
```
              task                     model  dice  dice_std   rve   asd   hd95    params  train_time_sec  peak_train_mem_mb  infer_latency_ms  peak_infer_mem_mb  dice_std_over_repeats  rve_std_over_repeats
      cord2d_sg_t1                 UNet2D_T1 0.965     0.019 0.033 0.166  1.000 4367641.0          499.24              784.0             2.310             68.895                    NaN                   NaN
      cord2d_sg_t2                 UNet2D_T2 0.939     0.006 0.051 0.304  1.000 4367641.0          959.90              767.1             1.644            343.782                    NaN                   NaN
cord2d_sg_t2_on_t1 UNet2D_T2_zero_shot_on_T1 0.565     0.137 0.476 3.191 12.146 4367641.0          959.90              767.1             1.644            343.782                    NaN                   NaN
         cord3d_sg                 UNet3D_T2 0.917     0.018 0.040 0.529  1.986 1401265.0           94.53              906.3             3.745           1229.998                    NaN                   NaN
        cord_instr             UNet2D_T2_CSM 0.475     0.236 0.385 5.316 16.722 4367641.0          959.90              767.1             1.644            343.782                    NaN                   NaN
        cord_instr        UNet2D_T2_Controls 0.606     0.159 0.291 2.514 11.200 4367641.0          959.90              767.1             1.644            343.782                    NaN                   NaN
        cord_instr             UNet2D_T2_SCI 0.359     0.157 0.436 7.419 26.360 4367641.0          959.90              767.1             1.644            343.782                    NaN                   NaN
```

## MS lesion segmentation (true GT)
```
task                    model  lesion_dice  cord_dice   rve   asd  hd95  lesion_ppv  lesion_sens  lesion_f1    params  train_time_sec  peak_train_mem_mb  infer_latency_ms  peak_infer_mem_mb  lesion_dice_std_over_repeats  cord_dice_std_over_repeats  rve_std_over_repeats  lesion_f1_std_over_repeats
  ms           ms_attention2d        0.708      0.905 0.210 0.817 2.598       0.908        0.956      0.908 4379535.0           97.33              370.3             2.557            126.331                           NaN                         NaN                   NaN                         NaN
  ms        ms_multichannel2d        0.793      0.946 0.111 0.596 2.053       0.922        0.980      0.932 4367907.0          101.05              370.1             1.885            142.807                           NaN                         NaN                   NaN                         NaN
  ms        ms_nnunet_style2d        0.726      0.912 0.275 0.709 2.213       0.949        0.942      0.935 4566276.0           88.36              498.9             3.209            161.066                           NaN                         NaN                   NaN                         NaN
  ms ms_unet2d_cordpretrained        0.702      0.908 0.244 0.817 2.563       0.872        0.956      0.885 4367691.0           72.74              294.6             1.696            105.580                           NaN                         NaN                   NaN                         NaN
  ms        ms_unet2d_scratch        0.759      0.916 0.102 0.718 2.217       0.884        0.966      0.897 4367691.0           66.66              807.8             1.821             87.622                           NaN                         NaN                   NaN                         NaN
```

## SCI adaptation (vs corrected SCIsegV2 reference; no manual lesion GT)
```
 task                             model  cord_dice  lesion_dice    rve    asd   hd95  lesion_ppv  lesion_sens  lesion_f1    params  train_time_sec  peak_train_mem_mb  infer_latency_ms  peak_infer_mem_mb  cord_dice_std_over_repeats  lesion_dice_std_over_repeats  rve_std_over_repeats  lesion_f1_std_over_repeats
  sci              sci_attention_msinit      0.838        0.327  0.549  6.073 23.363       0.226        0.633      0.287 4379535.0           72.15            767.467             2.645            400.555                       0.010                         0.166                 0.213                       0.110
  sci           sci_multichannel_msinit      0.845        0.429  0.612  2.848 14.159       0.237        0.550      0.323 4367907.0           65.36            811.100             1.673            512.763                       0.027                         0.239                 0.293                       0.138
  sci                 sci_unet2d_msinit      0.837        0.360  0.526  5.319 22.636       0.167        0.733      0.256 4367691.0           61.15            585.567             1.713            288.769                       0.009                         0.103                 0.341                       0.092
  sci                sci_unet2d_scratch      0.832        0.191  0.718  9.216 25.959       0.353        0.525      0.317 4367691.0           65.06            898.967             1.658            177.190                       0.017                         0.270                 0.426                       0.190
  sci           zeroshot_ms_attention2d      0.170        0.021 40.717 17.954 68.693       0.016        0.594      0.031 4379535.0            0.00              0.000             2.428             97.118                         NaN                           NaN                   NaN                         NaN
  sci        zeroshot_ms_multichannel2d      0.170        0.077 26.077 14.556 71.443       0.596        0.917      0.675 4367907.0            0.00              0.000             1.666             95.226                         NaN                           NaN                   NaN                         NaN
  sci        zeroshot_ms_nnunet_style2d      0.050        0.009 15.889 22.611 73.758       0.010        0.193      0.018 4566276.0            0.00              0.000             3.138             95.201                         NaN                           NaN                   NaN                         NaN
  sci zeroshot_ms_unet2d_cordpretrained      0.338        0.062 12.242 17.645 63.381       0.045        0.592      0.081 4367691.0            0.00              0.000             1.638             95.201                         NaN                           NaN                   NaN                         NaN
  sci        zeroshot_ms_unet2d_scratch      0.032        0.006  5.742 19.076 59.556       0.012        0.222      0.023 4367691.0            0.00              0.000             1.635            414.638                         NaN                           NaN                   NaN                         NaN
sci3d                      sci3d_msinit      0.794        0.249  0.485  5.203 23.684       0.149        0.400      0.203 1401299.0           32.47           1219.600             2.287           1176.151                         NaN                           NaN                   NaN                         NaN
```

## Notes
- Instrumented SCI dataset has no manual lesion masks; SCI lesion metrics are agreement with SCIsegV2 reference.
- SCIsegV2 reference built from SCT 7.4 separate `_sc_seg` + `_lesion_seg` outputs; all SCI adapted models trained against this reference.
- MS dataset is 2D axial slices only; ODC-SCI tables are standalone (no MRI ID linkage).