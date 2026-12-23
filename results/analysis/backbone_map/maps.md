# Backbone maps

2000 test images, model hf-hub:YiannisChionas/vit_small_patch16_224.inat500.
Variance kept by the 2D maps: weights 36.1%, features 27.4%.

## Distance from the pretrained backbone (all dimensions)

| Run | Tasks learned | Weights: ‖θ − θ_pre‖ / ‖θ_pre‖ | Features: CKA with pretrained |
|---|---|---|---|
| finetuning | 3 | 0.0647 | 0.735 |
| finetuning | 5 | 0.0930 | 0.683 |
| finetuning | 8 | 0.1246 | 0.675 |
| finetuning | 10 | 0.1369 | 0.652 |
| lwf_v2_l1 | 3 | 0.0881 | 0.727 |
| lwf_v2_l1 | 5 | 0.1058 | 0.660 |
| lwf_v2_l1 | 8 | 0.1346 | 0.714 |
| lwf_v2_l1 | 10 | 0.1468 | 0.703 |
| lwf_v2_l3 | 3 | 0.0842 | 0.713 |
| lwf_v2_l3 | 5 | 0.1062 | 0.644 |
| lwf_v2_l3 | 8 | 0.1420 | 0.709 |
| lwf_v2_l3 | 10 | 0.1525 | 0.707 |
| lwf_v2_l6 | 3 | 0.0844 | 0.699 |
| lwf_v2_l6 | 5 | 0.1049 | 0.634 |
| lwf_v2_l6 | 8 | 0.1377 | 0.683 |
| lwf_v2_l6 | 10 | 0.1483 | 0.693 |
| lwf_oracle_l1 | 3 | 0.0589 | 0.736 |
| lwf_oracle_l1 | 5 | 0.0795 | 0.640 |
| lwf_oracle_l1 | 8 | 0.1037 | 0.632 |
| lwf_oracle_l1 | 10 | 0.1084 | 0.625 |
| lwf_oracle_l3 | 3 | 0.0579 | 0.737 |
| lwf_oracle_l3 | 5 | 0.0717 | 0.692 |
| lwf_oracle_l3 | 8 | 0.0873 | 0.682 |
| lwf_oracle_l3 | 10 | 0.0930 | 0.672 |
| lwf_oracle_l6 | 3 | 0.0548 | 0.722 |
| lwf_oracle_l6 | 5 | 0.0586 | 0.684 |
| lwf_oracle_l6 | 8 | 0.0723 | 0.657 |
| lwf_oracle_l6 | 10 | 0.0899 | 0.634 |
| joint_v3 | 3 | 0.0832 | 0.719 |
| joint_v3 | 5 | 0.1088 | 0.713 |
| joint_v3 | 8 | 0.1571 | 0.680 |
| joint_v3 | 10 | 0.2001 | 0.685 |

## finetuning vs joint_v3

cos = angle between the two displacements from the pretrained weights (1 same direction, 0 unrelated).

| Tasks learned | Weights: distance / ‖θ_pre‖ | cos | Features: CKA |
|---|---|---|---|
| 3 | 0.0837 | 0.382 | 0.787 |
| 5 | 0.1227 | 0.269 | 0.716 |
| 8 | 0.1783 | 0.215 | 0.710 |
| 10 | 0.2196 | 0.193 | 0.677 |

## Every run vs joint_v3 (same number of tasks learned)

| Run | Tasks learned | Weights: distance / ‖θ_pre‖ | cos | Features: CKA |
|---|---|---|---|---|
| pretrained | 3 | 0.0832 | - | 0.719 |
| finetuning | 3 | 0.0837 | 0.382 | 0.787 |
| lwf_v2_l1 | 3 | 0.0979 | 0.349 | 0.783 |
| lwf_v2_l3 | 3 | 0.0915 | 0.403 | 0.804 |
| lwf_v2_l6 | 3 | 0.0918 | 0.402 | 0.775 |
| lwf_oracle_l1 | 3 | 0.0752 | 0.484 | 0.817 |
| lwf_oracle_l3 | 3 | 0.0754 | 0.478 | 0.823 |
| lwf_oracle_l6 | 3 | 0.0739 | 0.491 | 0.801 |
| pretrained | 5 | 0.1088 | - | 0.713 |
| finetuning | 5 | 0.1227 | 0.269 | 0.716 |
| lwf_v2_l1 | 5 | 0.1269 | 0.301 | 0.685 |
| lwf_v2_l3 | 5 | 0.1259 | 0.315 | 0.673 |
| lwf_v2_l6 | 5 | 0.1249 | 0.318 | 0.675 |
| lwf_oracle_l1 | 5 | 0.1115 | 0.332 | 0.702 |
| lwf_oracle_l3 | 5 | 0.1069 | 0.355 | 0.765 |
| lwf_oracle_l6 | 5 | 0.1017 | 0.387 | 0.718 |
| pretrained | 8 | 0.1571 | - | 0.680 |
| finetuning | 8 | 0.1783 | 0.215 | 0.710 |
| lwf_v2_l1 | 8 | 0.1799 | 0.247 | 0.739 |
| lwf_v2_l3 | 8 | 0.1845 | 0.243 | 0.731 |
| lwf_v2_l6 | 8 | 0.1813 | 0.250 | 0.716 |
| lwf_oracle_l1 | 8 | 0.1653 | 0.249 | 0.711 |
| lwf_oracle_l3 | 8 | 0.1579 | 0.269 | 0.747 |
| lwf_oracle_l6 | 8 | 0.1540 | 0.273 | 0.705 |
| pretrained | 10 | 0.2001 | - | 0.685 |
| finetuning | 10 | 0.2196 | 0.193 | 0.677 |
| lwf_v2_l1 | 10 | 0.2204 | 0.222 | 0.701 |
| lwf_v2_l3 | 10 | 0.2235 | 0.219 | 0.685 |
| lwf_v2_l6 | 10 | 0.2208 | 0.224 | 0.679 |
| lwf_oracle_l1 | 10 | 0.2053 | 0.223 | 0.684 |
| lwf_oracle_l3 | 10 | 0.2001 | 0.233 | 0.719 |
| lwf_oracle_l6 | 10 | 0.2004 | 0.221 | 0.673 |

## Features per domain after 10 tasks (linear CKA)

| Domain | finetuning vs joint_v3 | finetuning vs pretrained | joint_v3 vs pretrained |
|---|---|---|---|
| HEST_subset | 0.691 | 0.754 | 0.660 |
| GalaxyZoo2_subset | 0.568 | 0.510 | 0.328 |
| Food101_subset | 0.615 | 0.633 | 0.589 |
| ChestXray14_subset | 0.710 | 0.662 | 0.557 |
| RESISC45_subset | 0.823 | 0.689 | 0.666 |
| Fashion_subset | 0.833 | 0.739 | 0.686 |
| Fish_subset | 0.752 | 0.692 | 0.644 |
| PlantDisease_subset | 0.907 | 0.746 | 0.791 |
| GTSRB_subset | 0.888 | 0.726 | 0.716 |
| Buildings_subset | 0.821 | 0.732 | 0.651 |
