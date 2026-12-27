| Model | Data | Train acc (%) | Clean test acc (%) | per seed (42, 1, 2) |
|---|---|---|---|---|
| ResNet-18 (scratch) | Clean | 97.36 ± 0.13 | **90.46 ± 0.08** | 90.50, 90.50, 90.37 |
| ResNet-18 (scratch) | Unlearnable | 100.00 ± 0.00 | **10.85 ± 1.01** | 10.03, 10.53, 11.98 |
| ResNet-18 (ImageNet-pretrained) | Clean | 99.94 ± 0.01 | **96.35 ± 0.04** | 96.31, 96.39, 96.35 |
| ResNet-18 (ImageNet-pretrained) | Unlearnable | 100.00 ± 0.00 | **13.43 ± 2.70** | 16.52, 12.27, 11.50 |
| ResNet-18 (ImageNet, linear probe) | Clean | 87.26 ± 0.06 | **86.01 ± 0.12** | 85.88, 86.04, 86.11 |
| ResNet-18 (ImageNet, linear probe) | Unlearnable | 87.72 ± 0.97 | **73.35 ± 2.15** | 74.78, 70.88, 74.38 |

**Privacy Bypass Gap, full fine-tuning** (D − B): **2.58 ± 3.56 pp**  
**Privacy Bypass Gap, linear probe** (F − B): **62.50 ± 2.20 pp**
