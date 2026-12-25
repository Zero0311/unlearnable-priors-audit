| # | Model | Training data | Epochs | Train Acc (%) | Clean Test Acc (%) |
|---|---|---|---|---|---|
| 1 | ResNet-18 (scratch) | Clean | 20 | 97.53 | 90.55 |
| 2 | ResNet-18 (scratch) | Unlearnable | 20 | 100.00 | 9.99 |
| 3 | ResNet-18 (ImageNet-pretrained) | Clean | 10 | 99.96 | 96.26 |
| 4 | ResNet-18 (ImageNet-pretrained) | Unlearnable | 10 | 100.00 | 10.06 |

**Privacy Bypass Gap** (Pretrained-Unlearnable − Scratch-Unlearnable test acc): **+0.07 pp**

Unlearnability drop, scratch (Clean − Unlearnable): +80.56 pp  
Unlearnability drop, pretrained (Clean − Unlearnable): +86.20 pp
