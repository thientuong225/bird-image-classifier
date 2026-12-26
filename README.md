# Bird image classifier

Names ten kinds of birds found in Vietnam from a photo. I rebuilt the photo set of my [graduation project](https://github.com/thientuong225/wildlife-safety-management-system) after finding wrong labels in it, trained a new model in PyTorch, and scored the old and the new model on the same 184 test photos.

| Model | Correct | Accuracy | Macro F1 |
| --- | --- | --- | --- |
| Old TensorFlow model, full photos | 66 / 184 | 35.9% | 0.34 |
| Old TensorFlow model, cropped photos | 75 / 184 | 40.8% | 0.36 |
| **New PyTorch model, cropped photos** | **168 / 184** | **91.3%** | **0.91** |

With 184 photos, the true accuracy of the new model is probably between 86% and 95% (95% confidence interval).

![Recall for each bird: the old model against the new model](results/old_vs_new.png)

## Why I rebuilt it

- The old model called its own sample photo, a kingfisher, a swallow.
- All 40 photos in its kite folder showed kingbirds, small yellow-bellied birds from the Americas.
- On the new test photos it found none of the 19 kites and none of the 19 mynas.

It was checked on photos from the same folders it learned from, so wrong labels could not show up in the score. The new model learns from new photos and is tested on photographers it has never seen.

## From 1,500 photos to a score

```mermaid
flowchart LR
    A["1,500 photos<br>from iNaturalist"] --> B["1,332 with a bird of<br>80 pixels or more"]
    B --> C["1,283 after<br>a check by eye"]
    C --> D["Split by<br>photographer"]
    D --> E["915 to train"]
    D --> F["184 to choose<br>the best epoch"]
    D --> G["184 to test"]
```

1. **Download.** 150 photos per class from iNaturalist, with a species confirmed by the community and a Creative Commons licence. At most 3 photos per photographer in each class.
2. **Find the bird.** A pretrained detector (Faster R-CNN) finds the birds, and the photo is cut around the largest one. 66 photos had no bird found, and in 102 it was under 80 pixels.
3. **Check by eye.** 49 crops were removed: nests, leaves, feathers, other species, and one photo that two accounts had posted.
4. **Split by photographer.** People often post the same bird several times. If those photos were in both training and test, the score would look better than it is.
5. **Train.** MobileNetV2 with ImageNet weights, the same network as the old model. The pretrained layers learn with small steps and the new last layer with bigger ones. I kept epoch 15 of 15, the one with the lowest validation loss.

## Results for each bird

| Bird | Precision | Recall | F1 | Test photos |
| --- | --- | --- | --- | --- |
| Sparrow | 1.00 | 1.00 | 1.00 | 18 |
| Woodpecker | 0.95 | 1.00 | 0.97 | 18 |
| Kingfisher | 1.00 | 0.94 | 0.97 | 16 |
| Gull | 0.95 | 0.95 | 0.95 | 20 |
| Kite | 0.95 | 0.95 | 0.95 | 19 |
| Bulbul | 0.90 | 0.95 | 0.92 | 19 |
| Pelican | 0.82 | 1.00 | 0.90 | 18 |
| Myna | 0.84 | 0.84 | 0.84 | 19 |
| Crow | 0.93 | 0.74 | 0.82 | 19 |
| Swallow | 0.82 | 0.78 | 0.80 | 18 |

- **Precision:** of the photos the model called a kite, how many were kites.
- **Recall:** of the real kites, how many it found.

16 of the 184 photos were wrong, and 12 of those were crows, swallows or mynas: dark birds, often seen as silhouettes or in poor light. The two most confident mistakes fit a pattern in the photos, where most kites are in flight and most crows are perched. A flying crow was called a kite (100% sure) and a perched kite a swallow (96% sure).

![The 16 test photos the new model got wrong, with its answer and how sure it was](results/mistakes.png)

<details>
<summary>Credits for these photos</summary>

All 16 are cropped. [1](https://www.inaturalist.org/observations/421323333) 梦娜, CC BY-NC · [2](https://www.inaturalist.org/observations/421022935) Miguel García Vázquez, CC BY-NC · [3](https://www.inaturalist.org/observations/421264566) So Soll, CC BY-NC · [4](https://www.inaturalist.org/observations/421114817) cello caruso-turiello, CC BY · [5](https://www.inaturalist.org/observations/421454973) Rob Macfie, CC BY-NC · [6](https://www.inaturalist.org/observations/420562744) ryanruizchiu, CC BY-NC · [7](https://www.inaturalist.org/observations/420710543) CC0 · [8](https://www.inaturalist.org/observations/421328146) CC0 · [9](https://www.inaturalist.org/observations/421275978) namckee, CC BY-NC · [10](https://www.inaturalist.org/observations/421524340) Julie Smith, CC BY-NC · [11](https://www.inaturalist.org/observations/421284276) วิศรุต พรายเพ็ชร์, CC BY-NC · [12](https://www.inaturalist.org/observations/420774956) Gareth Bain, CC BY-NC · [13](https://www.inaturalist.org/observations/420572128) Nonexister, CC BY-NC · [14](https://www.inaturalist.org/observations/421275520) Nonexister, CC BY-NC · [15](https://www.inaturalist.org/observations/421520455) Halil Atalay, CC BY-NC · [16](https://www.inaturalist.org/observations/421185259) Alessandra Aleotti, CC BY

</details>

![Confusion matrix of the new model](results/confusion_matrix.png)

## Limits

- Both models use MobileNetV2, so the gap does not show that PyTorch is better than TensorFlow. The new model had better labels and more training photos, and all of its layers were trained, not only the last ones. I did not measure each effect on its own.
- The labels come from the iNaturalist community and I kept them as they are, so a few may be wrong.
- Photos with no bird found, or only a tiny one, are not in the test. In real use the detector would miss those birds, so the whole system would score lower.
- Most kite photos show a bird in flight and most crow photos a perched one, so the model may use the sky as a hint.
- It knows ten classes only and gives one of those names to any photo, even a cat.
- It is a student project and not for real airport safety decisions.

## My part

Personal project, December 2026, built with help from Claude. I ran every step in Google Colab, wrote the size filter and filled in the split by photographer. Claude wrote the download, detection, training and comparison code, and marked the wrong crops from my contact sheets.

## Run it

1. Open the [notebook in Colab](https://colab.research.google.com/github/thientuong225/bird-image-classifier/blob/main/bird_image_classifier.ipynb) and choose a T4 GPU runtime.
2. Put `dataset_v2.zip` in the top folder of your Google Drive. The photos are not in this repository. `tai_anh_chim.py` downloads a new set, but it takes the newest observations, so the photos and scores will differ. The row numbers in `XOA` only fit my set, so empty that list for yours.
3. Choose **Runtime > Run all**.

`results/bird_mobilenetv2.pt` holds the trained weights.

## Names in the code

| Name | Meaning |
| --- | --- |
| `tai_anh_chim` | Download bird photos |
| `giu`, `XOA` | Photos to keep, photos to remove |
| `LOAI`, `SO_CUA`, `TEN_ANH` | Classes, their numbers, their English names |
| `AnhChim`, `nap_train` | Photo dataset, loader for training photos |
| `mo_hinh`, `mo_hinh_cu` | New model, old model |
| `ham_loi`, `toi_uu`, `giam_buoc` | Loss, optimizer, learning rate schedule |
| `cham`, `lich_su`, `sai` | Score a set of photos, training history, wrong answers |
| `doan_moi`, `doan_cu_nguyen`, `doan_cu_cat` | Answers of the new model, of the old model on full photos and on crops |
| `tin_moi` | How sure the new model was of its answer |

| Class | English | Species in the new photos |
| --- | --- | --- |
| `bo_nong` | Pelican | *Pelecanus philippensis* |
| `boi_ca` | Kingfisher | *Alcedo* (genus) |
| `chao_mao` | Bulbul | *Pycnonotus jocosus* |
| `chim_en` | Swallow | *Hirundo rustica* |
| `chim_go_kien` | Woodpecker | *Dinopium javanense* |
| `chim_sao` | Myna | *Acridotheres tristis* |
| `chim_se` | Sparrow | *Passer montanus* |
| `dieu_hau` | Kite | *Milvus migrans* |
| `mong_bien` | Gull | *Chroicocephalus* (genus) |
| `qua` | Crow | *Corvus macrorhynchos* |

## Photo credits

The photos come from iNaturalist under CC0, CC BY and CC BY-NC licences. [`results/photos.csv`](results/photos.csv) lists the author, licence and link of each one. Some licences do not allow commercial use, so treat the trained model the same way.
