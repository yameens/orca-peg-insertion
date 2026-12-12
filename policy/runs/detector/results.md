# Insertion detector, 5-fold cross-validation over 35 labeled episodes

| inputs | frame P | frame R | frame F1 | event hit | early | late | miss | eps w/ false alarm |
|---|---|---|---|---|---|---|---|---|
| tactile | 0.129 | 0.059 | 0.081 | 1 | 5 | 0 | 29 | 5 |
| proprio | 0.176 | 0.182 | 0.179 | 3 | 10 | 0 | 22 | 10 |
| both | 0.139 | 0.179 | 0.156 | 1 | 11 | 1 | 22 | 11 |

Event hit = first confident detection after grasp lands within 3 s before .. 0.5 s after the labeled seated point. False alarm = a detection more than 3 s before it.
