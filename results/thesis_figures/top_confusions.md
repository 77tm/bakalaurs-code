# Top Character Confusions

## OCR Tesseract LSTM

### All Operations

| degradation | intensity | target_char | predicted_char | operation | count |
| --- | --- | --- | --- | --- | --- |
| occlusion_black | 20 | <INS> | I | insertion | 569 |
| occlusion_black | 10 | <INS> | i | insertion | 516 |
| occlusion_black | 15 | <INS> | I | insertion | 447 |
| occlusion_black | 10 | <INS> | I | insertion | 434 |
| occlusion_black | 30 | <INS> | I | insertion | 393 |
| occlusion_black | 5 | <INS> | i | insertion | 333 |
| occlusion_black | 15 | <INS> | i | insertion | 314 |
| occlusion_black | 30 | <INS> | A | insertion | 281 |
| occlusion_black | 20 | <INS> | i | insertion | 239 |
| occlusion_black | 10 | <INS> | l | insertion | 197 |
| occlusion_black | 20 | <INS> | l | insertion | 187 |
| occlusion_black | 15 | <INS> | l | insertion | 160 |
| noise_background | 10 | V | <DEL> | deletion | 158 |
| noise_full | 20 | V | <DEL> | deletion | 157 |
| occlusion_black | 5 | <INS> | I | insertion | 157 |

### Substitutions Only

| degradation | intensity | target_char | predicted_char | operation | count |
| --- | --- | --- | --- | --- | --- |
| occlusion_black | 10 | V | M | substitution | 82 |
| blur | 0.5 | l | I | substitution | 74 |
| blur | 1 | l | I | substitution | 73 |
| dilation | 1 | l | I | substitution | 73 |
| occlusion_black | 15 | l | I | substitution | 73 |
| resize_degradation | 75 | l | I | substitution | 73 |
| blur | 0 | l | I | substitution | 72 |
| clean | 0 | l | I | substitution | 72 |
| dilation | 0 | l | I | substitution | 72 |
| erosion | 0 | l | I | substitution | 72 |
| noise_background | 0 | l | I | substitution | 72 |
| noise_full | 0 | l | I | substitution | 72 |
| occlusion_black | 0 | l | I | substitution | 72 |
| occlusion_black | 15 | k | K | substitution | 72 |
| occlusion_black | 5 | l | I | substitution | 72 |

## CNN clean-trained

### All Operations

| degradation | intensity | target_char | predicted_char | operation | count |
| --- | --- | --- | --- | --- | --- |
| resize_degradation | 75 | V | W | substitution | 157 |
| blur | 1 | V | W | substitution | 155 |
| resize_degradation | 50 | V | W | substitution | 153 |
| blur | 1 | u | w | substitution | 151 |
| dilation | 2 | S | B | substitution | 151 |
| dilation | 1 | S | B | substitution | 149 |
| dilation | 3 | V | B | substitution | 149 |
| blur | 3 | V | W | substitution | 146 |
| dilation | 3 | S | B | substitution | 145 |
| resize_degradation | 75 | u | w | substitution | 145 |
| blur | 1.5 | V | W | substitution | 144 |
| resize_degradation | 35 | V | W | substitution | 144 |
| blur | 2 | V | W | substitution | 143 |
| resize_degradation | 25 | V | W | substitution | 143 |
| dilation | 2 | V | B | substitution | 142 |

### Substitutions Only

| degradation | intensity | target_char | predicted_char | operation | count |
| --- | --- | --- | --- | --- | --- |
| resize_degradation | 75 | V | W | substitution | 157 |
| blur | 1 | V | W | substitution | 155 |
| resize_degradation | 50 | V | W | substitution | 153 |
| blur | 1 | u | w | substitution | 151 |
| dilation | 2 | S | B | substitution | 151 |
| dilation | 1 | S | B | substitution | 149 |
| dilation | 3 | V | B | substitution | 149 |
| blur | 3 | V | W | substitution | 146 |
| dilation | 3 | S | B | substitution | 145 |
| resize_degradation | 75 | u | w | substitution | 145 |
| blur | 1.5 | V | W | substitution | 144 |
| resize_degradation | 35 | V | W | substitution | 144 |
| blur | 2 | V | W | substitution | 143 |
| resize_degradation | 25 | V | W | substitution | 143 |
| dilation | 2 | V | B | substitution | 142 |

## CNN augmented-trained

### All Operations

| degradation | intensity | target_char | predicted_char | operation | count |
| --- | --- | --- | --- | --- | --- |
| occlusion_black | 30 | V | M | substitution | 150 |
| blur | 3 | V | M | substitution | 145 |
| occlusion_black | 30 | W | M | substitution | 141 |
| blur | 3 | a | M | substitution | 133 |
| blur | 3 | W | M | substitution | 132 |
| blur | 3 | J | M | substitution | 130 |
| occlusion_black | 20 | V | M | substitution | 130 |
| resize_degradation | 25 | X | M | substitution | 129 |
| resize_degradation | 25 | m | M | substitution | 126 |
| blur | 3 | v | M | substitution | 125 |
| resize_degradation | 25 | Q | M | substitution | 125 |
| resize_degradation | 25 | W | M | substitution | 125 |
| blur | 3 | Q | M | substitution | 124 |
| blur | 3 | e | M | substitution | 124 |
| blur | 3 | A | M | substitution | 122 |

### Substitutions Only

| degradation | intensity | target_char | predicted_char | operation | count |
| --- | --- | --- | --- | --- | --- |
| occlusion_black | 30 | V | M | substitution | 150 |
| blur | 3 | V | M | substitution | 145 |
| occlusion_black | 30 | W | M | substitution | 141 |
| blur | 3 | a | M | substitution | 133 |
| blur | 3 | W | M | substitution | 132 |
| blur | 3 | J | M | substitution | 130 |
| occlusion_black | 20 | V | M | substitution | 130 |
| resize_degradation | 25 | X | M | substitution | 129 |
| resize_degradation | 25 | m | M | substitution | 126 |
| blur | 3 | v | M | substitution | 125 |
| resize_degradation | 25 | Q | M | substitution | 125 |
| resize_degradation | 25 | W | M | substitution | 125 |
| blur | 3 | Q | M | substitution | 124 |
| blur | 3 | e | M | substitution | 124 |
| blur | 3 | A | M | substitution | 122 |
