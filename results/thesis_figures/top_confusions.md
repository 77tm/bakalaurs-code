# Biežākās rakstzīmju kļūdas

## OCR (Tesseract LSTM)

### Visas kļūdas

| degradācija | intensitāte | pareizā rakstzīme | prognozētā rakstzīme | kļūdas tips | skaits |
| --- | --- | --- | --- | --- | --- |
| Melna aizsegšana | 10 | <INS> | i | Ievietošana | 687 |
| Melna aizsegšana | 20 | <INS> | I | Ievietošana | 638 |
| Melna aizsegšana | 10 | <INS> | I | Ievietošana | 459 |
| Melna aizsegšana | 30 | <INS> | I | Ievietošana | 431 |
| Melna aizsegšana | 15 | <INS> | I | Ievietošana | 430 |
| Melna aizsegšana | 15 | <INS> | i | Ievietošana | 401 |
| Melna aizsegšana | 5 | <INS> | i | Ievietošana | 380 |
| Melna aizsegšana | 20 | <INS> | i | Ievietošana | 308 |
| Melna aizsegšana | 30 | <INS> | A | Ievietošana | 259 |
| Melna aizsegšana | 5 | <INS> | I | Ievietošana | 175 |
| Fona troksnis | 10 | W | <DEL> | Dzēšana | 161 |
| Pilna attēla troksnis | 15 | W | <DEL> | Dzēšana | 161 |
| Fona troksnis | 10 | M | <DEL> | Dzēšana | 160 |
| Pilna attēla troksnis | 20 | M | <DEL> | Dzēšana | 160 |
| Fona troksnis | 15 | W | <DEL> | Dzēšana | 159 |

### Tikai aizvietošanas kļūdas

| degradācija | intensitāte | pareizā rakstzīme | prognozētā rakstzīme | kļūdas tips | skaits |
| --- | --- | --- | --- | --- | --- |
| Pikseļu zudums | 30 | I | i | Aizvietošana | 74 |
| Aizmiglojums | 3 | D | O | Aizvietošana | 68 |
| Dilatācija | 3 | c | o | Aizvietošana | 68 |
| Pikseļu zudums | 20 | I | i | Aizvietošana | 68 |
| Melna aizsegšana | 15 | k | K | Aizvietošana | 67 |
| Pikseļu zudums | 15 | I | i | Aizvietošana | 64 |
| Erozija | 3 | c | e | Aizvietošana | 63 |
| Aizmiglojums | 3 | I | i | Aizvietošana | 61 |
| Pikseļu zudums | 10 | I | i | Aizvietošana | 60 |
| Melna aizsegšana | 5 | c | e | Aizvietošana | 56 |
| Pikseļu zudums | 30 | j | i | Aizvietošana | 53 |
| Dilatācija | 3 | s | e | Aizvietošana | 52 |
| Izšķirtspējas samazināšana | 25 | I | i | Aizvietošana | 52 |
| Dilatācija | 2 | i | I | Aizvietošana | 51 |
| Erozija | 3 | M | I | Aizvietošana | 50 |

## CNN 1 (tīri dati)

### Visas kļūdas

| degradācija | intensitāte | pareizā rakstzīme | prognozētā rakstzīme | kļūdas tips | skaits |
| --- | --- | --- | --- | --- | --- |
| Aizmiglojums | 3 | M | W | Aizvietošana | 160 |
| Izšķirtspējas samazināšana | 25 | M | W | Aizvietošana | 157 |
| Aizmiglojums | 3 | T | W | Aizvietošana | 156 |
| Aizmiglojums | 2 | M | W | Aizvietošana | 155 |
| Erozija | 2 | M | i | Aizvietošana | 155 |
| Izšķirtspējas samazināšana | 35 | M | W | Aizvietošana | 154 |
| Erozija | 2 | W | i | Aizvietošana | 153 |
| Erozija | 3 | M | i | Aizvietošana | 153 |
| Izšķirtspējas samazināšana | 25 | T | W | Aizvietošana | 153 |
| Aizmiglojums | 1.5 | M | W | Aizvietošana | 151 |
| Aizmiglojums | 2 | T | W | Aizvietošana | 151 |
| Izšķirtspējas samazināšana | 35 | T | W | Aizvietošana | 150 |
| Aizmiglojums | 3 | U | W | Aizvietošana | 149 |
| Izšķirtspējas samazināšana | 50 | M | W | Aizvietošana | 149 |
| Izšķirtspējas samazināšana | 25 | U | W | Aizvietošana | 147 |

### Tikai aizvietošanas kļūdas

| degradācija | intensitāte | pareizā rakstzīme | prognozētā rakstzīme | kļūdas tips | skaits |
| --- | --- | --- | --- | --- | --- |
| Aizmiglojums | 3 | M | W | Aizvietošana | 160 |
| Izšķirtspējas samazināšana | 25 | M | W | Aizvietošana | 157 |
| Aizmiglojums | 3 | T | W | Aizvietošana | 156 |
| Aizmiglojums | 2 | M | W | Aizvietošana | 155 |
| Erozija | 2 | M | i | Aizvietošana | 155 |
| Izšķirtspējas samazināšana | 35 | M | W | Aizvietošana | 154 |
| Erozija | 2 | W | i | Aizvietošana | 153 |
| Erozija | 3 | M | i | Aizvietošana | 153 |
| Izšķirtspējas samazināšana | 25 | T | W | Aizvietošana | 153 |
| Aizmiglojums | 1.5 | M | W | Aizvietošana | 151 |
| Aizmiglojums | 2 | T | W | Aizvietošana | 151 |
| Izšķirtspējas samazināšana | 35 | T | W | Aizvietošana | 150 |
| Aizmiglojums | 3 | U | W | Aizvietošana | 149 |
| Izšķirtspējas samazināšana | 50 | M | W | Aizvietošana | 149 |
| Izšķirtspējas samazināšana | 25 | U | W | Aizvietošana | 147 |

## CNN 2 (augmentēti dati)

### Visas kļūdas

| degradācija | intensitāte | pareizā rakstzīme | prognozētā rakstzīme | kļūdas tips | skaits |
| --- | --- | --- | --- | --- | --- |
| Melna aizsegšana | 30 | W | M | Aizvietošana | 147 |
| Melna aizsegšana | 30 | w | M | Aizvietošana | 142 |
| Melna aizsegšana | 30 | v | M | Aizvietošana | 129 |
| Melna aizsegšana | 30 | Y | M | Aizvietošana | 126 |
| Aizmiglojums | 3 | D | M | Aizvietošana | 122 |
| Melna aizsegšana | 20 | w | M | Aizvietošana | 120 |
| Aizmiglojums | 3 | A | M | Aizvietošana | 114 |
| Izšķirtspējas samazināšana | 25 | X | M | Aizvietošana | 110 |
| Aizmiglojums | 3 | h | M | Aizvietošana | 105 |
| Melna aizsegšana | 30 | X | M | Aizvietošana | 105 |
| Aizmiglojums | 3 | C | M | Aizvietošana | 102 |
| Melna aizsegšana | 20 | Y | M | Aizvietošana | 102 |
| Melna aizsegšana | 30 | V | M | Aizvietošana | 101 |
| Dilatācija | 3 | N | M | Aizvietošana | 100 |
| Izšķirtspējas samazināšana | 25 | J | U | Aizvietošana | 99 |

### Tikai aizvietošanas kļūdas

| degradācija | intensitāte | pareizā rakstzīme | prognozētā rakstzīme | kļūdas tips | skaits |
| --- | --- | --- | --- | --- | --- |
| Melna aizsegšana | 30 | W | M | Aizvietošana | 147 |
| Melna aizsegšana | 30 | w | M | Aizvietošana | 142 |
| Melna aizsegšana | 30 | v | M | Aizvietošana | 129 |
| Melna aizsegšana | 30 | Y | M | Aizvietošana | 126 |
| Aizmiglojums | 3 | D | M | Aizvietošana | 122 |
| Melna aizsegšana | 20 | w | M | Aizvietošana | 120 |
| Aizmiglojums | 3 | A | M | Aizvietošana | 114 |
| Izšķirtspējas samazināšana | 25 | X | M | Aizvietošana | 110 |
| Aizmiglojums | 3 | h | M | Aizvietošana | 105 |
| Melna aizsegšana | 30 | X | M | Aizvietošana | 105 |
| Aizmiglojums | 3 | C | M | Aizvietošana | 102 |
| Melna aizsegšana | 20 | Y | M | Aizvietošana | 102 |
| Melna aizsegšana | 30 | V | M | Aizvietošana | 101 |
| Dilatācija | 3 | N | M | Aizvietošana | 100 |
| Izšķirtspējas samazināšana | 25 | J | U | Aizvietošana | 99 |
